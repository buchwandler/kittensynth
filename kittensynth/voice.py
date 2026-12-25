from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from inspect import Parameter, signature
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from kitteng2p import (
    KittenG2P,
    KittenG2PConfig,
    LinguisticToken,
    PronunciationOverride,
)

from ._onnxvoice import (
    install_pretrained_model,
    load_local_config,
    open_installed_model,
    open_local_model,
)
from ._tts2.frontend_adapter import KittenTTS2G2P
from .capacity import capacity_for_model
from .config import SynthesisConfig
from .errors import (
    EmptyTextError,
    InvalidSynthesisConfigError,
    KittenSynthError,
    ModelInferenceError,
    SynthesisInputTooLongError,
)
from .types import SayAsSpan, SynthesisMeasure, SynthesisResult, VoiceInfo
from .voice_bank import VoiceBank
from .voice_level import (
    VoiceCalibrationKey,
    VoiceLevelApplication,
    apply_voice_level_calibration,
)

TokenInput: TypeAlias = (
    Sequence[LinguisticToken | Mapping[str, Any]] | LinguisticToken | Mapping[str, Any] | None
)
PronunciationInput: TypeAlias = (
    Sequence[PronunciationOverride | Mapping[str, Any]]
    | PronunciationOverride
    | Mapping[str, Any]
    | None
)
SayAsInput: TypeAlias = (
    Sequence[SayAsSpan | Mapping[str, Any]] | SayAsSpan | Mapping[str, Any] | None
)



def _validate_g2p_options(
    g2p: object | None,
    g2p_config: KittenG2PConfig | None,
) -> None:
    if g2p is not None and g2p_config is not None:
        raise ValueError("g2p and g2p_config cannot both be supplied")
    if g2p_config is not None and not isinstance(g2p_config, KittenG2PConfig):
        raise TypeError("g2p_config must be a KittenG2PConfig")
    if g2p_config is not None and "config" not in signature(KittenG2P).parameters:
        raise KittenSynthError(
            "g2p_config requires kitteng2p>=0.1.3; upgrade kitteng2p to enable G2Lex support"
        )


def _control_values(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (LinguisticToken, PronunciationOverride, SayAsSpan, Mapping)):
        return (value,)
    return tuple(value)


def _control_span(value: Any) -> tuple[int, int]:
    if isinstance(value, Mapping):
        return value["start"], value["end"]
    return value.start, value.end


def _slice_control_input(value: Any, start: int, end: int) -> Any:
    if value is None:
        return None
    sliced = []
    for item in _control_values(value):
        item_start, item_end = _control_span(item)
        if item_end <= start or item_start >= end:
            continue
        if item_start < start or item_end > end:
            raise ValueError("a protected annotation span crossed a chunk boundary")
        if isinstance(item, Mapping):
            rebased = dict(item)
            rebased["start"] = item_start - start
            rebased["end"] = item_end - start
        else:
            rebased = replace(item, start=item_start - start, end=item_end - start)
        sliced.append(rebased)
    return tuple(sliced)


def _merge_protected_boundaries(
    spans: Sequence[tuple[int, int]], protected: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and any(
            protected_start < merged[-1][1] < protected_end
            for protected_start, protected_end in protected
        ):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    segment = text[start:end]
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in re.finditer(r"[.!?]+(?=\s|$)|\n+", segment):
        split_end = match.end()
        while split_end < len(segment) and segment[split_end].isspace():
            split_end += 1
        if split_end > cursor:
            spans.append((start + cursor, start + split_end))
        cursor = split_end
    if cursor < len(segment):
        spans.append((start + cursor, end))
    return spans or [(start, end)]


def _word_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    segment = text[start:end]
    words = list(re.finditer(r"\S+", segment))
    if not words:
        return [(start, end)]
    spans: list[tuple[int, int]] = []
    cursor = 0
    for index in range(len(words)):
        split_end = words[index + 1].start() if index + 1 < len(words) else len(segment)
        if split_end > cursor:
            spans.append((start + cursor, start + split_end))
        cursor = split_end
    return spans


_TTS2_FRONTEND_FAMILIES = frozenset({"nano", "pico", "mini"})


def _tts2_frontend_spec(
    metadata: Mapping[str, Any], model_id: str | None
) -> tuple[str, str] | None:
    upstream_config = metadata.get("upstream_config")
    if not isinstance(upstream_config, Mapping):
        upstream_config = {}
    family = metadata.get("family")
    if not isinstance(family, str):
        family = upstream_config.get("family")
    if not isinstance(family, str) or family not in _TTS2_FRONTEND_FAMILIES:
        return None

    language: str | None = None
    prefix = f"kitten-tts-2-{family}-"
    if model_id and model_id.startswith(prefix):
        candidate = model_id[len(prefix) :].split("-", maxsplit=1)[0]
        if candidate not in {"int4", "int8"}:
            language = candidate

    for source in (metadata, upstream_config):
        if language:
            break
        for key in ("language", "default_language"):
            metadata_language = source.get(key)
            if (
                isinstance(metadata_language, str)
                and metadata_language
                and metadata_language != "multi"
            ):
                language = metadata_language
                break
    if not language:
        raise ValueError(f"Kitten TTS 2 {family} metadata does not declare a language")
    return str(family), language


def _tts2_voice_aliases(family: str, language: str) -> dict[str, str]:
    inventory_path = Path(__file__).parent / "data" / "tts2_frontends" / "voice_inventory.json"
    with inventory_path.open(encoding="utf-8") as file:
        inventory = json.load(file)
    aliases = inventory["families"][family]["voice_aliases"][language]
    return {alias: alias.split("-", maxsplit=1)[1] for alias in aliases}


class KittenVoice:
    def __init__(
        self,
        *,
        runtime: Any,
        voices_path: str | Path,
        metadata: Mapping[str, Any],
        model_ref: str | None,
        g2p: KittenG2P | None = None,
        g2p_config: KittenG2PConfig | None = None,
        model_id: str | None = None,
        sample_rate: int = 24000,
    ) -> None:
        _validate_g2p_options(g2p, g2p_config)
        self.runtime = runtime
        self.model_ref = model_ref
        self.model_id = model_id
        self.metadata = dict(metadata)
        self._capacity = capacity_for_model(
            self.model_id,
            self.metadata.get("source_revision"),
        )
        self.sample_rate = int(sample_rate)
        self._tts2_spec = _tts2_frontend_spec(self.metadata, self.model_id)
        self._tts2_family = self._tts2_spec[0] if self._tts2_spec is not None else None
        self._owns_g2p = g2p is None
        self.g2p: KittenG2P | KittenTTS2G2P
        if g2p is not None:
            self.g2p = g2p
        elif g2p_config is not None:
            self.g2p = KittenG2P(g2p_config)
        elif self._tts2_spec is not None:
            family, language = self._tts2_spec
            self.g2p = KittenTTS2G2P(
                family,
                language,
                resolver_config=g2p_config,
            )
        else:
            self.g2p = KittenG2P()
        self.g2p_config = getattr(self.g2p, "config", g2p_config)
        self.voice_bank = VoiceBank(
            voices_path,
            voice_aliases=self.metadata.get("voice_aliases"),
            speed_priors=self.metadata.get("speed_priors"),
        )
        self._closed = False
        self._last_voice_level_application: VoiceLevelApplication | None = None

    @classmethod
    def from_pretrained(
        cls,
        model: str = "kitten-tts-2-nano-en-int8",
        *,
        quality: str | None = None,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        refresh_catalog: bool = False,
        force_download: bool = False,
        catalog_url: str | None = None,
        providers: Sequence[Any] | str | None = None,
        provider_options: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
        session_options: Any | None = None,
        progress: Any | None = None,
        g2p: KittenG2P | None = None,
        g2p_config: KittenG2PConfig | None = None,
    ) -> KittenVoice:
        _validate_g2p_options(g2p, g2p_config)
        resolved = install_pretrained_model(
            model,
            quality=quality,
            cache_dir=cache_dir,
            offline=offline,
            refresh_catalog=refresh_catalog,
            force_download=force_download,
            catalog_url=catalog_url,
            progress=progress,
        )
        runtime = open_installed_model(
            resolved,
            providers=providers,
            provider_options=provider_options,
            session_options=session_options,
            cache_dir=cache_dir,
            offline=offline,
            catalog_url=catalog_url,
        )
        return cls(
            runtime=runtime,
            voices_path=resolved.voices_path,
            metadata=resolved.metadata,
            model_ref=resolved.ref,
            model_id=resolved.model_id,
            g2p=g2p,
            g2p_config=g2p_config,
            sample_rate=resolved.sample_rate,
        )

    @classmethod
    def from_local(
        cls,
        *,
        model_path: str | Path,
        voices_path: str | Path,
        config_path: str | Path | None = None,
        language: str | None = None,
        providers: Sequence[Any] | str | None = None,
        provider_options: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
        session_options: Any | None = None,
        g2p: KittenG2P | None = None,
        g2p_config: KittenG2PConfig | None = None,
    ) -> KittenVoice:
        _validate_g2p_options(g2p, g2p_config)
        metadata = load_local_config(config_path)
        if language is not None:
            metadata["language"] = language
        tts2_spec = _tts2_frontend_spec(metadata, None)
        if language is not None and tts2_spec is None:
            raise ValueError("language selection is only supported for Kitten TTS 2 local models")
        if tts2_spec is not None:
            family, selected_language = tts2_spec
            metadata["family"] = family
            metadata["language"] = selected_language
            upstream_config = metadata.get("upstream_config")
            if not isinstance(upstream_config, Mapping):
                upstream_config = {}
            if not isinstance(upstream_config.get("voice_aliases"), Mapping):
                metadata["voice_aliases"] = _tts2_voice_aliases(family, selected_language)
            languages = upstream_config.get("languages", {})
            selected_config = (
                languages.get(selected_language) if isinstance(languages, Mapping) else None
            )
            model_files = (
                selected_config.get("model_files") if isinstance(selected_config, Mapping) else None
            )
            if isinstance(model_files, Mapping):
                filename = Path(model_path).name
                for quality, model_filename in model_files.items():
                    if isinstance(model_filename, str) and Path(model_filename).name == filename:
                        metadata["quality"] = quality
                        metadata["selected_quality"] = quality
                        break
        runtime = open_local_model(
            model_path=model_path,
            voices_path=voices_path,
            metadata=metadata,
            providers=providers,
            provider_options=provider_options,
            session_options=session_options,
        )
        return cls(
            runtime=runtime,
            voices_path=voices_path,
            metadata=metadata,
            model_ref=None,
            g2p=g2p,
            g2p_config=g2p_config,
            sample_rate=int(metadata.get("sample_rate") or 24000),
        )

    @property
    def available_voices(self) -> tuple[str, ...]:
        return self.voice_bank.available_voices

    @property
    def default_voice(self) -> str:
        configured = self.metadata.get("default_voice")
        available = self.available_voices
        if isinstance(configured, str) and configured in available:
            return configured
        if self._tts2_family is not None:
            english_voice = next((name for name in available if name.startswith("en-")), None)
            if english_voice is not None:
                return english_voice
        if "Jasper" in available:
            return "Jasper"
        return available[0] if available else "Jasper"

    @property
    def voices(self) -> tuple[VoiceInfo, ...]:
        return tuple(
            VoiceInfo(name=name, internal_id=self.voice_bank.resolve(name))
            for name in self.available_voices
        )

    def calibration_key(self, voice: str) -> VoiceCalibrationKey | None:
        """Resolve a managed voice to its stable internal calibration identity."""
        if not self.model_id:
            return None
        internal_voice = self.voice_bank.resolve(voice)
        calibration_model_id = self.model_id
        if self._tts2_spec is not None:
            revision = self.metadata.get("source_revision")
            quality = self.metadata.get("selected_quality") or self.metadata.get("quality")
            if not isinstance(revision, str) or not revision:
                return None
            if not isinstance(quality, str) or not quality:
                return None
            family, language = self._tts2_spec
            calibration_model_id = f"kitten-tts-2-{family}/{revision}/{language}/{quality}"
        return VoiceCalibrationKey(
            model_source="kitten",
            model_id=calibration_model_id,
            voice=internal_voice,
        )

    @property
    def last_voice_level_application(self) -> VoiceLevelApplication | None:
        """Return the calibration decision made for the most recent synthesis."""
        return self._last_voice_level_application

    def _prepare_text(
        self,
        text: str,
        *,
        tokens: TokenInput = None,
        pronunciation_overrides: PronunciationInput = None,
    ) -> Any:
        if self._closed:
            raise RuntimeError("KittenVoice is closed")
        if not isinstance(text, str) or not text.strip():
            raise EmptyTextError("text must contain speakable content")

        method = self.g2p.phonemize_prepared
        if tokens is None and pronunciation_overrides is None:
            # Preserve the historical one-argument protocol for injected G2Ps.
            return method(text)

        try:
            parameters = signature(method).parameters
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "the injected G2P does not expose token/override request capabilities"
            ) from exc
        accepts_kwargs = any(
            parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        kwargs: dict[str, Any] = {}
        for name, value in (
            ("tokens", tokens),
            ("pronunciation_overrides", pronunciation_overrides),
        ):
            if value is None:
                continue
            if name not in parameters and not accepts_kwargs:
                raise TypeError(
                    f"the injected G2P does not support {name}; use KittenG2P "
                    "or a compatible frontend"
                )
            kwargs[name] = value
        return method(text, **kwargs)

    def _say_as_pronunciation_overrides(
        self,
        text: str,
        say_as: SayAsInput,
        pronunciation_overrides: PronunciationInput,
    ) -> PronunciationInput:
        if say_as is None:
            return pronunciation_overrides
        values = _control_values(say_as)
        if not values:
            return pronunciation_overrides

        backend = getattr(self.g2p, "backend", None)
        phonemize = getattr(backend, "phonemize", None)
        if not callable(phonemize):
            raise TypeError(
                "Kitten character spelling requires a G2P with an English phoneme backend"
            )

        existing = tuple(_control_values(pronunciation_overrides))
        generated: list[PronunciationOverride] = []
        previous_end = -1
        for value in values:
            if isinstance(value, Mapping):
                start = value.get("start")
                end = value.get("end")
                interpret_as = value.get("interpret_as")
                format_value = value.get("format")
                detail = value.get("detail")
            else:
                start = value.start
                end = value.end
                interpret_as = value.interpret_as
                format_value = value.format
                detail = value.detail
            if (
                type(start) is not int
                or type(end) is not int
                or start < 0
                or end <= start
                or end > len(text)
            ):
                raise ValueError(
                    "Kitten say_as span must be a non-empty range within the request text"
                )
            if start < previous_end:
                raise ValueError("Kitten say_as spans must not overlap")
            previous_end = end
            if interpret_as != "characters":
                raise ValueError(f"Kitten does not support say_as={interpret_as!r}")
            if format_value is not None or detail is not None:
                raise ValueError("Kitten say_as=characters does not support format or detail")
            if any(
                max(start, item_start) < min(end, item_end)
                for item_start, item_end in (_control_span(item) for item in existing)
            ):
                raise ValueError("say_as spans cannot overlap pronunciation overrides")

            names: list[str] = []
            for character in text[start:end]:
                if character.isspace():
                    continue
                if not character.isascii() or not character.isalnum():
                    raise ValueError(
                        "Kitten say_as=characters supports ASCII letters and digits only; "
                        f"unsupported character {character!r}"
                    )
                names.append(character.upper())
            if not names:
                raise ValueError("Kitten say_as=characters requires at least one letter or digit")

            phoneme_names = tuple(phonemize(name, language="en-us") for name in names)
            if any(not isinstance(value, str) or not value.strip() for value in phoneme_names):
                raise ValueError("Kitten phoneme backend returned an empty character name")
            generated.append(
                PronunciationOverride(start, end, " ".join(phoneme_names))
            )

        return (*existing, *generated)

    def _prepare_long_text_chunks(
        self,
        text: str,
        *,
        tokens: TokenInput,
        pronunciation_overrides: PronunciationInput,
    ) -> list[tuple[int, int, Any]]:
        protected = [
            _control_span(item)
            for values in (tokens, pronunciation_overrides)
            for item in _control_values(values)
        ]
        prepared_spans: dict[tuple[int, int], Any] = {}

        def prepare_span(start: int, end: int) -> Any:
            key = (start, end)
            if key not in prepared_spans:
                prepared_spans[key] = self._prepare_text(
                    text[start:end],
                    tokens=_slice_control_input(tokens, start, end),
                    pronunciation_overrides=_slice_control_input(
                        pronunciation_overrides, start, end
                    ),
                )
            return prepared_spans[key]

        safe_spans: list[tuple[int, int]] = []
        sentence_spans = _merge_protected_boundaries(_sentence_spans(text, 0, len(text)), protected)
        for start, end in sentence_spans:
            prepared = prepare_span(start, end)
            if len(prepared.token_ids) <= self._capacity.max_tokens:
                safe_spans.append((start, end))
                continue
            word_spans = _merge_protected_boundaries(_word_spans(text, start, end), protected)
            for word_start, word_end in word_spans:
                word_prepared = prepare_span(word_start, word_end)
                if len(word_prepared.token_ids) > self._capacity.max_tokens:
                    raise SynthesisInputTooLongError(
                        amount=len(word_prepared.token_ids),
                        maximum=self._capacity.max_tokens,
                        unit="model_tokens",
                    )
                safe_spans.append((word_start, word_end))

        chunks: list[tuple[int, int, Any]] = []
        chunk_start, chunk_end = safe_spans[0]
        chunk_prepared = prepare_span(chunk_start, chunk_end)
        for next_start, next_end in safe_spans[1:]:
            candidate = prepare_span(chunk_start, next_end)
            if len(candidate.token_ids) <= self._capacity.max_tokens:
                chunk_end = next_end
                chunk_prepared = candidate
                continue
            chunks.append((chunk_start, chunk_end, chunk_prepared))
            chunk_start, chunk_end = next_start, next_end
            chunk_prepared = prepare_span(chunk_start, chunk_end)
        chunks.append((chunk_start, chunk_end, chunk_prepared))
        return chunks

    def _g2p_configuration_identity(self) -> dict[str, Any]:
        config = self.g2p_config
        selected_sources = getattr(self.g2p, "pronunciation_identity", ())
        selected = [
            {key: value for key, value in source.items() if key != "path"}
            for source in selected_sources
            if isinstance(source, Mapping)
        ]
        identity: dict[str, Any] = {
            "implementation": f"{type(self.g2p).__module__}.{type(self.g2p).__qualname__}",
            "selected_sources": selected,
        }
        if isinstance(config, KittenG2PConfig):
            identity["config"] = {
                "language": config.language,
                "espeak_mode": config.espeak_mode,
                "lexicons": list(config.lexicons) if config.lexicons is not None else None,
                "g2lex_files": [
                    {
                        "name": Path(reference.path).name,
                        "sha256": reference.sha256,
                        "logical_sha256": reference.logical_sha256,
                    }
                    for reference in config.g2lex_files
                ],
                "lexicon_data_policy": config.lexicon_data_policy,
                "heteronym_policy": config.heteronym_policy,
            }
        return identity

    def measure_prepared(
        self,
        text: str,
        *,
        tokens: TokenInput = None,
        pronunciation_overrides: PronunciationInput = None,
        say_as: SayAsInput = None,
        config: SynthesisConfig | None = None,
    ) -> SynthesisMeasure:
        """Measure exact model tokens without acoustic inference."""
        synthesis_config = (
            config.validated() if config is not None else SynthesisConfig().validated()
        )
        if synthesis_config.long_text_split == "sentence" and self._tts2_spec is None:
            raise InvalidSynthesisConfigError(
                "long_text_split='sentence' is only supported for Kitten TTS 2 models"
            )
        pronunciation_overrides = self._say_as_pronunciation_overrides(
            text, say_as, pronunciation_overrides
        )
        frontend = self._prepare_text(
            text, tokens=tokens, pronunciation_overrides=pronunciation_overrides
        )
        chunks = [(0, len(text), frontend)]
        if (
            len(frontend.token_ids) > self._capacity.max_tokens
            and synthesis_config.long_text_split == "sentence"
        ):
            chunks = self._prepare_long_text_chunks(
                text, tokens=tokens, pronunciation_overrides=pronunciation_overrides
            )
        chunk_token_counts = tuple(len(prepared.token_ids) for _, _, prepared in chunks)
        token_count = sum(chunk_token_counts)
        split_counts = chunk_token_counts if len(chunks) > 1 else ()
        fits = (
            max(chunk_token_counts) <= self._capacity.max_tokens
            if split_counts
            else token_count <= self._capacity.max_tokens
        )
        return SynthesisMeasure(
            token_count=token_count,
            max_tokens=self._capacity.max_tokens,
            fits=fits,
            model_id=self.model_id,
            metadata={"capacity_policy_revision": self._capacity.policy_revision},
            chunk_token_counts=split_counts,
        )

    def synthesize_prepared(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        config: SynthesisConfig | None = None,
        tokens: TokenInput = None,
        pronunciation_overrides: PronunciationInput = None,
        say_as: SayAsInput = None,
    ) -> SynthesisResult:
        synthesis_config = (
            config.validated() if config is not None else SynthesisConfig(speed=speed).validated()
        )
        if synthesis_config.long_text_split == "sentence" and self._tts2_spec is None:
            raise InvalidSynthesisConfigError(
                "long_text_split='sentence' is only supported for Kitten TTS 2 models"
            )
        pronunciation_overrides = self._say_as_pronunciation_overrides(
            text, say_as, pronunciation_overrides
        )
        frontend = self._prepare_text(
            text, tokens=tokens, pronunciation_overrides=pronunciation_overrides
        )
        chunks = [(0, len(text), frontend)]
        if len(frontend.token_ids) > self._capacity.max_tokens:
            if synthesis_config.long_text_split == "none":
                raise SynthesisInputTooLongError(
                    amount=len(frontend.token_ids),
                    maximum=self._capacity.max_tokens,
                    unit="model_tokens",
                )
            chunks = self._prepare_long_text_chunks(
                text, tokens=tokens, pronunciation_overrides=pronunciation_overrides
            )

        chunk_token_counts = tuple(len(prepared.token_ids) for _, _, prepared in chunks)
        token_count = sum(chunk_token_counts)
        selected_voice = self.default_voice if voice is None else voice
        effective_speed = self.voice_bank.effective_speed(selected_voice, synthesis_config.speed)
        audio_chunks: list[np.ndarray] = []
        pronunciation_trace: list[Any] = []
        sample_rate = self.sample_rate
        for start, end, prepared in chunks:
            if self._tts2_spec is None:
                style = self.voice_bank.style_for(selected_voice, text_length=end - start)
            try:
                if self._tts2_spec is not None:
                    result = self.runtime.infer(
                        prepared.token_ids,
                        voice=selected_voice,
                        speed=effective_speed,
                    )
                else:
                    result = self.runtime.infer(
                        prepared.token_ids,
                        style=style,
                        speed=effective_speed,
                    )
            except KittenSynthError:
                raise
            except Exception as exc:
                raise ModelInferenceError("Kitten model inference failed") from exc
            chunk_audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(chunk_audio)):
                raise ValueError("audio must be finite")
            chunk_sample_rate = int(getattr(result, "sample_rate", 0) or self.sample_rate)
            if audio_chunks and chunk_sample_rate != sample_rate:
                raise ValueError("chunk sample rates must match")
            sample_rate = chunk_sample_rate
            audio_chunks.append(chunk_audio)
            pronunciation_trace.extend(
                asdict(replace(item, start=item.start + start, end=item.end + start))
                for item in prepared.pronunciation_trace
            )

        audio = np.concatenate(audio_chunks)
        calibration_key = self.calibration_key(selected_voice)
        audio, application = apply_voice_level_calibration(
            audio,
            synthesis_config.voice_level,
            calibration_key,
        )
        self._last_voice_level_application = application
        metadata = {
            "phonemes": " ".join(prepared.phonemes for _, _, prepared in chunks),
            "token_count": token_count,
            "dropped_symbols": tuple(
                symbol for _, _, prepared in chunks for symbol in prepared.dropped_symbols
            ),
            "pronunciation_trace": pronunciation_trace,
            "pronunciation_diagnostics": [
                asdict(item) for _, _, prepared in chunks for item in prepared.diagnostics
            ],
            "g2p_identity": self._g2p_configuration_identity(),
            "internal_voice": self.voice_bank.resolve(selected_voice),
            "model_id": self.model_id,
            "voice_level": {
                "mode": application.mode,
                "applied": application.applied,
                "gain_db": application.gain_db,
                "source": application.source,
                "calibration_key": str(application.key) if application.key else None,
                "reason": application.reason,
                "catalog_revision": application.catalog_revision,
            },
        }
        if len(chunks) > 1:
            metadata["chunk_count"] = len(chunks)
            metadata["chunk_token_counts"] = chunk_token_counts
        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            voice=selected_voice,
            model_ref=self.model_ref,
            speed=effective_speed,
            metadata=metadata,
        )

    # Small compatibility alias for callers migrating from the first MVP.
    synthesize_text = synthesize_prepared

    def diagnostics(self) -> dict[str, object]:
        runtime_diagnostics = getattr(self.runtime, "diagnostics", None)
        g2p_diagnostics = getattr(getattr(self.g2p, "backend", None), "diagnostics", None)
        return {
            "runtime": runtime_diagnostics()
            if callable(runtime_diagnostics)
            else runtime_diagnostics,
            "g2p": g2p_diagnostics,
            "g2p_identity": self._g2p_configuration_identity(),
        }

    def close(self) -> None:
        if self._closed:
            return
        close = getattr(self.runtime, "close", None)
        try:
            if callable(close):
                close()
        finally:
            try:
                if self._owns_g2p:
                    self.g2p.close()
            finally:
                self._closed = True

    def __enter__(self) -> KittenVoice:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
