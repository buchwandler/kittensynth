from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kitteng2p import (
    KittenG2P,
    KittenG2PConfig,
    PhonemizeResult,
    PronunciationDiagnostic,
    PronunciationTrace,
)

from .frontend import Frontend, phonemize_v1, phonemize_v2


class KittenTTS2G2P:
    """Adapt the pinned Kitten TTS 2 frontend to KittenSynth's G2P protocol."""

    _kittensynth_owned = True

    def __init__(
        self,
        *,
        config_path: str | Path,
        language: str,
        resolver: Any | None = None,
        resolver_config: KittenG2PConfig | None = None,
    ) -> None:
        if resolver is not None and resolver_config is not None:
            raise ValueError("resolver and resolver_config cannot both be supplied")
        self.config_path = Path(config_path)
        with self.config_path.open(encoding="utf-8") as file:
            self.model_config = json.load(file)
        if language not in self.model_config["languages"]:
            raise ValueError(f"language {language!r} is not supported by this Kitten TTS 2 model")
        self.language = language
        language_config = self.model_config["languages"][language]
        self.phonemizer_version = language_config.get(
            "phonemizer", self.model_config.get("phonemizer", "v1")
        )
        if self.phonemizer_version not in {"v1", "v2"}:
            raise ValueError(f"unsupported Kitten TTS 2 phonemizer {self.phonemizer_version!r}")

        with (self.config_path.parent / self.model_config["vocab"]).open(encoding="utf-8") as file:
            self.vocab: dict[str, int] = json.load(file)
        g2p_dir = self.config_path.parent / self.model_config.get("g2p_dir", "g2p")
        self.frontend = Frontend(self.phonemizer_version, self.vocab, str(g2p_dir))
        self._language_g2p: Any | None = None
        self._resolver = resolver
        self._resolver_config = resolver_config
        self._owns_resolver = False
        self.config = getattr(resolver, "config", resolver_config)

    @property
    def pronunciation_identity(self) -> tuple[dict[str, Any], ...]:
        identity = getattr(self._resolver, "pronunciation_identity", ())
        return tuple(identity)

    def _g2p(self) -> Any:
        if self._language_g2p is None:
            self._language_g2p = self.frontend.g2p(self.language)
        return self._language_g2p

    def _needs_resolver(self, tokens: Any, pronunciation_overrides: Any) -> bool:
        if tokens is not None or pronunciation_overrides is not None or self._resolver is not None:
            return True
        config = self._resolver_config
        return bool(
            config is not None
            and (getattr(config, "lexicons", None) or getattr(config, "g2lex_files", None))
        )

    def _get_resolver(self) -> Any:
        if self._resolver is None:
            config = self._resolver_config or KittenG2PConfig(language=self.language)
            self._resolver = KittenG2P(config)
            self.config = getattr(self._resolver, "config", config)
            self._owns_resolver = True
        return self._resolver

    def _phonemize(self, text: str) -> tuple[str, set[str]]:
        result = self._g2p()(text)
        phonemes = result.phonemes
        if self.language == "en" and self.phonemizer_version == "v2":
            phonemes = phonemize_v2.fold_extra(phonemes)
        return phonemes, set(result.dropped)

    def _fold_control_phonemes(self, phonemes: str) -> str:
        module = phonemize_v2 if self.phonemizer_version == "v2" else phonemize_v1
        folded = phonemes
        for source, target in module.FOLD.items():
            folded = folded.replace(source, target)
        if self.language in {"ja", "zh"}:
            folded = "".join(char for char in folded if char not in module.CJK_STRIP)
        return folded

    def _phonemize_with_controls(
        self,
        text: str,
        traces: tuple[PronunciationTrace, ...],
    ) -> tuple[str, set[str]]:
        pieces: list[str] = []
        dropped: set[str] = set()
        cursor = 0

        def append(value: str, *, separate: bool = False) -> None:
            if not value:
                return
            if separate and pieces and not pieces[-1].endswith(" "):
                pieces.append(" ")
            pieces.append(value)

        for trace in traces:
            if trace.start < cursor:
                raise ValueError("pronunciation controls overlap")
            plain_text = text[cursor : trace.start]
            plain_phonemes, plain_dropped = self._phonemize(plain_text)
            dropped.update(plain_dropped)
            append(
                plain_phonemes,
                separate=bool(pieces and cursor < len(text) and text[cursor].isspace()),
            )

            replacement = self._fold_control_phonemes(trace.phonemes)
            unsupported = sorted({char for char in replacement if char not in self.vocab})
            if unsupported:
                raise ValueError(
                    f"Kitten TTS 2 {self.language} cannot encode pronunciation control at "
                    f"{trace.start}:{trace.end}; unsupported IPA symbols: {unsupported!r}"
                )
            append(
                replacement,
                separate=trace.start > 0 and text[trace.start - 1].isspace(),
            )
            cursor = trace.end

        suffix = text[cursor:]
        suffix_phonemes, suffix_dropped = self._phonemize(suffix)
        dropped.update(suffix_dropped)
        append(
            suffix_phonemes,
            separate=cursor < len(text) and text[cursor].isspace(),
        )
        return "".join(pieces), dropped

    def phonemize_prepared(
        self,
        text: str,
        *,
        tokens: Any = None,
        pronunciation_overrides: Any = None,
    ) -> PhonemizeResult:
        if not isinstance(text, str):
            raise TypeError("prepared text must be a string")
        traces: tuple[PronunciationTrace, ...] = ()
        diagnostics: tuple[PronunciationDiagnostic, ...] = ()
        if self._needs_resolver(tokens, pronunciation_overrides):
            resolved = self._get_resolver().phonemize_prepared(
                text,
                tokens=tokens,
                pronunciation_overrides=pronunciation_overrides,
            )
            traces = tuple(resolved.pronunciation_trace)
            diagnostics = tuple(resolved.diagnostics)
            controls = tuple(trace for trace in traces if trace.phonemes)
        else:
            controls = ()

        if controls:
            phonemes, dropped = self._phonemize_with_controls(text, controls)
        else:
            phonemes, dropped = self._phonemize(text)
        token_ids = (0, *(self.vocab[char] for char in phonemes), 10, 0)
        return PhonemizeResult(
            text=text,
            raw_phonemes=phonemes,
            phonemes=phonemes,
            token_ids=token_ids,
            language=self.language,
            dropped_symbols=tuple(sorted(dropped)),
            pronunciation_trace=traces,
            diagnostics=diagnostics,
        )

    def close(self) -> None:
        if self._owns_resolver:
            close = getattr(self._resolver, "close", None)
            if callable(close):
                close()
        self._resolver = None
        self._language_g2p = None
