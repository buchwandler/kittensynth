from __future__ import annotations

from dataclasses import replace
from typing import Any

from kitteng2p import (
    KittenG2PConfig,
    PhonemizeResult,
    PronunciationOverride,
)
from kitteng2p import (
    KittenTTS2G2P as ProfileTTS2G2P,
)

from ..tts2_normalization import normalize as normalize_english

_PUNCTUATION = frozenset(".,!?;:…")


class KittenTTS2G2P:
    """Apply KittenSynth's English preparation before the packaged TTS 2 frontend."""

    _kittensynth_owned = True

    def __init__(
        self,
        family: str,
        language: str,
        *,
        resolver_config: KittenG2PConfig | None = None,
        backend: Any | None = None,
    ) -> None:
        self._frontend = ProfileTTS2G2P(
            family,
            language,
            config=resolver_config,
            backend=backend,
        )
        self.profile = self._frontend.profile
        self.language = self.profile.language
        self.phonemizer_version = self.profile.phonemizer_version
        self.vocab = self.profile.vocabulary
        self.config = self._frontend.config
        self._closed = False

    @property
    def backend(self) -> Any:
        return self._frontend.backend

    @property
    def pronunciation_identity(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._frontend.pronunciation_identity)

    def _normalize(self, text: str) -> str:
        return normalize_english(text) if self.language == "en" else text

    def _needs_resolution(self, tokens: Any, pronunciation_overrides: Any) -> bool:
        return bool(
            tokens is not None
            or pronunciation_overrides is not None
            or self.config.lexicons
            or self.config.g2lex_files
        )

    def phonemize_prepared(
        self,
        text: str,
        *,
        tokens: Any = None,
        pronunciation_overrides: Any = None,
    ) -> PhonemizeResult:
        if self._closed:
            raise RuntimeError("KittenTTS2G2P is closed")
        if not isinstance(text, str):
            raise TypeError("prepared text must be a string")
        if self.language != "en":
            return self._frontend.phonemize_prepared(
                text,
                tokens=tokens,
                pronunciation_overrides=pronunciation_overrides,
            )

        if not self._needs_resolution(tokens, pronunciation_overrides):
            result = self._frontend.phonemize_prepared(self._normalize(text))
            return replace(result, text=text)

        resolved = self._frontend.phonemize_prepared(
            text,
            tokens=tokens,
            pronunciation_overrides=pronunciation_overrides,
        )
        controls = tuple(trace for trace in resolved.pronunciation_trace if trace.phonemes)
        if not controls:
            result = self._frontend.phonemize_prepared(self._normalize(text))
            return replace(
                result,
                text=text,
                pronunciation_trace=resolved.pronunciation_trace,
                diagnostics=(*resolved.diagnostics, *result.diagnostics),
            )

        return self._phonemize_with_controls(text, resolved, controls)

    def _phonemize_with_controls(
        self,
        text: str,
        resolved: PhonemizeResult,
        controls: tuple[Any, ...],
    ) -> PhonemizeResult:
        pieces: list[str] = []
        dropped: list[str] = []
        diagnostics = list(resolved.diagnostics)
        unpronounceable: list[str] = []
        cursor = 0

        def append(value: str, *, separate: bool = False) -> None:
            if not value:
                return
            if separate and pieces and not pieces[-1].endswith(" "):
                pieces.append(" ")
            pieces.append(value)

        def append_result(result: PhonemizeResult, *, separate: bool = False) -> None:
            append(result.phonemes, separate=separate)
            dropped.extend(result.dropped_symbols)
            diagnostics.extend(result.diagnostics)
            unpronounceable.extend(result.unpronounceable_words)

        for trace in controls:
            if trace.start < cursor:
                raise ValueError("pronunciation controls overlap")
            plain_text = text[cursor : trace.start]
            plain = self._frontend.phonemize_prepared(self._normalize(plain_text))
            append_result(
                plain,
                separate=bool(pieces and cursor < len(text) and text[cursor].isspace()),
            )

            control_text = text[trace.start : trace.end]
            override = PronunciationOverride(
                start=0,
                end=len(control_text),
                phonemes=trace.phonemes,
            )
            controlled = self._frontend.phonemize_prepared(
                control_text,
                pronunciation_overrides=(override,),
            )
            append_result(
                controlled,
                separate=trace.start > 0 and text[trace.start - 1].isspace(),
            )

            end = trace.end
            while end < len(text) and text[end] in _PUNCTUATION:
                end += 1
            append(text[trace.end : end])
            cursor = end

        suffix_text = text[cursor:]
        suffix = self._frontend.phonemize_prepared(self._normalize(suffix_text))
        append_result(
            suffix,
            separate=cursor < len(text) and text[cursor].isspace(),
        )
        phonemes = "".join(pieces)
        ids = tuple(self.vocab[symbol] for symbol in phonemes)
        return PhonemizeResult(
            text=text,
            raw_phonemes=phonemes,
            phonemes=phonemes,
            token_ids=(
                self.profile.frame_prefix_id,
                *ids,
                *self.profile.frame_suffix_ids,
            ),
            language=self.language,
            dropped_symbols=tuple(dict.fromkeys(dropped)),
            pronunciation_trace=resolved.pronunciation_trace,
            diagnostics=tuple(diagnostics),
            unpronounceable_words=tuple(dict.fromkeys(unpronounceable)),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._frontend.close()
        self._closed = True
