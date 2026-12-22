from __future__ import annotations

from typing import Any

from kitteng2p import LinguisticToken, PronunciationOverride

from kittensynth._tts2 import KittenTTS2G2P
from kittensynth.tts2_normalization import normalize as normalize_english


class RecordingBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def phonemize(self, text: str, *, language: str) -> str:
        self.calls.append((text, language))
        return "a"

    def close(self) -> None:
        pass


def test_tts2_adapter_uses_packaged_profile_and_framing(monkeypatch: Any) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "kittensynth._tts2.frontend_adapter.normalize_english",
        lambda text: calls.append(text) or f"spoken {text}",
    )
    backend = RecordingBackend()
    frontend = KittenTTS2G2P("nano", "en", backend=backend)
    try:
        result = frontend.phonemize_prepared("3:45pm")
        assert calls == ["3:45pm"]
        assert backend.calls == [("spoken 3:45pm", "en-us")]
        assert result.text == "3:45pm"
        assert result.phonemes == "a"
        assert result.token_ids == (
            frontend.profile.frame_prefix_id,
            frontend.vocab["a"],
            *frontend.profile.frame_suffix_ids,
        )
    finally:
        frontend.close()


def test_tts2_controls_keep_raw_offsets_while_english_plain_text_is_normalized(
    monkeypatch: Any,
) -> None:
    normalized: list[str] = []
    monkeypatch.setattr(
        "kittensynth._tts2.frontend_adapter.normalize_english",
        lambda text: normalized.append(text) or text,
    )
    frontend = KittenTTS2G2P("nano", "en", backend=RecordingBackend())
    text = "Say Ada now."
    try:
        result = frontend.phonemize_prepared(
            text,
            tokens=(LinguisticToken(start=4, end=7, text="Ada", pos="PROPN"),),
            pronunciation_overrides=(
                PronunciationOverride(start=4, end=7, phonemes="ˈeɪdə"),
            ),
        )
        assert normalized == ["Say ", " now."]
        assert "ˈeɪdə" in result.phonemes
        assert any(
            trace.source == "explicit" and trace.start == 4 and trace.end == 7
            for trace in result.pronunciation_trace
        )
    finally:
        frontend.close()


def test_tts2_non_english_profiles_bypass_english_normalization(monkeypatch: Any) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "kittensynth._tts2.frontend_adapter.normalize_english",
        lambda text: calls.append(text) or text.upper(),
    )
    frontend = KittenTTS2G2P("mini", "fr", backend=RecordingBackend())
    try:
        result = frontend.phonemize_prepared("bonjour")
        assert calls == []
        assert result.language == "fr"
        assert frontend.phonemizer_version == "v2"
    finally:
        frontend.close()


def test_tts2_adapter_rejects_unrepresentable_pronunciation_overrides() -> None:
    frontend = KittenTTS2G2P("nano", "en", backend=RecordingBackend())
    try:


        try:
            frontend.phonemize_prepared(
                "Ada",
                pronunciation_overrides=(
                    PronunciationOverride(start=0, end=3, phonemes="ˈʉ"),
                ),
            )
        except ValueError as exc:
            assert "unsupported Kitten phoneme symbol" in str(exc)
        else:
            raise AssertionError("an unrepresentable override was silently accepted")
    finally:
        frontend.close()



def test_english_normalization_expands_times_and_iso_dates() -> None:
    assert normalize_english("The meeting is at 3:45pm on 2026-10-13.") == (
        "The meeting is at three forty-five PM on October thirteenth, twenty twenty-six."
    )
