from __future__ import annotations

import json
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from kittensynth import KittenVoice, SynthesisConfig
from kittensynth._tts2 import KittenTTS2G2P
from kittensynth.capacity import ModelCapacity
from kittensynth.errors import InvalidSynthesisConfigError, SynthesisInputTooLongError


@pytest.fixture(autouse=True)
def fake_espeak_backend(monkeypatch):
    class FakeBackend:
        def __init__(self, **kwargs):
            pass

        def phonemize(self, text, *, language):
            return "a" * len(text)

        def close(self):
            pass

    monkeypatch.setattr("kitteng2p.backends.espeak.EspeakBackend", FakeBackend)


class FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], dict[str, Any]]] = []

    def infer(self, token_ids, *, voice: str, speed: float):
        self.calls.append((tuple(token_ids), {"voice": voice, "speed": speed}))
        return SimpleNamespace(
            audio=np.array([0.0, 0.25, -0.25], dtype=np.float32), sample_rate=24000
        )

    def close(self) -> None:
        pass


def _voice_model(
    tmp_path: Path,
    *,
    model_id: str | None,
    metadata: dict[str, Any],
    styles: dict[str, np.ndarray],
) -> KittenVoice:
    voices_path = tmp_path / "voices.npz"
    np.savez(voices_path, **styles)
    return KittenVoice(
        runtime=FakeRuntime(),
        voices_path=voices_path,
        metadata=metadata,
        model_ref=f"kitten:{model_id}" if model_id else None,
        model_id=model_id,
    )


def test_from_pretrained_defaults_to_nano_english_int8() -> None:
    default = signature(KittenVoice.from_pretrained).parameters["model"].default
    assert default == "kitten-tts-2-nano-en-int8"


def test_tts2_model_metadata_selects_family_language_and_default_voice(
    tmp_path: Path,
) -> None:
    model = _voice_model(
        tmp_path,
        model_id="kitten-tts-2-mini-fr-int8",
        metadata={
            "upstream_config": {"family": "mini", "default_language": "en"},
            "voice_aliases": {"fr-amelie": "amelie"},
        },
        styles={"amelie": np.zeros((1, 4), dtype=np.float32)},
    )
    try:
        assert isinstance(model.g2p, KittenTTS2G2P)
        assert model.g2p.language == "fr"
        assert model.g2p.phonemizer_version == "v2"
        assert model.default_voice == "fr-amelie"
    finally:
        model.close()


def test_nano_model_uses_first_catalog_english_alias_as_default_voice(
    tmp_path: Path,
) -> None:
    model = _voice_model(
        tmp_path,
        model_id="kitten-tts-2-nano-en-int8",
        metadata={
            "family": "nano",
            "language": "en",
            "voice_aliases": {
                "de-anna": "anna",
                "en-danny": "danny",
                "en-edith": "edith",
            },
        },
        styles={
            "anna": np.zeros((1, 4), dtype=np.float32),
            "danny": np.zeros((1, 4), dtype=np.float32),
            "edith": np.zeros((1, 4), dtype=np.float32),
        },
    )
    try:
        assert model.default_voice == "en-danny"
    finally:
        model.close()


def test_tts2_passes_selected_voice_and_effective_speed(tmp_path: Path) -> None:
    model = _voice_model(
        tmp_path,
        model_id="kitten-tts-2-nano-en-int8",
        metadata={
            "family": "nano",
            "language": "en",
            "voice_aliases": {"en-danny": "danny", "en-edith": "edith"},
            "speed_priors": {"edith": 0.8},
        },
        styles={
            "danny": np.zeros((1, 4), dtype=np.float32),
            "edith": np.zeros((1, 4), dtype=np.float32),
        },
    )
    try:
        result = model.synthesize_prepared("Hello!", voice="en-edith", speed=1.25)
        assert result.voice == "en-edith"
        assert model.runtime.calls[0][1] == {"voice": "en-edith", "speed": 1.0}
    finally:
        model.close()


def test_from_local_supports_tts2_profile_language_and_voice_styles(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "type": "KITTEN2_TINY",
                "family": "mini",
                "sample_rate": 24000,
                "default_language": "en",
                "languages": {
                    "fr": {
                        "model_files": {
                            "int8": "mini_fr.onnx",
                            "int4": "mini_fr_int4.onnx",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    voices_path = tmp_path / "voices.npz"
    np.savez(voices_path, antoine=np.zeros((1, 4), dtype=np.float32))
    model_path = tmp_path / "mini_fr.onnx"
    runtime = FakeRuntime()
    monkeypatch.setattr("kittensynth.voice.open_local_model", lambda **kwargs: runtime)

    model = KittenVoice.from_local(
        model_path=model_path,
        voices_path=voices_path,
        config_path=config_path,
        language="fr",
    )
    try:
        assert isinstance(model.g2p, KittenTTS2G2P)
        assert model.g2p.language == "fr"
        assert model.available_voices == ("fr-antoine",)
        assert model.default_voice == "fr-antoine"
        assert model.metadata["runtime"]["profile"] == "KITTEN2_TINY"
        assert model.metadata["selected_quality"] == "int8"
        result = model.synthesize_prepared(
            "Bonjour Ada.",
            tokens=[{"start": 8, "end": 11, "text": "Ada", "pos": "PROPN"}],
            pronunciation_overrides=[{"start": 8, "end": 11, "phonemes": "ˈeɪdə"}],
        )
        token_ids, inference_kwargs = runtime.calls[0]
        assert result.voice == "fr-antoine"
        assert result.metadata is not None
        assert result.metadata["token_count"] == len(token_ids)
        assert result.metadata["internal_voice"] == "antoine"
        assert "ˈeɪdə" in result.metadata["phonemes"]
        assert any(
            trace["source"] == "explicit" and trace["start"] == 8 and trace["end"] == 11
            for trace in result.metadata["pronunciation_trace"]
        )
        assert inference_kwargs == {"voice": "fr-antoine", "speed": 1.0}
    finally:
        model.close()


def test_tts2_sentence_splitting_preserves_override_offsets_and_returns_one_result(
    tmp_path: Path,
) -> None:
    model = _voice_model(
        tmp_path,
        model_id="kitten-tts-2-nano-en-int8",
        metadata={
            "family": "nano",
            "language": "en",
            "voice_aliases": {"en-danny": "danny"},
        },
        styles={"danny": np.zeros((1, 4), dtype=np.float32)},
    )
    text = "Ada. Ada. Hi. Bye."
    overrides = [{"start": 0, "end": 8, "phonemes": "ˈeɪdə ˈeɪdə"}]
    try:
        first_chunk_count = len(
            model._prepare_text(text[:10], pronunciation_overrides=overrides).token_ids
        )
        model._capacity = ModelCapacity(first_chunk_count, "test")
        unsplit_measure = model.measure_prepared(text, pronunciation_overrides=overrides)
        assert not unsplit_measure.fits
        assert unsplit_measure.chunk_token_counts == ()
        with pytest.raises(SynthesisInputTooLongError):
            model.synthesize_prepared(text, pronunciation_overrides=overrides)
        assert model.runtime.calls == []

        config = SynthesisConfig(long_text_split="sentence")
        measure = model.measure_prepared(text, pronunciation_overrides=overrides, config=config)
        assert measure.fits
        assert len(measure.chunk_token_counts) >= 2
        assert sum(measure.chunk_token_counts) == measure.token_count

        result = model.synthesize_prepared(text, pronunciation_overrides=overrides, config=config)
        assert result.audio.size == len(measure.chunk_token_counts) * 3
        assert result.metadata is not None
        assert result.metadata["chunk_count"] == len(measure.chunk_token_counts)
        assert result.metadata["chunk_token_counts"] == measure.chunk_token_counts
        assert result.metadata["token_count"] == measure.token_count
        assert any(
            trace["source"] == "explicit" and trace["start"] == 0 and trace["end"] == 8
            for trace in result.metadata["pronunciation_trace"]
        )
        assert len(model.runtime.calls) == len(measure.chunk_token_counts)
        assert all(
            kwargs == {"voice": "en-danny", "speed": 1.0} for _, kwargs in model.runtime.calls
        )
    finally:
        model.close()


def test_tts2_calibration_key_scopes_family_revision_language_and_quality(
    tmp_path: Path,
) -> None:
    model = _voice_model(
        tmp_path,
        model_id="kitten-tts-2-nano",
        metadata={
            "family": "nano",
            "language": "en",
            "selected_quality": "int8",
            "source_revision": "revision-1",
            "voice_aliases": {"en-danny": "danny"},
        },
        styles={"danny": np.zeros((1, 4), dtype=np.float32)},
    )
    try:
        key = model.calibration_key("en-danny")
        assert str(key) == ("kitten:kitten-tts-2-nano/revision-1/en/int8:danny")
    finally:
        model.close()


def test_legacy_model_keeps_jasper_as_implicit_voice(tmp_path: Path) -> None:
    model = _voice_model(
        tmp_path,
        model_id="nano-0.8-int8",
        metadata={"voice_aliases": {"Jasper": "expr-voice-2-m"}},
        styles={"expr-voice-2-m": np.zeros((1, 4), dtype=np.float32)},
    )
    try:
        assert not isinstance(model.g2p, KittenTTS2G2P)
        assert model.default_voice == "Jasper"
    finally:
        model.close()


def test_legacy_model_keeps_long_text_splitting_disabled(tmp_path: Path) -> None:
    model = _voice_model(
        tmp_path,
        model_id="nano-0.8-int8",
        metadata={"voice_aliases": {"Jasper": "expr-voice-2-m"}},
        styles={"expr-voice-2-m": np.zeros((1, 4), dtype=np.float32)},
    )
    try:
        config = SynthesisConfig(long_text_split="sentence")
        with pytest.raises(InvalidSynthesisConfigError, match="only supported for Kitten TTS 2"):
            model.measure_prepared("hello", config=config)
        with pytest.raises(InvalidSynthesisConfigError, match="only supported for Kitten TTS 2"):
            model.synthesize_prepared("hello", config=config)
    finally:
        model.close()
