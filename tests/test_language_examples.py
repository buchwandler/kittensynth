from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest

from examples import _language_samples as language_samples

EXPECTED_FAMILIES = {
    "da": {"mini"},
    "de": {"nano", "pico", "mini"},
    "en": {"nano", "pico", "mini"},
    "es": {"nano", "pico", "mini"},
    "fi": {"mini"},
    "fr": {"nano", "pico", "mini"},
    "hi": {"nano", "pico", "mini"},
    "it": {"nano", "pico", "mini"},
    "ja": {"mini"},
    "ko": {"mini"},
    "nl": {"mini"},
    "pt": {"nano", "pico", "mini"},
    "ru": {"nano", "pico", "mini"},
    "sv": {"mini"},
    "sw": {"mini"},
    "tr": {"mini"},
}


class FakeResult:
    def __init__(self, voice: str) -> None:
        self.voice = f"actual-{voice}"

    def save_wav(self, path: Path) -> None:
        path.write_bytes(b"mock wav")


def test_catalog_variants_and_language_voices_are_explicit() -> None:
    assert set(language_samples.LANGUAGE_SAMPLES) == set(EXPECTED_FAMILIES)

    for language, sample in language_samples.LANGUAGE_SAMPLES.items():
        assert sample.text
        assert {family for family, _ in sample.families} == EXPECTED_FAMILIES[language]
        for family, choice in sample.families:
            assert choice.model_id == f"kitten-tts-2-{family}-{language}-int8"
            assert choice.voice.startswith(f"{language}-")


@pytest.mark.parametrize("language", sorted(EXPECTED_FAMILIES))
def test_language_synthesis_uses_supported_models_and_one_text(
    language: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_root = tmp_path / "custom-output"
    monkeypatch.setenv("KITTENSYNTH_EXAMPLE_OUTPUT_DIR", str(output_root))
    opened: list[str] = []
    calls: list[tuple[str, str, str, object]] = []

    class FakeModel:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def __enter__(self) -> FakeModel:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def synthesize_prepared(self, text: str, *, voice: str, config: object) -> FakeResult:
            calls.append((self.model_id, text, voice, config))
            return FakeResult(voice)

    def from_pretrained(model_id: str) -> FakeModel:
        opened.append(model_id)
        return FakeModel(model_id)

    monkeypatch.setattr(language_samples.KittenVoice, "from_pretrained", from_pretrained)

    assert language_samples.run_language(language) == 0

    sample = language_samples.LANGUAGE_SAMPLES[language]
    expected_choices = [choice for _, choice in sample.families]
    assert opened == [choice.model_id for choice in expected_choices]
    assert [call[1] for call in calls] == [sample.text] * len(expected_choices)
    assert [call[2] for call in calls] == [choice.voice for choice in expected_choices]
    assert all(call[3].voice_level.mode == "calibrated" for call in calls)

    expected_paths = [
        output_root / f"language_{language}" / f"{family}-{language}.wav"
        for family, _ in sample.families
    ]
    assert all(path.is_file() for path in expected_paths)
    output = capsys.readouterr().out
    for choice, path in zip(expected_choices, expected_paths, strict=True):
        assert f"Model: {choice.model_id}" in output
        assert f"Voice: actual-{choice.voice}" in output
        assert f"WAV: {path}" in output


@pytest.mark.parametrize("language", sorted(EXPECTED_FAMILIES))
def test_language_entrypoint_is_directly_callable(
    language: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = import_module(f"examples.language_{language}")
    called: list[str] = []
    monkeypatch.setattr(module, "run_language", lambda value: called.append(value) or 0)

    assert module.main() == 0
    assert called == [language]


def test_model_errors_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_to_open(_: str) -> object:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(language_samples.KittenVoice, "from_pretrained", fail_to_open)

    with pytest.raises(RuntimeError, match="model unavailable"):
        language_samples.run_language("en")
