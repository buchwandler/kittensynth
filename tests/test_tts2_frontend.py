from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from kitteng2p import KittenG2PConfig, LinguisticToken, PronunciationOverride

from kittensynth._tts2 import KittenTTS2G2P

FIXTURES = Path(__file__).parent / "fixtures"
FAMILIES = {
    "nano": "kittensynth_tts2_nano_v1",
    "pico": "kittensynth_tts2_pico_v1",
    "mini": "kittensynth_tts2_mini_v2",
}


def _reference_cases(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _frontend(family: str, language: str) -> KittenTTS2G2P:
    config_path = (
        Path(__file__).parents[1]
        / "kittensynth"
        / "data"
        / "tts2_frontends"
        / family
        / "frontend.json"
    )
    return KittenTTS2G2P(config_path=config_path, language=language)


def test_tts2_short_frontend_matches_pinned_references() -> None:
    for family, stem in FAMILIES.items():
        cases = _reference_cases(FIXTURES / f"{stem}_reference.jsonl")
        for case in cases:
            language = str(case["language"])
            frontend = _frontend(family, language)
            try:
                result = frontend.phonemize_prepared(str(case["input_text"]))
                expected = case["output"]
                assert result.phonemes == expected["phonemes"]
                assert list(result.dropped_symbols) == expected["dropped"]
                expected_ids = (0, *(frontend.vocab[char] for char in result.phonemes), 10, 0)
                assert result.token_ids == expected_ids
                if "token_chunks" in expected:
                    assert list(result.token_ids) == expected["token_chunks"][0]
            finally:
                frontend.close()


def test_tts2_long_frontend_matches_pinned_chunk_references() -> None:
    for family, stem in FAMILIES.items():
        cases = _reference_cases(FIXTURES / f"{stem}_long_reference.jsonl")
        for case in cases:
            language = str(case["language"])
            frontend = _frontend(family, language)
            try:
                chunks, result = frontend.frontend(str(case["input_text"]), language)
                expected = case["output"]
                assert chunks == expected["phoneme_chunks"]
                assert result.phonemes == expected["phonemes"]
                assert result.dropped == expected["dropped"]
                assert result.fallback == [tuple(item) for item in expected["fallback"]]
                assert result.skipped == expected["skipped"]
            finally:
                frontend.close()


def test_tts2_controls_use_request_relative_spans_and_reject_unknown_symbols() -> None:
    frontend = KittenTTS2G2P(
        config_path=Path(__file__).parents[1]
        / "kittensynth"
        / "data"
        / "tts2_frontends"
        / "nano"
        / "frontend.json",
        language="en",
        resolver_config=KittenG2PConfig(language="en"),
    )
    text = "Say Ada now."
    try:
        result = frontend.phonemize_prepared(
            text,
            tokens=[LinguisticToken(start=4, end=7, text="Ada", pos="PROPN")],
            pronunciation_overrides=[PronunciationOverride(start=4, end=7, phonemes="ˈeɪdə")],
        )
        assert "ˈeɪdə" in result.phonemes
        assert any(
            trace.source == "explicit" and trace.start == 4 and trace.end == 7
            for trace in result.pronunciation_trace
        )
        try:
            frontend.phonemize_prepared(
                text,
                pronunciation_overrides=[PronunciationOverride(start=4, end=7, phonemes="ˈʉ")],
            )
        except ValueError as exc:
            assert "unsupported IPA symbols" in str(exc)
        else:
            raise AssertionError("an unrepresentable override was silently accepted")
    finally:
        frontend.close()


def test_tts2_bart_fallback_runs_without_torch() -> None:
    script = """
import builtins
from pathlib import Path

original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise ModuleNotFoundError(f"torch import blocked: {name}")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import

from kittensynth._tts2 import KittenTTS2G2P
frontend = KittenTTS2G2P(
    config_path=Path("kittensynth/data/tts2_frontends/nano/frontend.json"),
    language="en",
)
result = frontend.frontend.g2p("en")("qzxwvu")
assert result.fallback == [("qzxwvu", "kjˈukvˌu", "BART")]
frontend.close()
"""
    root = Path(__file__).parents[1]
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
