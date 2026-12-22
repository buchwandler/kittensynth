from __future__ import annotations

import subprocess
import wave
from pathlib import Path

from examples import run_all

LANGUAGES = {
    "da",
    "de",
    "en",
    "es",
    "fi",
    "fr",
    "hi",
    "it",
    "ja",
    "ko",
    "nl",
    "pt",
    "ru",
    "sv",
    "sw",
    "tr",
}


def test_expected_examples_are_discoverable():
    expected = {"basic.py", "all_voices.py"} | {f"language_{language}.py" for language in LANGUAGES}
    paths = run_all.example_paths()

    assert {path.name for path in paths} == expected
    assert all(path.name != "_language_samples.py" for path in paths)


def test_runner_validates_wavs_and_continues_after_failure(tmp_path, monkeypatch, capsys):
    output_root = tmp_path / "output"
    monkeypatch.setattr(run_all, "artefact_dir", lambda: output_root)
    paths = [
        run_all.PROJECT_ROOT / "examples/basic.py",
        run_all.PROJECT_ROOT / "examples/all_voices.py",
    ]
    launched = []

    def fake_run(command, *, cwd, env, check, text):
        name = Path(command[-1]).name
        launched.append(name)
        if name == "basic.py":
            return subprocess.CompletedProcess(command, 0)

        wav_path = Path(env["KITTENSYNTH_EXAMPLE_OUTPUT_DIR"]) / "sample.wav"
        with wave.open(str(wav_path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(24000)
            stream.writeframes(b"\\0\\0")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_all.subprocess, "run", fake_run)

    assert run_all.run_examples(paths) == 1
    assert launched == ["basic.py", "all_voices.py"]
    output = capsys.readouterr().out
    assert f"FAILED: {Path('examples/basic.py')}" in output
    assert f"PASSED: {Path('examples/all_voices.py')}" in output
