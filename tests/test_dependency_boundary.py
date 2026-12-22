from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def test_tts2_frontend_dependencies_do_not_require_torch():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    lowered = " ".join(deps).lower()

    assert "kitteng2p" in lowered
    assert "onnxvoice" in lowered
    assert "misaki==0.9.4" in lowered
    assert "phonemizer==3.6.0" in lowered
    assert "espeakng-loader==0.2.4" in lowered
    assert "num2words" in lowered
    assert "torch" not in lowered
    assert "transformers" not in lowered
    assert "espeakng-runtime" not in lowered


def test_supported_python_range_matches_misaki():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["requires-python"] == ">=3.10,<3.13"


def test_kitteng2p_dependency_floors_match_the_verified_release():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    base = next(dep for dep in data["project"]["dependencies"] if dep.startswith("kitteng2p"))
    bundled = data["project"]["optional-dependencies"]["bundled-g2p"][0]

    assert base == "kitteng2p>=0.1.4,<0.2"
    assert bundled == "kitteng2p[bundled]>=0.1.4,<0.2"
