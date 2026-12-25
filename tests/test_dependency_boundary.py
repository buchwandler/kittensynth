from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def test_tts2_frontend_dependencies_use_kitteng2p_without_legacy_g2p_packages():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    optional_deps = [
        dep for group in data["project"].get("optional-dependencies", {}).values() for dep in group
    ]
    lowered = " ".join((*deps, *optional_deps)).lower()

    assert "kitteng2p>=0.2.0,<0.3" in lowered
    assert "onnxvoice" in lowered
    assert "num2words" in lowered
    assert "misaki" not in lowered
    assert "kokorog2p" not in lowered
    assert "phonemizer" not in lowered
    assert "espeakng-loader" not in lowered
    assert "torch" not in lowered
    assert "transformers" not in lowered
    assert "espeakng-runtime" not in lowered


def test_supported_python_range_is_unchanged():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["requires-python"] == ">=3.10,<3.13"


def test_kitteng2p_dependency_floors_match_the_tts2_profile_release():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    base = next(dep for dep in data["project"]["dependencies"] if dep.startswith("kitteng2p"))
    bundled = data["project"]["optional-dependencies"]["bundled-g2p"][0]

    assert base == "kitteng2p>=0.2.0,<0.3"
    assert bundled == "kitteng2p[bundled]>=0.2.0,<0.3"


def test_onnxvoice_dependency_floor_supports_kitten_tts2_catalog():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = [
        *data["project"]["dependencies"],
        *(
            dependency
            for group in data["project"].get("optional-dependencies", {}).values()
            for dependency in group
        ),
    ]
    onnxvoice = [
        dependency
        for dependency in dependencies
        if dependency.split("[", 1)[0].startswith("onnxvoice")
    ]

    assert onnxvoice
    assert all(">=0.2.18,<0.3" in dependency for dependency in onnxvoice)
