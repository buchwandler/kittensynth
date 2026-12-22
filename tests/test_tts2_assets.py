from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def test_distribution_keeps_only_the_tts2_voice_inventory_assets():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]["kittensynth"]

    assert "data/tts2_frontends/voice_inventory.json" in package_data
    assert not any("tts2_bart" in pattern for pattern in package_data)
    assert not any("/g2p/" in pattern for pattern in package_data)
    assert (Path("kittensynth/data/tts2_frontends/voice_inventory.json")).is_file()
