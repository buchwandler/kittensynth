from __future__ import annotations

import hashlib
from pathlib import Path

ASSET_DIGESTS = {
    "data/tts2_bart/config.json": (
        "8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4"
    ),
    "data/tts2_bart/decoder_initial.onnx": (
        "0ed6907940e6c99cd0dd9becbcb72501b86847aec51740ca31750e76557f3e4c"
    ),
    "data/tts2_bart/decoder_step.onnx": (
        "061377a33beab4d86cf7d44d7badf9e9caf1823c06a9d4b471b822879445c85e"
    ),
    "data/tts2_bart/encoder.onnx": (
        "73fa3d55defc8430d47e111aa2a67e32851c96993c1d6c268e0cf3b86593d2d7"
    ),
    "data/tts2_frontends/common/g2p/cmu_misaki_us.json": (
        "ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04"
    ),
    "data/tts2_frontends/common/vocab_v1.json": (
        "f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046"
    ),
    "data/tts2_frontends/common/vocab_v2.json": (
        "b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851"
    ),
    "data/tts2_frontends/mini/frontend.json": (
        "77f98c8cc98ff481211726e7a97776570784366e303aa34a802cc0d779ece2ff"
    ),
    "data/tts2_frontends/nano/frontend.json": (
        "d1d58f04335319a0a3fa1acb8510dc51285992bbe3f6e89146a93fe4c7bab163"
    ),
    "data/tts2_frontends/pico/frontend.json": (
        "e5f336e7d563e31fab36b4682769285badf0e69cf6ba141764dc2898bb2be295"
    ),
    "data/tts2_frontends/voice_inventory.json": (
        "8a69ae9c28fc6b0c69609dbb5efb736e1869d3de1d2031da8d7b36afe094a623"
    ),
}


def test_tts2_frontend_assets_match_pinned_digests() -> None:
    package_root = Path(__file__).parents[1] / "kittensynth"
    for relative_path, expected_digest in ASSET_DIGESTS.items():
        content = (package_root / relative_path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == expected_digest, relative_path
