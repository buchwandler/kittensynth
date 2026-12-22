# KittenSynth examples

These examples synthesize prepared, speakable text. They do not perform semantic text preparation or written-form expansion. The first managed run may download model assets; subsequent runs reuse the cache.

Managed examples need an ONNX Runtime provider and a working G2P runtime. For a CPU setup with bundled G2P:

```bash
python -m pip install "kittensynth[cpu,bundled-g2p]"
```

For GPU inference, install `kittensynth[gpu]` and a supported G2P runtime. A bare `pip install kittensynth` is provider-neutral and does not install ONNX Runtime.

## Multilingual listening examples

Each `language_*.py` script synthesizes the same short sample for the supported model families in that language, using explicit language-appropriate voices and calibrated voice levels. Nano and Pico are available for de, en, es, fr, hi, it, pt, and ru. Mini is available for all 16 languages below.

| Language          | Families         | Command                          |
| ----------------- | ---------------- | -------------------------------- |
| Danish (`da`)     | Mini             | `python examples/language_da.py` |
| German (`de`)     | Nano, Pico, Mini | `python examples/language_de.py` |
| English (`en`)    | Nano, Pico, Mini | `python examples/language_en.py` |
| Spanish (`es`)    | Nano, Pico, Mini | `python examples/language_es.py` |
| Finnish (`fi`)    | Mini             | `python examples/language_fi.py` |
| French (`fr`)     | Nano, Pico, Mini | `python examples/language_fr.py` |
| Hindi (`hi`)      | Nano, Pico, Mini | `python examples/language_hi.py` |
| Italian (`it`)    | Nano, Pico, Mini | `python examples/language_it.py` |
| Japanese (`ja`)   | Mini             | `python examples/language_ja.py` |
| Korean (`ko`)     | Mini             | `python examples/language_ko.py` |
| Dutch (`nl`)      | Mini             | `python examples/language_nl.py` |
| Portuguese (`pt`) | Nano, Pico, Mini | `python examples/language_pt.py` |
| Russian (`ru`)    | Nano, Pico, Mini | `python examples/language_ru.py` |
| Swedish (`sv`)    | Mini             | `python examples/language_sv.py` |
| Swahili (`sw`)    | Mini             | `python examples/language_sw.py` |
| Turkish (`tr`)    | Mini             | `python examples/language_tr.py` |

Each generated file is named `language_<code>/<family>-<code>.wav` under `example-artefacts/`, for example `example-artefacts/language_en/nano-en.wav`. Set `KITTENSYNTH_EXAMPLE_OUTPUT_DIR` to use another output root. The English example creates three WAVs; Mini-only languages create one.

The first run for a language may download its model assets. Running the all-examples runner can download many large assets and take considerable time. It runs each script in an isolated output directory, checks generated WAVs, and reports failures while continuing to the next script by default.

## Other examples

`basic.py` and `all_voices.py` use packaged per-model static gains by default. Pass `--raw` to `all_voices.py` to disable calibration for comparison.

```bash
python examples/basic.py
python examples/all_voices.py
python examples/all_voices.py --raw
python examples/run_all.py --list
python examples/run_all.py
```

`basic.py` accepts `KITTENSYNTH_EXAMPLE_MODEL` and `KITTENSYNTH_EXAMPLE_VOICE`. `all_voices.py` accepts `--model`, `--text`, `--speed`, `--cache-dir`, `--offline`, and `--refresh-catalog`; it opens one managed model and creates one WAV for each available voice plus a JSON manifest.
