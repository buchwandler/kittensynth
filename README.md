# kittensynth

KittenTTS synthesis layer with kitteng2p-managed text frontends and OnnxVoice acoustic inference.

## Installation

The base `pip install kittensynth` provides the frontend, discovery, and local-model plumbing. It does not install an ONNX Runtime provider or the optional Hugging Face download transport.

- `kittensynth[cpu]`: CPU ONNX Runtime plus managed Hugging Face downloads.
- `kittensynth[gpu]`: GPU ONNX Runtime plus managed Hugging Face downloads.
- `kittensynth[huggingface]`: managed Hub transport without selecting a runtime provider.
- `kittensynth[bundled-g2p]`: bundled G2P runtime.

Install the CPU provider, or GPU / bundled G2P support, with:

```bash
python -m pip install "kittensynth[cpu]"
python -m pip install "kittensynth[gpu]"
python -m pip install "kittensynth[cpu,bundled-g2p]"
```

Managed `from_pretrained()` downloads require network access on a cold cache, an ONNX Runtime provider, and a working G2P runtime. `kittensynth[cpu]` is the minimal managed CPU setup for the default TTS 2 model. Add `bundled-g2p` when using legacy Kitten 0.8 G2P resources.

Kitten TTS 2 Nano, Pico, and Mini use the packaged kitteng2p frontend profiles, vocabularies, and language mappings. KittenSynth keeps its English TTS 2 text normalization as a separate preparation step. Pronunciation uses Lexphon and eSpeak, without Misaki or a BART fallback.

## Documentation

- [Architecture](docs/architecture.md)
- [OnnxVoice contract](docs/onnxvoice-contract.md)
- [Calibration and benchmark methodology](benchmarks/README.md)

This MVP follows the same repository/package shape as PiperSynth/PiperG2P:

```text
pyproject.toml
kittensynth/
tests/
docs/
```

There is **no `src/` layer** and no hard-coded package version.

## Architecture

```text
prepared speakable text
        |
        v
frontend selected by model family
  - kitteng2p for Kitten 0.8
  - kitteng2p TTS 2 profile G2P for Kitten TTS 2
        |
        v
kittensynth
  - token capacity and opt-in TTS 2 splitting
  - voice alias/style row and speed policy
  - annotation/override span preservation
        |
        v
onnxvoice
  - catalogs/install/cache/integrity
  - ORT providers/sessions
  - Kitten 0.8 and TTS 2 graph ABI
        |
        v
float32 waveform
```

Kitten 0.8 and Kitten TTS 2 use `kitteng2p` for model-specific phonemization, vocabularies, and framing. KittenSynth keeps English TTS 2 written-form normalization as a separate preparation step and resolves request annotations against the original text so offsets remain stable.

## Required OnnxVoice contract

KittenSynth requires OnnxVoice `>=0.2.10,<0.3`. This range registers the built-in Kitten adapter and exposes:

```text
system = kitten
```

```python
runtime.infer(token_ids, style=style, speed=effective_speed)
```

The installation contains at least:

```text
role=model
role=voices
```

with 24 kHz metadata and Kitten voice aliases/speed priors.

## Managed model

```python
from kittensynth import KittenVoice

with KittenVoice.from_pretrained() as model:
    result = model.synthesize_prepared("Hello from KittenSynth.")
    result.save_wav("hello.wav")
```

`from_pretrained()` defaults to `kitten-tts-2-nano-en-int8`; `voice=None` selects the catalog-derived `en-danny` candidate. Legacy IDs such as `nano-0.8-int8` remain explicitly selectable and retain their `Jasper` default.

### Migration from Kitten 0.8

Existing model IDs and the `Jasper` alias remain supported. To keep the old frontend and voice set, continue selecting a legacy ID such as `nano-0.8-int8`. The new default is Kitten TTS 2 Nano English INT8; omit `voice` to use its `en-danny` catalog candidate. TTS 2 model IDs encode family, language, and quality, and local multi-language models accept `language=` in `from_local()`.

## Public discovery and Readio adapter contract

`discover_models()` exposes the OnnxVoice Kitten catalog as immutable `DiscoveredModel` and `DescribedVoice` records. It lists catalog data only: it does not install or open model artifacts. `language`, `offline`, `refresh`, `cache_dir`, and `catalog_url` are forwarded to the managed catalog layer. `source_revision` is available on each model and in its metadata; model-specific revisions belong with the model, not the global engine identity.

```python
from kittensynth import discover_models, runtime_identity

models = discover_models(language="en", offline=True)
for model in models:
    print(model.id, model.display_name, model.voice_ids, model.default_voice)

print(runtime_identity())
```

Explicit catalog defaults take precedence. For TTS 2 families without one, KittenSynth selects the first English alias; legacy models retain `Jasper` when listed, then the first public alias. Catalog-provided voice metadata is preserved. When a catalog provides only `metadata.voice_aliases`, voices are described with unknown gender and English language defaults; gender is never guessed from an alias.

`runtime_identity()` returns deterministic engine, KittenSynth, kitteng2p, OnnxVoice, and request-API versions without paths or machine-local state. `request_api_contract()` advertises measurement and opt-in long-text splitting, disabled by default; `SynthesisConfig(long_text_split="sentence")` is supported for TTS 2 only. KittenSynth forwards optional token annotations and IPA overrides without dropping spans, and supports request-level `say_as=characters` spans. Whole-request phonemes, speakers, word timings, and request-level voice controls remain unsupported. No Readio dependency is required.


`SayAsSpan(start, end, "characters")` spells ASCII letters and digits using their canonical English names. Whitespace inside the span is ignored. Other symbols, `format`, `detail`, and other interpretations are rejected during measurement. Character names use the request's English phoneme backend directly, so custom lexicons do not change how a character name is spoken.

## Measure prepared input without inference

`KittenVoice.measure_prepared(text)` uses the same model-family frontend as synthesis and returns exact model-token counts without acoustic inference:

```python
from kittensynth import KittenVoice

with KittenVoice.from_pretrained() as model:
    measure = model.measure_prepared("Prepared speakable text.")
    print(measure.token_count, measure.max_tokens, measure.fits)
```

KittenSynth currently enforces a 512-ID input limit, including the frontend frame `(0, *ids, 10, 0)`. With the default `long_text_split="none"`, an oversized synthesis request raises `SynthesisInputTooLongError`; text is never truncated.

For TTS 2 only, opt in with `SynthesisConfig(long_text_split="sentence")`. The frontend splits oversized requests at sentence boundaries, then at whitespace when a sentence itself is too long. Annotation and pronunciation-override spans are kept intact and traces remain request-relative. Chunk audio is concatenated into one `SynthesisResult`.

```python
from kittensynth import KittenVoice, SynthesisConfig

text = "First sentence. Second sentence. A longer prepared request."
config = SynthesisConfig(long_text_split="sentence")
with KittenVoice.from_pretrained() as model:
    measure = model.measure_prepared(text, config=config)
    print(measure.token_count, measure.chunk_token_counts, measure.fits)
    result = model.synthesize_prepared(text, config=config)
```

For split measurements, `token_count` is the total across all model inputs, `chunk_token_counts` reports each inference, and `fits` is true when every chunk fits the per-inference limit. Legacy Kitten 0.8 models keep splitting disabled.
`capacity_policy_revision` identifies the model, frontend, frame IDs, and input-capacity policy used for measurement. Measurement never initializes the acoustic inference runtime.

## Lexicons and request-level pronunciation context

For legacy Kitten 0.8 models, the KittenG2P default remains eSpeak-only. Select named G2Lex sources or pin local `.g2lex` files through `g2p_config`; source lists are ordered, and explicit IPA spans have highest precedence:

```python
from kittensynth import (
    G2LexFileRef,
    KittenG2PConfig,
    LinguisticToken,
    PronunciationOverride,
)

config = KittenG2PConfig(
    lexicons=("lexhint",),
    g2lex_files=(G2LexFileRef("pronunciations.g2lex", sha256="<sha256>"),),
)
text = "Read the record."
tokens = (
    LinguisticToken(
        9, 15, "record", pos="NOUN", tag="NN", lemma="record", morph=None
    ),
)
spans = (PronunciationOverride(9, 15, "ˈɹɛkɚd"),)

with KittenVoice.from_pretrained("nano-0.8-int8", g2p_config=config) as model:
    measure = model.measure_prepared(text, tokens=tokens, pronunciation_overrides=spans)
    result = model.synthesize_prepared(text, tokens=tokens, pronunciation_overrides=spans)
    assert measure.token_count == result.metadata["token_count"]
    print(result.metadata["pronunciation_trace"])
```

`LinguisticToken` needs only `start`, `end`, and `text` to locate a token. POS, tag, lemma, morphology, and language are optional context; `morph=None` is valid and should not be replaced with a placeholder. Requests without tokens remain valid and use KittenG2P's normal path. Measurement and synthesis pass the same tokens, overrides, and say-as spans through the same frontend, so their model-token counts and pronunciation choices agree. Result traces identify source, selector, content hashes, and the decision reason. Calls without a G2P configuration keep the historical eSpeak-only path; `g2p=` remains supported and cannot be combined with `g2p_config=`. `supports_linguistic_tokens=True` means optional source-aligned linguistic context is accepted; callers do not need to reproduce Kitteng2p's internal word boundaries.

## Local model

```python
from kittensynth import KittenVoice

with KittenVoice.from_local(
    model_path="kitten_tts_2_mini_fr.onnx",
    voices_path="voices_fr.npz",
    config_path="config.json",
    language="fr",
) as model:
    result = model.synthesize_prepared("Bonjour du modèle local.")
    result.save_wav("local.wav")
```

For legacy Kitten 0.8 local models, omit `language` and keep the existing voice aliases.

## Examples

Run the prepared-speech examples with a managed Kitten model:

```bash
python examples/basic.py
python examples/all_voices.py
python examples/run_all.py --list
```

The first managed run may download model assets. Generated WAVs and the all-voices manifest are written under `example-artefacts/` and intentionally gitignored. Use `python examples/run_all.py` to execute each example in an isolated output directory and validate its WAV files.

## CLI

The `kittensynth` command defaults to Nano English INT8 and its catalog-derived voice candidate. Long-text splitting remains off unless requested:

```bash
kittensynth "Prepared speech." -o speech.wav
kittensynth "A long prepared request." --long-text-split sentence -o long.wav
kittensynth "Legacy Kitten 0.8 request." --model nano-0.8-int8 --voice Jasper
```

## Static voice-level calibration

Calibration is an optional deterministic static gain correction. The package default remains `off` for backward compatibility; opt in explicitly:

```python
from kittensynth import KittenVoice, SynthesisConfig, VoiceLevelConfig

config = SynthesisConfig(
    speed=1.0,
    voice_level=VoiceLevelConfig(mode="calibrated"),
)
with KittenVoice.from_pretrained("nano-0.8-int8") as model:
    result = model.synthesize_prepared("Prepared speech.", voice="Jasper", config=config)
```

### Calibration defaults by interface

| Interface                                     | Default behavior                                          |
| --------------------------------------------- | --------------------------------------------------------- |
| Python `KittenVoice.synthesize_prepared(...)` | Calibration off                                           |
| `examples/basic.py`                           | Calibrated                                                |
| `examples/all_voices.py`                      | Calibrated; `--raw` disables it                           |
| `kittensynth` CLI                             | Calibration off; use `--voice-level calibrated` to opt in |

The CLI also accepts `--gain-db FLOAT` for an explicit static gain override. The API and CLI defaults remain off for backward compatibility.

### Speed precedence

When `config` is provided, `config.speed` is authoritative and the separate `speed=` argument is ignored:

```python
model.synthesize_prepared(
    "Prepared speech.",
    speed=1.2,  # ignored because config is supplied
    config=SynthesisConfig(speed=0.9),
)
```

Catalog lookup uses the exact managed model ID and internal voice/style ID, not the friendly alias. The packaged measured catalog covers all eight internal voices for `micro-0.8`, `mini-0.8`, `nano-0.8-int8`, and `nano-0.8-fp32`; local models do not inherit managed gains. A reviewed explicit `gain_db` override is available for a local model. Calibration is neither request-time loudness measurement nor dynamic normalization/limiting. See [benchmark documentation](benchmarks/README.md) for the reproducible measurement and promotion workflow and catalog provenance.

## Prepared-text boundary

KittenSynth's synthesis API accepts prepared text. English TTS 2 retains its existing written-form normalization
(numbers, currencies, dates, URLs, abbreviations) as a KittenSynth preparation step before G2P.

That keeps these packages independent:

```text
English TTS 2 preparation -> kitteng2p -> kittensynth -> onnxvoice
```

## Voice selection

The current v0.8 aliases are:

```text
Bella   -> expr-voice-2-f
Jasper  -> expr-voice-2-m
Luna    -> expr-voice-3-f
Bruno   -> expr-voice-3-m
Rosie   -> expr-voice-4-f
Hugo    -> expr-voice-4-m
Kiki    -> expr-voice-5-f
Leo     -> expr-voice-5-m
```

Kitten TTS 2 uses catalog aliases prefixed by language, such as `en-danny` and `fr-antoine`. The default Nano English candidate is `en-danny`, the first English alias in the pinned catalog. Use `discover_models(language=...)` to inspect installed model families, language variants, and voices.

The style row is selected exactly as upstream v0.8:

```python
min(len(text), style_rows - 1)
```

## Dynamic versioning

Both `kitteng2p` and `kittensynth` use the same Git-tag-driven `setuptools-scm` pattern:

```bash
git tag vX.Y.Z
python -m build
```

The source-ZIP fallback is `0.1.dev0`; installed `__version__` comes from distribution metadata.

## Development

For sibling checkout development:

```bash
python -m pip install -e ../kitteng2p
python -m pip install -e ".[dev]"
python -m pytest
```

Managed synthesis is provided by the Kitten adapter in OnnxVoice; see the examples and static calibration sections above for runnable usage.
