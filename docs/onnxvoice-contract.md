# OnnxVoice Kitten contract required by kittensynth

## Dependency and install contract

KittenSynth depends on OnnxVoice `>=0.2.10,<0.3`. The base package remains provider-neutral: it does not install ONNX Runtime. Optional dependencies are exposed as follows:

- `kittensynth[cpu]` installs OnnxVoice's CPU runtime and Hugging Face transport.
- `kittensynth[gpu]` installs OnnxVoice's GPU runtime and Hugging Face transport.
- `kittensynth[huggingface]` installs the transport without choosing an inference provider.
- `kittensynth[bundled-g2p]` installs the bundled G2P runtime.

The `from_pretrained()` Kitten catalog uses Hugging Face-backed artifacts, so CPU/GPU extras support managed downloads from a cold cache. Local-model users may keep the base package and select their provider arrangement separately; managed downloads use OnnxVoice's verified store and integrity checks.

The TTS 2 English frontend initializes its packaged BART fallback with `CPUExecutionProvider`; install an ONNX Runtime provider extra (`cpu` or `gpu`) for English TTS 2. It does not require PyTorch or Transformers. Other local models may continue using a provider arrangement appropriate to their model and language.

Register `system="kitten"`.

The managed installation should provide:

```text
artifact("model")
artifact("voices")
sample_rate = 24000
metadata.voice_aliases
metadata.speed_priors
metadata.runtime.profile = ONNX2 (0.8) or KITTEN2_TINY (TTS 2)
```

The runtime adapter surface used by this package is:

```python
InferenceResult infer(
    token_ids: Sequence[int],
    *,
    style: numpy.ndarray,
    speed: float = 1.0,
)
```

OnnxVoice should convert `token_ids` to the model's expected `[1, N]` integer tensor, normalize
`speed` to the expected float tensor, validate `style`, run the graph, trim the upstream v0.8 tail,
and return mono finite float32 audio.

## Kitten TTS 2 official frontend evidence

The reference implementation is pinned to KittenML/KittenTTS commit `7dbd28f8d5183a2c1657675977813c91fb6d2c0c` (Apache-2.0). Model repositories and revisions are pinned by OnnxVoice catalog commit `abd28627416611b68586f6b982ae4e9dae0f75c5`; `models.json` SHA-256 is `708cb1f84c6e43413e1779d9056b853122bc49eb8eefb310a66b71f83f27bb01`:

| Family | Phonemizer | Languages                                                      | Model revision                             | Vocabulary SHA-256 / entries                                             | Catalog voices / English-first alias |
| ------ | ---------- | -------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------ | ------------------------------------ |
| Nano   | v1         | de, en, es, fr, hi, it, pt, ru                                 | `0843ae614780b04e4260c91b601e374c4b81250d` | `f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046` / 119 | 37 / `en-danny`                      |
| Pico   | v1         | de, en, es, fr, hi, it, pt, ru                                 | `a5632deac7d92f6178db814d933eba746a97f2dc` | `f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046` / 119 | 30 / `en-edith`                      |
| Mini   | v2         | da, de, en, es, fi, fr, hi, it, ja, ko, nl, pt, ru, sv, sw, tr | `8e89ae2a718ee4bb893c67d67657e520e6112faf` | `b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851` / 120 | 118 / `en-danny`                     |

`tests/fixtures/kittensynth_tts2_catalog_inventory.json` records the complete per-language catalog voice aliases and pinned model revisions. The catalog has no explicit `default_voice` field; `en-danny` is Nano's first English alias and is the catalog-derived default candidate for its default language, not an explicit upstream default setting. The catalog contains 8, 8, and 16 voice packs for Nano, Pico, and Mini respectively.

Pinned upstream model `config.json` digests are Nano `165db76ea801f743b41ab922bdb50d0fcd40ea2b03db1dd0c9c3ce240cf73db7`, Pico `1600abd72549d49eca909e12778e3562a7999f2aa90686072952f48a427a63b2`, and Mini `fb960637bf495a6cd363044ca4fb5d358cb7eba7fb3eb233c1914455f64e72fa`. KittenSynth packages the pinned v1/v2 vocabularies, CMUdict data, family frontend configs, and the complete catalog voice alias inventory. The English BART ONNX config (`8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4`) and graphs are also packaged; `voice_inventory.json` has SHA-256 `8a69ae9c28fc6b0c69609dbb5efb736e1869d3de1d2031da8d7b36afe094a623`. `tests/test_tts2_assets.py` pins every package asset digest, including the BART encoder `73fa3d55defc8430d47e111aa2a67e32851c96993c1d6c268e0cf3b86593d2d7`, initial decoder `0ed6907940e6c99cd0dd9becbcb72501b86847aec51740ca31750e76557f3e4c`, and step decoder `061377a33beab4d86cf7d44d7badf9e9caf1823c06a9d4b471b822879445c85e`. The pinned configs and asset digests are checked before packaging.
The in-project frontend uses Misaki, phonemizer, and espeakng-loader for the upstream language paths. Its English BART fallback runs the packaged ONNX graphs through ONNX Runtime and imports neither PyTorch nor Transformers. The pinned references have exact parity for all 35 short cases and all 3 long cases across Nano v1, Pico v1, and Mini v2; these are frontend checks, not acoustic inference results.

Official framing is `[0, *vocabulary_ids, 10, 0]`; the runtime consumes `input_ids` as int64 `[1, T]`. The frontend maps parentheses to the comma vocabulary ID. English uses text normalization, Misaki, CMUdict, then the bundled BART G2P fallback. Nano/Pico use v1; Mini uses v2. The official model repository declares Apache-2.0 for model and bundled G2P assets. References: [pinned source](https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c), [small-model frontend contract](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/docs/kitten-tts-2-tiny.md), and [configured OnnxVoice catalog](https://raw.githubusercontent.com/buchwandler/kitten-onnx-bundles/main/catalog/models.json).

The pinned official frontend exposes text and language input and returns phoneme chunks; it has no public token-annotation or pronunciation-override arguments. Those controls have no upstream reference fixture. KittenSynth must preserve its own request semantics explicitly and must not silently discard unsupported spans.
Pinned reference captures completed with zero failures for 9 Nano v1 cases, 9 Pico v1 cases, and 17 Mini v2 cases across their supported languages. A long English input produced two official frontend chunks for each family. Captures and the benchmark comparison are linked as Taskledger implementation artifacts. The existing KittenG2P development frontend is not a compatible replacement: its comparison against Mini v2 had 0 exact phoneme-string matches across 14 scoreable cases; 3 cases were unscored. Its token codec is the legacy v0.8 codec, not the TTS 2 vocabulary.

The official reference runner used pinned KittenML source and test-only dependencies, including PyTorch; these are not production dependencies. Official frontend chunking is automatic at up to 350 phonemes. KittenSynth instead keeps splitting opt-in with `SynthesisConfig(long_text_split="sentence")` (default `"none"`), splitting oversized TTS 2 requests at sentence then whitespace boundaries. Token annotations and IPA override spans remain request-relative and are never silently dropped.

A local real-asset matrix used cached Hugging Face model snapshots through `KittenVoice.from_local`: 36 family/language/quality variants and 264 voice-style inferences passed. This covered Nano English INT8/INT4 (10 voices each), Pico English INT8/INT4 (4 each), and Mini across all 16 languages at both qualities (118 language-specific voices per quality). The 28 non-English Nano/Pico variants were unavailable. Managed `from_pretrained(..., offline=True)` still could not reopen Nano English INT8 because its corresponding OnnxVoice-managed installation was absent; the local snapshots remain usable through `from_local()`.

## Public discovery contract

KittenSynth lists the Kitten catalog with `OnnxVoice.list("kitten", language=..., refresh=...)` and reads voice descriptions with `list_voices`. The `offline`, `cache_dir`, and optional catalog source are applied when the manager is created. Listing does not call `install` or `open` and never downloads or initializes a model artifact.

Public `DiscoveredModel` records retain catalog ID/name/version/language/quality/sample rate/aliases, metadata, and stable source revision. Voice demographics remain unknown unless supplied. Explicit catalog defaults win; TTS 2 families without one select their first English catalog alias, while legacy models retain `Jasper` then the first alias.

Global `runtime_identity()` describes installed software versions and request API version only. Catalog/model revision data remains associated with each discovered model so global identity does not change with the selected catalog item.

## Kitten 0.8 model-input capacity

The supported Kitten 0.8 ONNX artifacts have a 512-row positional-embedding table. This is the hard maximum for the complete `input_ids` sequence sent to OnnxVoice. KittenG2P frames IDs as `(0, *ids, 10, 0)`, and those three frame IDs count toward the maximum.

KittenSynth's centralized capacity policy supplies `DiscoveredModel.max_tokens`, `measure_prepared().max_tokens`, synthesis preflight, and `SynthesisInputTooLongError`. `capacity_policy_revision` is derived from the policy, frame IDs, model revision, and installed frontend/runtime versions. Measurements use the exact framed IDs passed to inference and do not initialize acoustic inference. Over-limit synthesis rejects by default without truncation; TTS 2 splitting is opt-in as described above.

## TTS 2 input limit and splitting

The current KittenSynth policy also caps TTS 2 model inputs at 512 framed IDs. The real-asset matrix exercised short inference but did not establish the maximum supported length of every ONNX graph, so 512 remains a KittenSynth policy rather than a graph-level verified limit. `long_text_split="none"` is the default. `SynthesisConfig(long_text_split="sentence")` opts into sentence-first, then whitespace splitting for TTS 2; protected annotation and override spans cannot be cut. Measurements return total token count plus `chunk_token_counts`, and synthesis concatenates chunk audio into one result.
