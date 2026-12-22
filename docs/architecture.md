# Architecture

## Ownership

| Concern                                               | Owner                                            |
| ----------------------------------------------------- | ------------------------------------------------ |
| semantic written-to-spoken preparation                | caller and KittenSynth English TTS 2 preparation |
| Kitten 0.8 G2P and token framing                      | `kitteng2p`                                      |
| Kitten TTS 2 profiles, vocabularies, G2P, and framing | `kitteng2p`                                      |
| voice alias/style-row selection                       | `kittensynth`                                    |
| speed-prior application                               | `kittensynth`                                    |
| opt-in TTS 2 text splitting and span rebasing         | `kittensynth`                                    |
| catalog/download/cache/integrity                      | `onnxvoice`                                      |
| ONNX Runtime session/providers                        | `onnxvoice`                                      |
| graph ABI + tail trimming                             | `onnxvoice` Kitten adapter                       |
| ordered G2Lex source selection + occurrence context   | `kitteng2p` (Kitten 0.8)                         |
| WAV/container output                                  | `kittensynth` convenience result                 |
| static per-model/per-voice level correction           | `kittensynth`                                    |
| BS.1770 calibration measurement tooling               | `benchmarks` / `audiosig`                        |
| final program loudness / mastering                    | caller                                           |

## Exact request measurement

Prepared-text measurement belongs to KittenSynth at the model-input boundary. It uses the same model-family frontend as synthesis and stops before acoustic inference:

```text
prepared text
  -> frontend selected by model family
  -> framed token IDs
  -> measurement boundary (exact model_tokens count)
  -> ONNX inference
```

`KittenVoice.measure_prepared(text, tokens=..., pronunciation_overrides=..., config=...)` uses the selected model family's frontend and stops before acoustic inference. The current capacity policy is 512 framed model-token IDs. With the default `long_text_split="none"`, an oversized synthesis request raises before inference. TTS 2 callers can opt in with `SynthesisConfig(long_text_split="sentence")`; sentence and whitespace boundaries are considered, protected annotation and override spans stay intact, and one result is returned after chunk inference. Split measurements report total `token_count`, per-inference `chunk_token_counts`, and `fits` based on the largest chunk.

Short real-asset inference was verified across the available TTS 2 matrix, but no graph-level maximum-length stress test was run; 512 remains the KittenSynth policy.

The request API forwards optional source-aligned token annotations and explicit IPA spans through the selected frontend. It preserves request-relative offsets when TTS 2 splitting is enabled. Kitten 0.8 callers continue using the existing `kitteng2p` normalization and G2Lex path.

## Static voice-level correction

Runtime calibration is an opt-in static gain lookup keyed by the exact managed model ID and Kitten internal voice/style ID. It never infers a managed identity for local models, measures loudness during synthesis, or performs dynamic normalization. The audio path is:

```text
runtime inference
 -> finite mono float32 validation
 -> static voice-level gain (when explicitly enabled)
 -> SynthesisResult
 -> WAV conversion/clamp on save
```

`SynthesisResult.save_wav()` clips to the PCM range. The benchmark therefore reviews predicted and measured peaks; clipping during WAV serialization is not a substitute for safe calibration. The default package mode remains off. See [benchmark documentation](https://github.com/buchwandler/kittensynth/blob/main/benchmarks/README.md) for the measurement/promotion workflow and packaged catalog provenance.

## Why G2P is separate

The Kitten 0.8 and Kitten TTS 2 profiles, eSpeak conversion, vocabulary encoding, and token framing live in `kitteng2p`. KittenSynth owns English TTS 2 text normalization and forwards annotation and pronunciation controls using offsets resolved against the original request.

## Required OnnxVoice adapter

```python
runtime.infer(token_ids, style=style, speed=speed)
```

OnnxVoice validates graph input dtype/rank for ONNX2 and KITTEN2_TINY runtimes. Its legacy v0.8 adapter also applies the upstream `[..., :-5000]` tail handling needed for parity.

## Public engine API and integration identity

`discover_models()` is KittenSynth's catalog-only public model/voice view. It delegates listing to OnnxVoice and never installs or opens artifacts. Frozen records expose display metadata, sample rate, public voice aliases, source revision, and catalog metadata. Explicit catalog defaults win; TTS 2 models without one choose the first English alias, while legacy models retain `Jasper` when listed, then the first alias. Voice demographics are never inferred from names.

`runtime_identity()` includes deterministic software and request-API versions but not model revisions or machine-local state. `request_api_contract()` advertises linguistic tokens, IPA overrides, measurement, and opt-in TTS 2 splitting. Unsupported whole-request phonemes, speaker selection, word timings, and Readio integration remain outside this package.

Public errors preserve failure categories: invalid requests use request-validation errors, catalog failures use `CatalogUnavailableError` (a `CatalogDiscoveryError` subtype), and graph execution failures use `ModelInferenceError`. OnnxVoice contract mismatches remain `OnnxVoiceContractError`.
