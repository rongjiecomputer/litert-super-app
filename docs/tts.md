# Text to speech (Kokoro-82M, Qwen3-TTS 0.6B)

Code: `lib/features/tts/`. Shared runtime rules (worker, `WorkerClient`, memory) are in `AGENTS.md`.

## Architecture

Multi-graph pipelines implement `WorkerEngine` and are loaded into `ctx.engine` (not `ModelRunner`). They use raw `.tflite` graphs (both unpacked from their `.litertlm`; Qwen3's host tables and tokenizer come from the repo's `legacy/` folder) via `CompiledGraph` signatures (`engines/graph.dart`), with zero-copy tensor views (`inF`/`outF`) over host memory that is staged to the accelerator around each `invoke()` when the backend can't read host buffers directly.

Recurrent state (the Qwen3 talker's 224 MB KV cache) must not be staged per step: `GraphSignature.bindState`/`pipeTo` keep it on the device by swapping buffers (host copy on CPU). Qwen3 puts the talker and codec on the GPU and the MTP on the CPU.

Host-side DSP/text code is pure Dart and unit-tested against goldens in `test/goldens/tts/`. Audio streams to the UI as `TtsAudioChunk` progress messages and plays through `flutter_soloud`.

## Tests and tools

```sh
flutter test   # includes TTS dsp/tokenizer/g2p tests
flutter test integration_test/tts_pipeline_test.dart -d windows \
  --dart-define=TTS_ENGINES=kokoro,qwen3 --dart-define=OUT_DIR=...   # real LiteRT
py -I tools/tts/make_goldens.py   # regenerate goldens
```

`tools/tts/` also has the graph inspector and the speaker/codec encoder exporters.

## Model bundles

The `.litertlm` TTS bundles need LiteRT-LM omni, which has no Windows build or Dart bindings (the LiteRT-LM C API zip has no TTS entry points). The app unpacks the bundles itself (`lib/core/models/litertlm.dart`; `ModelSpec.bundle` downloads Kokoro's once and extracts the entries, and fetches only the needed sections of Qwen3's `qwen3_tts_int8_v2.litertlm` with range requests, `ModelBundle.ranged`).

Qwen3's bundle graphs: talker `prefill_32`/`decode`, MTP `mtp_step` + `head_0..14`, codec `decode_16/32/64` (input `codes`). The bundle's embedding graphs are unused (the legacy `.npy` tables are half the size).

## Custom op

`litert_custom_op.bidirectional_lstm` (the Kokoro acoustic graph in `kokoro_int8*_fp16.litertlm`) is not in `libLiteRt`. `native/bidirectional_lstm.c` implements it (port of LiteRT's `experimental/custom_ops/bidirectional_lstm`), `hook/build.dart` compiles it into the `litert_custom_ops` code asset (needs a C toolchain: MSVC/Xcode/NDK), and `lib/core/litert/custom_ops.dart` registers it on every `CompiledGraph`'s options. It calls LiteRT only through function pointers handed in from Dart. Verify with `tools/tts/check_bidirectional_lstm.py`.

## Kokoro (LiteRT-LM graphs)

- The acoustic graph takes the *second* half of the 256-float voice row (duration predictor) and the vocoder the *first* (decoder).
- `phoneme_length` is tokens + 2 (BOS/EOS = id 0); `speech_frame_length` frames are 600 samples each (384 max, then the chunk is split).
- The vocoder outputs `[11][46081]` magnitude/phase for `KokoroDsp.istft` (torch-style, verified against the ONNX export). Its WebGPU compile currently only works with local custom-built LiteRT dlls.
- The graphs have no speed input; speed is a WSOLA time stretch.

## Text normalization

`text/text_normalizer.dart` spells out numbers, dates, times, money, units, ranges, fractions and math symbols in the target language before synthesis. Qwen3 otherwise reads language-neutral tokens in the language of the voice prompt (a voice cloned from Japanese audio reads "3" as さん in English text, even with English selected).

- Qwen3 normalizes the target text in the selected language (English, Chinese, Japanese, Korean; `auto` and the other languages are left as is), before sentence grouping. The reference transcript uses the language saved in `.icl.json` (`language`, picked in the clone card, prefilled from the script); voices saved without it keep their transcript as typed.
- Kokoro's `EnglishTextNormalizer` is the same English path plus ASCII folding.
- Japanese uses kanji numbers (三本, not さんぼん) so the model keeps counter sound changes; Korean uses native numbers before counters (세 개, 세 시); Chinese uses 两 before measure words, digit-by-digit years and 幺 in digit runs, with Traditional output when the text has Traditional-only characters.
- Digit runs (≥5 digits without separators, unless they end in 000, or with a leading 0) and phone-shaped dash groups are read digit by digit. Slash dates are read only when the day is > 12 (03/04 stays a fraction). Latin letters (GPU, 5G) are left to the model.

## Qwen3 voice cloning

- Needs `speaker_encoder.tflite`, downloaded with the model from `rjxl/qwen3-tts-0.6b-encoders-litert` (or built by `tools/tts/export_qwen3_speaker_encoder.py`). Building needs `litert-torch`, which has no Windows wheels, so run it on Linux/macOS/WSL.
- Cloning with a reference transcript (ICL, upstream `x_vector_only_mode=False`) also needs `codec_encoder.tflite` (same repo, or `tools/tts/export_qwen3_codec_encoder.py`, same WSL requirement; `samples_<N>` buckets of 4/8 s, causal so the app zero-pads and keeps `ceil(n/1920)` frames).
- The talker graphs are unchanged: `Qwen3TtsEngine._buildPrompt` replaces the `first text token + codec_bos` row by the ICL block (`combineIcl` in `qwen3_icl.dart`: ref text + target text summed with `[codec_bos] + ref frame embeddings`). Synthesis seeds the codec window list with the ref frames (`emitted` starts after them) so the decoder has real left context and the reference is never emitted.
- A voice's reference lives in `voices/cloned/<name>.icl.json`.
- The ICL prompt is up to ~110 rows, so `_runPrefill` chains `prefill_32` chunks: it uses `bindState` for chunk-to-chunk KV and `handOffInputs` once into `decode` (not `pipeTo`, which would swap after every chunk).

## Platform

macOS mic access needs `NSMicrophoneUsageDescription` and the `com.apple.security.device.audio-input` entitlement (both set).
