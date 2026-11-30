# Overview

Flutter desktop app (Windows/macOS; Android compile-ready) showcasing on-device AI via the LiteRT `CompiledModel` C API (Dart FFI to the prebuilt `libLiteRt`; no `flutter_litert`, no `Interpreter`). Use cases: 4x image/video super-resolution (Real-ESRGAN) and text to speech (Kokoro-82M, Qwen3-TTS 0.6B with voice cloning). See `README.md` for features and requirements.

## Commands

```sh
py -I tools/fetch_litert_sdk.py   # once per clone: LiteRT headers + runtime libs (git-ignored)
flutter pub get
flutter run -d windows            # or -d macos
flutter analyze
flutter test                      # unit tests (tiler, options, paths, ffprobe, TTS dsp/tokenizer/g2p)
flutter test test/tiler_test.dart # single test file
flutter test integration_test/litert_pipeline_test.dart -d windows \
  --dart-define=SAMPLE_IMAGE=... --dart-define=SAMPLE_VIDEO=... \
  --dart-define=VIDEO_FRAMES=60 --dart-define=OUT_DIR=...   # real LiteRT, needs the model downloaded
```

`integration_test/tts_pipeline_test.dart` runs both TTS engines on real LiteRT (`--dart-define=TTS_ENGINES=kokoro,qwen3 --dart-define=OUT_DIR=...`). `tools/tts/` has the graph inspector, golden generator (`py -I tools/tts/make_goldens.py`) and the speaker-encoder exporter.

`test_driver/app_main.dart` is the same app with Flutter Driver enabled.

## Architecture

- **Inference runs in a long-lived background isolate** (`lib/core/inference/inference_worker.dart`) that owns the loaded model. Features send `WorkerTask` objects to it; each task executes next to the model. Cancellation is cooperative (tasks check between tiles). Never touch the model from the UI isolate.
- **One worker, one resident model, app-wide.** Controllers use `InferenceWorker.shared()` through a `WorkerClient`: each job runs inside `client.exclusive(...)` (other use cases wait their turn, so a model is never swapped out mid-task), `client.load(...)` evicts the previous client's model (it gets `onEvicted`), and `client.cancel()` only cancels that client's work. Unloading everything also destroys the LiteRT environment (GPU device) via `CompiledGraph.releaseEnvironment()`.
- `lib/core/litert/` is the only code that touches LiteRT: `ffi.dart` binds the C API exported by `libLiteRt` (headers in `litert_cc_sdk/litert/c`), `compiled_graph.dart` wraps CompiledModel (signatures by key, any dtype, host-memory or managed tensor buffers). GPU/CPU options are passed as TOML payloads (`gpu_options`, `cpu_options` opaque options), which is what the C++ SDK's option classes encode. `model_runner.dart` is the single-float-in/out runner used by upscaling; `inference_options.dart` holds options plus per-OS accelerator capabilities.
- Upscale pipeline (`lib/features/upscale/`): `tiler.dart` is pure Dart (split/stitch with overlap); `upscale_tasks.dart` are the worker tasks; `ffmpeg.dart` streams raw frames through two ffmpeg processes (decode → LiteRT → encode, no temp files); `upscale_controller.dart` drives its `WorkerClient`.
- TTS (`lib/features/tts/`): multi-graph pipelines implement `WorkerEngine` and are loaded into `ctx.engine` (not `ModelRunner`). They use raw `.tflite` graphs (both unpacked from their `.litertlm`; Qwen3's host tables and tokenizer come from the repo's `legacy/` folder) via `CompiledGraph` signatures (`engines/graph.dart`), with zero-copy tensor views (`inF`/`outF`) over host memory that is staged to the accelerator around each `invoke()` when the backend can't read host buffers directly. Recurrent state (the Qwen3 talker's 224 MB KV cache) must not be staged per step: `GraphSignature.bindState`/`pipeTo` keep it on the device by swapping buffers (host copy on CPU). Qwen3 puts the talker and codec on the GPU and the MTP on the CPU. Host-side DSP/text code is pure Dart and unit-tested against goldens in `test/goldens/tts/`. Audio streams to the UI as `TtsAudioChunk` progress messages and plays through `flutter_soloud`.
- Use cases are registered in `lib/app/use_cases.dart` (entries without a `builder` show as "Planned"); models are declared in `lib/core/models/model_catalog.dart`. README has the add-a-use-case steps.
- Models live in the shared `~/.litert-lm/models/<model-id>/` folder (the `litert-lm` CLI layout); never modify that CLI's `config.json` or `history`. Partial downloads go in `~/.litert-lm/downloading/` as `*.part`.

## Memory efficiency

System RAM and VRAM are scarce on client devices; every new feature must keep its resident footprint minimal and freed promptly.

- **One resident model.** App code gets the worker from `InferenceWorker.shared()` (never `spawn()` its own; tests may), loads through `WorkerClient.load` inside `client.exclusive`, and handles `onEvicted`. Graphs live only in `ctx.runner`/`ctx.engine`; a short-lived graph (e.g. the speaker encoder) is closed in `finally`, followed by `CompiledGraph.releaseEnvironment()`.
- **Free on every path.** A failed load or warm-up closes whatever it opened. `WorkerEngine.close()` releases all graphs, file handles and tables. Close graphs before loading new ones, never after.
- **Keep accelerator data on the device.** Recurrent state uses `bindState`/`pipeTo`/`keepOnDevice`. Don't touch `data`/`inF`/`outF` of a staged tensor the host doesn't need: that allocates its host copy.
- **Don't inflate host data.** Keep large tables in their file dtype (`NpyHalfArray`) or read rows on demand (`NpyRowReader`) instead of up-casting or loading whole files. Avoid transient full copies of large buffers.
- **Stream, don't accumulate.** Process in tiles/chunks/frames, pipe through ffmpeg rather than temp files, send results with `TransferableTypedData`, cap UI previews, and don't keep large results in `ctx.scratch` longer than needed.
- **Measure.** Report RSS (`LoadInfo.rssDeltaBytes`, `RssSampler`) for new models or pipelines, and note the expected RAM/VRAM cost when it is significant.

## Gotchas

- UI uses `package:material_ui` (needs Flutter 3.50+/Dart 3.14).
- Video needs `ffmpeg`/`ffprobe` on PATH or set in Settings.
- The `.litertlm` TTS bundles need LiteRT-LM omni, which has no Windows build or Dart bindings (the LiteRT-LM C API zip has no TTS entry points). The app unpacks the bundles itself (`lib/core/models/litertlm.dart`; `ModelSpec.bundle` downloads Kokoro's once and extracts the entries, and fetches only the needed sections of Qwen3's `qwen3_tts_int8_v2.litertlm` with range requests, `ModelBundle.ranged`). Qwen3's bundle graphs: talker `prefill_32`/`decode`, MTP `mtp_step` + `head_0..14`, codec `decode_16/32/64` (input `codes`); the bundle's embedding graphs are unused (the legacy `.npy` tables are half the size).
- Tensor memory is calloc'd (zeroed). Garbage arena memory made the Kokoro graphs fail, or run about 20× slower under the old Interpreter. Staged (accelerator) tensors get their host copy lazily on first host access, so device-only state such as the KV cache has none; a never-touched staged input is uploaded as zeros.
- `litert_cc_sdk/` and `litert_runtime/` are git-ignored; `tools/fetch_litert_sdk.py` pins a dated snapshot (headers and libs must match). Windows CMake, an Xcode run-script phase and Android `jniLibs` bundle the libs. Windows GPU needs `libLiteRtWebGpuAccelerator.dll` plus `dxcompiler.dll`/`dxil.dll` next to the exe.
- Custom ops: `litert_custom_op.bidirectional_lstm` (the Kokoro acoustic graph in `kokoro_int8*_fp16.litertlm`) is not in `libLiteRt`. `native/bidirectional_lstm.c` implements it (port of LiteRT's `experimental/custom_ops/bidirectional_lstm`), `hook/build.dart` compiles it into the `litert_custom_ops` code asset (needs a C toolchain: MSVC/Xcode/NDK), and `lib/core/litert/custom_ops.dart` registers it on every `CompiledGraph`'s options. It calls LiteRT only through function pointers handed in from Dart. Verify with `tools/tts/check_bidirectional_lstm.py`.
- Kokoro (LiteRT-LM graphs): the acoustic graph takes the *second* half of the 256-float voice row (duration predictor) and the vocoder the *first* (decoder), `phoneme_length` is tokens + 2 (BOS/EOS = id 0), and `speech_frame_length` frames are 600 samples each (384 max, then the chunk is split). The vocoder outputs `[11][46081]` magnitude/phase for `KokoroDsp.istft` (torch-style, verified against the ONNX export). Its WebGPU compile currently only works with local custom-built LiteRT dlls. The graphs have no speed input; speed is a WSOLA time stretch.
- Qwen3 voice cloning needs `speaker_encoder.tflite`, built by `tools/tts/export_qwen3_speaker_encoder.py`. It needs `litert-torch`, which has no Windows wheels, so run it on Linux/macOS/WSL.
- Qwen3 cloning with a reference transcript (ICL, upstream `x_vector_only_mode=False`) also needs `codec_encoder.tflite` (`tools/tts/export_qwen3_codec_encoder.py`, same WSL requirement; `samples_<N>` buckets of 4/8 s, causal so the app zero-pads and keeps `ceil(n/1920)` frames). The talker graphs are unchanged: `Qwen3TtsEngine._buildPrompt` replaces the `first text token + codec_bos` row by the ICL block (`combineIcl` in `qwen3_icl.dart`: ref text + target text summed with `[codec_bos] + ref frame embeddings`), and synthesis seeds the codec window list with the ref frames (`emitted` starts after them) so the decoder has real left context and the reference is never emitted. A voice's reference lives in `voices/cloned/<name>.icl.json`. The ICL prompt is up to ~110 rows, so `_runPrefill` chains `prefill_32` chunks: it uses `bindState` for chunk-to-chunk KV and `handOffInputs` once into `decode` (not `pipeTo`, which would swap after every chunk).
- macOS mic access needs `NSMicrophoneUsageDescription` and the `com.apple.security.device.audio-input` entitlement (both set).
- macOS: App Sandbox is intentionally disabled in `macos/Runner/*.entitlements` so `~/.litert-lm` and system ffmpeg are reachable.
- `test-image.PNG` / `test-video.mp4` in the repo root are untracked local samples.
