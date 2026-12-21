# Overview

Flutter desktop app (Windows/macOS; Android compile-ready) showcasing on-device AI via the LiteRT `CompiledModel` C API (Dart FFI to the prebuilt `libLiteRt`; no `flutter_litert`, no `Interpreter`). Use cases: 4x image/video super-resolution (Real-ESRGAN) and text to speech (Kokoro-82M, Qwen3-TTS 0.6B with voice cloning). See `README.md` for features and requirements.

## Feature docs (read only the one you are working on)

- Upscaling (`lib/features/upscale/`): [docs/upscale.md](docs/upscale.md)
- Text to speech (`lib/features/tts/`, `tools/tts/`, `native/`): [docs/tts.md](docs/tts.md)

## Commands

```sh
py -I tools/fetch_litert_sdk.py   # once per clone: LiteRT headers + runtime libs (git-ignored)
flutter pub get
flutter run -d windows            # or -d macos
flutter analyze
flutter test                      # all unit tests
flutter test test/tiler_test.dart # single test file
```

Real-LiteRT integration tests (`integration_test/`) and tools are described in the feature docs. `test_driver/app_main.dart` is the same app with Flutter Driver enabled.

## Architecture

- **Inference runs in a long-lived background isolate** (`lib/core/inference/inference_worker.dart`) that owns the loaded model. Features send `WorkerTask` objects to it; each task executes next to the model. Cancellation is cooperative (tasks check between tiles). Never touch the model from the UI isolate.
- **One worker, one resident model, app-wide.** Controllers use `InferenceWorker.shared()` through a `WorkerClient`: each job runs inside `client.exclusive(...)` (other use cases wait their turn, so a model is never swapped out mid-task), `client.load(...)` evicts the previous client's model (it gets `onEvicted`), and `client.cancel()` only cancels that client's work. Unloading everything also destroys the LiteRT environment (GPU device) via `CompiledGraph.releaseEnvironment()`.
- `lib/core/litert/` is the only code that touches LiteRT: `ffi.dart` binds the C API exported by `libLiteRt` (headers in `litert_cc_sdk/litert/c`), `compiled_graph.dart` wraps CompiledModel (signatures by key, any dtype, host-memory or managed tensor buffers). GPU/CPU options are passed as TOML payloads (`gpu_options`, `cpu_options` opaque options), which is what the C++ SDK's option classes encode. `model_runner.dart` is the single-float-in/out runner (used by upscaling); `inference_options.dart` holds options plus per-OS accelerator capabilities.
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
- Tensor memory is calloc'd (zeroed). Garbage arena memory made the Kokoro graphs fail, or run about 20× slower under the old Interpreter. Staged (accelerator) tensors get their host copy lazily on first host access, so device-only state such as the KV cache has none; a never-touched staged input is uploaded as zeros.
- `litert_cc_sdk/` and `litert_runtime/` are git-ignored; `tools/fetch_litert_sdk.py` pins a dated snapshot (headers and libs must match). `--source local` swaps in DLLs/headers from a local LiteRT bazel build (`../LiteRT`) instead; re-run to switch back. Windows CMake, an Xcode run-script phase and Android `jniLibs` bundle the libs. Windows GPU needs `libLiteRtWebGpuAccelerator.dll` plus `dxcompiler.dll`/`dxil.dll` next to the exe.
- macOS: App Sandbox is intentionally disabled in `macos/Runner/*.entitlements` so `~/.litert-lm` and system ffmpeg are reachable.
