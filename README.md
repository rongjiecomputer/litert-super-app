# LiteRT Super App

A Flutter desktop app (Windows, macOS; Android compile-ready) that showcases
on-device AI use cases running on [LiteRT](https://ai.google.dev/edge/litert).
Everything runs through the LiteRT **`CompiledModel` C API**, called from Dart
FFI against the prebuilt `libLiteRt` runtime (no `flutter_litert` plugin, no
`Interpreter`).

**Use case 1 — Super-resolution:** 4× image and video upscaling with
[Real-ESRGAN x4 v3](https://huggingface.co/litert-community/real-esrgan-x4v3-litert).

**Use case 2 — Text to speech:** streamed speech synthesis with
[Kokoro-82M](https://huggingface.co/litert-community/Kokoro-82M) (English,
28 voices) and
[Qwen3-TTS 12Hz 0.6B Base](https://huggingface.co/litert-community/Qwen3-TTS-12Hz-0.6B-Base)
(10 languages, on-device voice cloning).

## Features

- **Left navigation rail** on desktop (extended labels ≥ 1280 px). Phones and
  narrow windows get a bottom navigation bar instead.
- **Per-use-case inference options**, saved between sessions:
  - Accelerator: CPU / GPU / NPU, filtered to what the current OS supports.
  - Precision: FP32 / FP16 (GPU only).
  - Run unsupported ops on the CPU, CPU thread count, and tile overlap.
- **Inference cost** for each run:
  - Model load/compile time, warm-up run, RAM at load.
  - Per-tile latency (avg / p50 / p90 / min / max) and throughput.
  - Decode, pre-process and post-process time.
  - RAM before / peak / after, and the process max RSS.
  - Which accelerators actually ran, including any CPU fallback.
  - A run history for comparing configurations.
- **Image:** open a file or drag and drop it, then compare before and after with a zoomable split view. Save as PNG or JPEG.
- **Video:** ffmpeg decodes raw frames, LiteRT upscales each one, and a second
  ffmpeg encodes H.264 and re-encodes the original audio. No temporary files
  are written. The view shows a live frame preview, fps and ETA, and you can
  cancel at any point.
- **Text to speech:** type text, pick an engine and a voice, and audio plays
  while it is still being generated. You can save the result as WAV. Qwen3-TTS
  can clone a voice from a short reference clip: drop or pick an audio file,
  or record one from the microphone. Cloned voices are saved for reuse. See
  [Text to speech](#text-to-speech) below.
- **Models page:** download, delete, or show a model in its folder. It also
  lists other models found in the shared folder, such as LiteRT-LM bundles.
- **Open with:** pass a file path on the command line
  (`ai_litert.exe photo.png`) to open it straight in the upscaler.

## Model storage

Desktop models live in `~/.litert-lm/models/<model-id>/`, the layout the
`litert-lm` CLI uses:

```
~/.litert-lm/
  models/real-esrgan-x4v3/realesr_general_x4v3.tflite   ← this app
  models/kokoro-82m/…, models/qwen3-tts-0.6b/…          ← this app (multi-file)
  models/gemma4-e2b/model.litertlm                      ← litert-lm CLI (listed, untouched)
  downloading/                                          ← partial downloads (*.part)
```

The app never modifies the CLI's `config.json` or `history`. On Android, the
same layout lives under the app's support directory.

## Text to speech

Both models ship as `.litertlm` bundles meant for LiteRT-LM's experimental
C++ "omni" runtime, which has no Windows build and no Dart bindings. The two
engines get around that differently:

- **Qwen3-TTS** uses the INT8 graphs inside `qwen3_tts_int8_v2.litertlm`
  (talker, MTP drafter, codec decoder), driven through `CompiledModel` by
  signature key. Only those three sections are fetched, with HTTP range
  requests (the bundle's own embedding graphs are twice the size of the
  `legacy/` `.npy` tables, which the host code reads instead, along with the
  tokenizer and demo voice). The MTP has a `mtp_step` signature plus one
  `head_<i>` signature per codebook, and the codec `decode_16/32/64` window
  signatures.
- **Kokoro** uses the quantized graphs inside its `.litertlm`. The sections of
  that container are plain `.tflite` files, so the app downloads
  `kokoro_int8_fp16.litertlm`, unpacks it itself
  (`lib/core/models/litertlm.dart`, the same split as `litert-lm unpack`),
  keeps the acoustic and vocoder graphs plus the English voices, and drops the
  bundle. The acoustic graph contains a custom `bidirectional_lstm` op that
  `libLiteRt` does not ship: `native/bidirectional_lstm.c` (a port of LiteRT's
  reference kernel) is compiled by a Dart build hook (`hook/build.dart`, needs a
  C toolchain) and registered through `LiteRtAddCustomOpKernelOption`.
  `tools/tts/check_bidirectional_lstm.py` checks it against NumPy.

**GPU placement is per graph.** With GPU selected, only graphs where it pays
off run there; the rest stay on CPU. Measured on a GTX 1050 (WebGPU over
Direct3D 12):

| Graph | CPU (8T) | GPU | Placement |
|---|---|---|---|
| Real-ESRGAN tile (upscaling) | 589 ms | 44 ms | GPU |
| Qwen3 codec decoder | ~5 s | ~0.6 s | GPU |
| Qwen3 talker decode | 85 ms (INT4 legacy graph) | 46 ms (INT8 bundle graph, KV cache kept on the GPU)* | GPU |
| Qwen3 MTP | 32 ms (FP32 legacy graph) | not tried: 16 dependent steps per frame | CPU |
| Kokoro acoustic (INT8) | 0.26–0.33 s | not possible: the custom LSTM op only has a CPU kernel | CPU |
| Kokoro vocoder (INT8, 9.6 s of audio) | 7.5–9 s | fails to compile on WebGPU (see below) | CPU, GPU tried first |

\*Measured in a debug build; the old INT4 graph took 215 ms on the GPU when
its KV cache (224 MB) was copied through the host every step. The INT8 talker
takes about 3 minutes to compile on the GPU the first time (nothing is cached
yet), and 1.3 s to prefill a short prompt.

The Kokoro-tts on WebGPU needs a [LiteRT bug fix](https://github.com/google-ai-edge/LiteRT/pull/12497) to compile.

| Engine | Download | What runs on the host (Dart) |
|---|---|---|
| Kokoro-82M | ~351 MB: `.litertlm` bundle (295 MB, unpacked: INT8 acoustic + vocoder, 28 voices), neural G2P, CMUdict | Text normalisation, CMUdict and neural G2P to misaki IPA, iSTFT, speaking rate (WSOLA time stretch) |
| Qwen3-TTS 0.6B | ~1.8 GB: INT8 talker and MTP and FP32 codec decoder (range-fetched from the `.litertlm`), embedding tables, tokenizer | Qwen2 BPE tokenizer, text-embedding lookup and projection MLP, KV-cache handling, top-k/temperature sampling, codec windowing |

- **Kokoro** is English-only on this path (US and GB voices); the
  multilingual front end is part of the omni runtime. The vocoder graph has a
  fixed 9.6 s output, so short texts cost as much as long ones. The graphs
  have no speed input, so the speed slider time-stretches the audio.
- **Qwen3-TTS** is a port of the reference host loop
  (`qwen3_tts_pipeline.py` in litert-samples). Audio starts after the first
  16 codec frames and then streams in 3 s windows. On CPU it is usually slower
  than real time, so playback pauses to buffer.
- **Voice cloning (Qwen3-TTS Base).** The talker is conditioned on a 1024-d
  speaker x-vector (reference audio only), or, when you also give the
  reference's transcript, additionally prompted with the reference audio as
  codec codes plus its text (upstream `x_vector_only_mode=False`, in-context
  learning). The transcript mode follows the speaker's delivery more closely
  but needs a reference of at most 8 s whose transcript matches word for word;
  it costs a longer prefill per sentence. The LiteRT repo ships neither
  encoder, so the app downloads converted ones with the model from
  [rjxl/qwen3-tts-0.6b-encoders-litert](https://huggingface.co/rjxl/qwen3-tts-0.6b-encoders-litert)
  (Apache-2.0, derived from the Qwen repos). To rebuild them yourself:

  ```sh
  # Linux/macOS (on Windows: inside WSL). litert-torch has no Windows wheels.
  python3 -m venv ~/litert-venv
  ~/litert-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch<2.15'
  ~/litert-venv/bin/pip install litert-torch safetensors librosa numpy requests
  ~/litert-venv/bin/python tools/tts/export_qwen3_speaker_encoder.py --out speaker_encoder.tflite
  ```

  The script downloads only the encoder weights (about 18 MB, using HTTP range
  requests on `Qwen/Qwen3-TTS-12Hz-0.6B-Base`). It exports fixed 3/6/10 s
  signatures and checks the result against PyTorch. Import the file from the
  "Clone a voice" card (replacing the download), or copy it to
  `~/.litert-lm/models/qwen3-tts-0.6b/speaker_encoder.tflite`.

  The transcript mode also needs the speech-tokenizer encoder (the codec
  *encoder*, which turns audio into codec codes), built the same way from
  `Qwen/Qwen3-TTS-Tokenizer-12Hz` (about 190 MB of encoder weights, fetched
  with range requests):

  ```sh
  ~/litert-venv/bin/python tools/tts/export_qwen3_codec_encoder.py --out codec_encoder.tflite
  ```

  It exports 4 s and 8 s signatures, and `--verify-with-qwen-tts` (needs
  `pip install qwen-tts`) compares its codes with the official tokenizer.
  Import it from the "Clone a voice" card (it is asked for once you type a
  transcript), or copy it next to the speaker encoder.

  Cloned voices are stored as `.npy` x-vectors in
  `models/qwen3-tts-0.6b/voices/cloned/`; a voice cloned with a transcript
  also has a `<name>.icl.json` (the transcript and its codec codes).

## Requirements

- Flutter 3.50+ (Dart 3.14). The UI uses `package:material_ui`.
- **LiteRT runtime and headers (once per clone).** They are not in git:

  ```sh
  py -I tools/fetch_litert_sdk.py                       # headers + this OS's runtime
  py -I tools/fetch_litert_sdk.py --platform android_arm64   # also Android
  py -I tools/fetch_litert_sdk.py --source local        # DLLs from a local LiteRT bazel build
  ```

  The script reads a pinned snapshot of Google's `litert_prebuilts.zip` using
  HTTP range requests, so it downloads about 40 MB instead of the 360 MB
  archive. It fills `litert_cc_sdk/` (C/C++ headers) and
  `litert_runtime/<platform>/` (`libLiteRt`, the GPU accelerator, and on
  Windows `dxcompiler.dll` / `dxil.dll` from the Windows SDK or the
  DirectXShaderCompiler release). The platform builds bundle those libraries
  into the app: `windows/CMakeLists.txt` (next to the `.exe`), an Xcode build
  phase on macOS (`Contents/Frameworks`) and `jniLibs` on Android.
  `--source local` takes `libLiteRt`, the WebGPU accelerator and the Dawn build from
  `bazel-bin` of a LiteRT checkout (`--litert-dir` or `$LITERT_DIR`, default `../LiteRT`;
  Windows only) and overlays that checkout's headers; run again without it to go back
  to the official prebuilts.
- **Video** (and non-WAV voice-cloning references): `ffmpeg` and `ffprobe`
  must be on PATH, or set in Settings.
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - The app also checks WinGet Links, Scoop, Chocolatey and the Homebrew folders.
- **Windows:** x64. GPU inference runs on WebGPU over Direct3D 12; the first
  run of a model compiles its shaders and can take tens of seconds.
- **macOS:** Apple Silicon only (the prebuilt runtime has no x86_64 build).
- **macOS:** App Sandbox is disabled in `macos/Runner/*.entitlements`. A
  sandboxed `HOME` would point into the app container, which hides the shared
  `~/.litert-lm` folder and the system ffmpeg. GPU runs on Metal and NPU on
  Core ML (Apple Silicon, macOS 14+).

## Run

```sh
flutter pub get
flutter run -d windows        # or -d macos
```

## Tests

```sh
flutter analyze
flutter test                  # tiler, options, paths, ffprobe, TTS DSP/tokenizer/G2P

# Real LiteRT on the host: CPU / GPU configs + PSNR vs CPU + ffmpeg video
flutter test integration_test/litert_pipeline_test.dart -d windows \
  --dart-define=SAMPLE_IMAGE=path/to/image.png \
  --dart-define=SAMPLE_VIDEO=path/to/clip.mp4 \
  --dart-define=VIDEO_FRAMES=60 --dart-define=OUT_DIR=path/to/out
```

```sh
# TTS engines on real LiteRT (needs the models; writes WAVs to OUT_DIR)
flutter test integration_test/tts_pipeline_test.dart -d windows \
  --dart-define=OUT_DIR=path/to/out [--dart-define=TTS_ENGINES=kokoro,qwen3] \
  [--dart-define=TTS_ACCEL=gpu]

# Compile + run any .tflite and print its signatures / accelerator / timings
$env:LITERT_SMOKE_MODEL = "path/to/model.tflite"; $env:LITERT_SMOKE_ARGS = "--gpu"
flutter test test/litert_smoke_test.dart

# Regenerate TTS goldens (tokenizer ids, mel reference); needs tokenizers + librosa
py -I tools/tts/make_goldens.py
```

`test_driver/app_main.dart` is the same app with Flutter Driver enabled, for
automated UI checks.

## Architecture

```
lib/
  app/            shell (nav rail / bar), use-case registry, services
  core/
    paths.dart                  ~/.litert-lm resolution
    models/                     ModelSpec, catalog, download manager
    litert/
      ffi.dart                  dart:ffi bindings to the libLiteRt C API
      compiled_graph.dart       CompiledModel: signatures, tensors, buffers, options
    inference/
      inference_options.dart    options + per-OS capabilities
      model_runner.dart         single float-in/float-out runner (upscaling)
      inference_worker.dart     long-lived isolate owning the model; runs WorkerTasks
    metrics/                    RunMetrics, RSS sampler, metrics panel
    widgets/                    options panel, model banner, section cards
  features/
    upscale/      tiler (pure Dart), worker tasks, ffmpeg pipeline, controller, UI
    tts/
      engines/    Kokoro + Qwen3-TTS pipelines (WorkerEngine), speaker encoder, sampling
      dsp/        FFT, mel, Kokoro iSTFT, WSOLA time stretch, WAV, resampling
      text/       Qwen BPE tokenizer, English G2P, .npy/.npz reader
      …           worker tasks, controller, streaming player, recorder, UI
tools/fetch_litert_sdk.py   downloads the LiteRT headers + prebuilt runtime
tools/tts/        graph inspector, golden generator, speaker-encoder exporter
    home/ models/ settings/
```

Inference runs in a background isolate, so the UI stays responsive. A use
case sends `WorkerTask` objects to that isolate, and each task runs next to
the loaded model there. Cancellation is cooperative: tasks check for it
between tiles (or between frames and chunks for TTS). Use cases whose models
don't fit the single float32 input/output `ModelRunner`, such as the
multi-graph TTS pipelines, load a `WorkerEngine` into the worker instead
(`ctx.engine`).

### Adding a use case

1. Add its `ModelSpec` to `lib/core/models/model_catalog.dart`. Models made
   of several files list them in `extraFiles`, using full URLs.
2. Create `lib/features/<name>/` with:
   - `WorkerTask`s for pre/post-processing around `ctx.requireRunner().run(...)`.
   - A controller that owns an `InferenceWorker`.
   - A page that reuses `InferenceOptionsPanel` and `MetricsPanel`.
3. Register it in `lib/app/use_cases.dart` by setting a `builder`. Entries
   without a builder show as "Planned" on Home.

## License

App code: MIT (see `LICENSE`). Models keep their own licenses; the Qwen3-TTS encoders are Apache-2.0, derived from [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) and [Qwen/Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz); the Magenta RealTime 2 conversion is CC-BY-4.0, derived from Google DeepMind's [google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2) (see [rjxl/magenta-realtime-2-litert](https://huggingface.co/rjxl/magenta-realtime-2-litert)).
