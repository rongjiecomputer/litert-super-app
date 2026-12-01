# Upscaling (Real-ESRGAN 4x, image and video)

Code: `lib/features/upscale/`. Shared runtime rules (worker, `WorkerClient`, memory) are in `AGENTS.md`.

## Pipeline

- `tiler.dart` is pure Dart: split/stitch with overlap.
- `upscale_tasks.dart` holds the worker tasks. They run on `ModelRunner` (`lib/core/litert/model_runner.dart`, single float tensor in/out) and check for cancellation between tiles.
- `ffmpeg.dart` streams raw frames through two ffmpeg processes (decode -> LiteRT -> encode, no temp files).
- `upscale_controller.dart` drives its `WorkerClient`.
- GPU/CPU options and per-OS accelerator capabilities are in `lib/core/litert/inference_options.dart`.

## Tests

```sh
flutter test test/tiler_test.dart     # also: options, paths, ffprobe unit tests
flutter test integration_test/litert_pipeline_test.dart -d windows \
  --dart-define=SAMPLE_IMAGE=... --dart-define=SAMPLE_VIDEO=... \
  --dart-define=VIDEO_FRAMES=60 --dart-define=OUT_DIR=...   # real LiteRT, needs the model downloaded
```

## Gotchas

- Video needs `ffmpeg`/`ffprobe` on PATH or set in Settings.
- `test-image.PNG` / `test-video.mp4` in the repo root are untracked local samples.
