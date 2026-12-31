# Music generation: Jam and Collider (Magenta RealTime 2 on LiteRT)

Status: requirements agreed 2026-12-30; nothing implemented yet.

Recreates the Jam and Collider apps from Magenta RealTime 2
(`third_party/magenta-realtime`, examples `jam/` and `collider/`) on top of
LiteRT `CompiledModel`. Out of scope: modulation/gesture control, PCA
controls, DAW/plugin integration (AUv3, Max, Pd, SuperCollider), MRT3
audio-to-audio, live audio input, virtual MIDI ports.

## Decisions

| Topic | Decision |
|---|---|
| Model | `mrt2_small` (230M) first; keep the exporter generic so `mrt2_base` (2.4B) can follow. |
| Conversion | Reimplement generator + SpectroStream decoder in PyTorch under `tools/mrt/`, export with litert-torch from `checkpoints/mrt2_small.safetensors` (HF `google/magenta-realtime-2`, rev `mrt2-2.1.0`). |
| Graph layout | Decide after profiling: fused per-frame graph vs split graphs (temporal step / depth step / decoder) with CFG, top-k and Gumbel sampling on the host. |
| Precision | Decide after profiling: fp16 first for correctness, then try int8 weight-only. |
| Validation | Teacher-forced parity against the JAX reference (`magenta_rt/jax`) run on this PC; plus listening. |
| MusicCoCa | Use Google's `.tflite` files as-is. Text encoder + mapper + quantizer stay resident during a session; audio preprocessor + music encoder load on demand for an audio prompt and close afterwards. |
| Distribution | Converted models hosted on our own HF repo, downloaded into `~/.litert-lm/models/<id>/`; MusicCoCa downloaded from Google's HF repo. Credit Google DeepMind / Magenta RT (CC-BY-4.0). |
| Platforms | Windows (LiteRT WebGPU) required. macOS/Android not required for v1. |
| Perf bar | Best effort on the dev PC (GTX 1050, 3 GB VRAM). Offline render covers machines that are too slow. Show frame time as % of the 40 ms budget, dropout warning, buffer-size choice (2048/4096/8192 samples). |
| App entry | Two use cases, `Jam` and `Collider`, sharing one MRT engine/controller. |
| Audio out | Small native C lib (built via `hooks`): lock-free stereo float ring buffer written by the inference isolate, drained by a miniaudio 48 kHz callback. Underrun → zeros + dropped-frame counter. |
| Notes input (Jam) | QWERTY keyboard, on-screen piano, hardware MIDI devices (WinMM). Velocity ignored. |

## Features

### Shared
- Play/Pause (Space), Reset model, Volume (−60..0 dB), Settings (temperature 0–3, top-k 1–1024, No Drums), buffer size, frame-time/dropout indicator.
- Audio-file prompt: decode to 16 kHz mono, 10 s, loop-padded → MusicCoCa music encoder.
- **Render…** button (new): render N seconds from the current prompts/settings to WAV/MP3 with progress, not real time.
- **Record** live output to WAV/MP3 (new; ffmpeg pipe).
- **Seed** control for reproducible output (new).

### Jam
- One prompt (text or audio), 400 ms debounce, auto-reset model after each prompt encode, preset rocker (39 genre / 28 instrument prompts from `examples/common/react_ui/surface/promptSuggestion.ts`).
- Chaos elastic slider (temperature 0.5/1.0/2.0, top-k 10/100/500), Notes and Style strength (CFG 0–5, defaults 2.4 / 1.6), drums CFG 4.0 (hidden).
- Jam/Solo modes. Solo: `"SOLO "` prompt prefix, unmask width 127, 2 s output gate after release, note-CFG ramp to 50 after release, 30 s idle auto-pause.
- Settings add Auto-Strum (onset mode) and restore defaults. Auto-play on the first note.

### Collider
- Up to 6 prompts (text or audio) + listener on a 2D surface; weights = inverse-square distance, normalized; weight updates throttled to 10 Hz and re-blend cached embeddings (no re-encode).
- Add (double-click / button, shuffled preset deck), inline edit, delete (trash zone / Delete key).
- Physics: throw, wall bounce, optional ball collisions, speed slider.
- Persist prompts and positions between launches (new).
- Defaults: notes CFG 0, style CFG 5.0, buffer 8192.

## Milestones
1. `tools/mrt/` exporter with JAX parity checks; Dart engine that renders N seconds to WAV from a text prompt; profile on WebGPU and decide graph layout and precision.
2. Native ring buffer + miniaudio real-time playback; Collider UI.
3. Jam UI with QWERTY, piano and WinMM MIDI; Solo mode.
4. Record, seed, render button polish; host converted models on HF.

## Reference facts
- Frame: 1920 stereo samples at 48 kHz (40 ms). Conditioning per frame: int32 `[141]` = 12 MusicCoCa tokens (last 6 masked) + 128 pitch states (off/sustain/onset/model-decides) + 1 drum token, offset by 7 reserved ids (mask id 6).
- CFG: `mrt2_small` is CFG-distilled and runs at batch 1; the three guidance scales (style, notes, drums) are binned in-graph into CFG tokens (published state metadata `signature_num_negative_inputs: 0`). The logit-space `[cond, neg_style, neg_notes]` batch (`logits = c + Σ s_i (c − n_i)`) is only an optional export mode. Sampling per RVQ level over its 1024-wide window: top-k then `argmax(logits + T·gumbel)`; `torch.sort`/`topk` lower to STABLEHLO_SORT, which LiteRT rejects, so in-graph top-k counts instead.
- Ported graphs and their contracts: `tools/mrt/README.md` (generator) and `tools/mrt/SPECTROSTREAM.md` (decoder; its audio lags its codes by one frame).
- Prompt blending: weighted mean of L2-normalized 768-d embeddings → L2-normalize → quantizer → 12 tokens. Text path: lowercase, SentencePiece, BOS=1, ≤127 tokens → text encoder → mapper(noise = numpy `RandomState(0).randn(768)`) → L2-normalize.
- After reset: 3 priming frames, ~40 ms fade-in.
- Source pointers: `magenta_rt/mlx/{depthformer,model,export,system}.py`, `magenta_rt/mlx/spectrostream/modeling.py`, `core/src/mlx_engine.cpp` (`populate_condition_tokens`, `reblend_musiccoca_tokens`, `generate_frame`), `core/src/realtime_runner.cpp`, `core/src/numpy_random_state.h`.
