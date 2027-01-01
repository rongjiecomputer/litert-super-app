# Music generation: Jam and Collider (Magenta RealTime 2 on LiteRT)

Status: milestone 1 done (ports, MusicCoCa, engine, offline render); milestone 2 real-time playback done, Collider UI implemented (`lib/features/music/collider/`); milestone 3 Jam UI implemented (`lib/features/music/jam/`: QWERTY, on-screen piano, WinMM MIDI, Solo), Record and seed in place, Render for Jam pending (milestone 4).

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
| Graph layout | Default `fused`: `frame_step` (encoder, temporal step, 12 depth levels and sampling in one graph, host-supplied Gumbel noise) + decoder v3, all on WebGPU: 31.6 ms per 40 ms frame on the GTX 1050 (1.24× real time, 2027-01-01 matrix with the rebuilt LiteRT). `depthFrame` (`temporal_step` + `depth_frame`, 33.9 ms) and `split` (12 `depth_step` calls, host sampling) stay selectable; fp32 modes give identical codes for the same noise, and the dyn8 modes agree with each other. The remaining cost is weight traffic, not op count (ablations in `tools/mrt/README.md`); int4 weights are the untried next lever. |
| Precision | Generator: dynamic-range int8 (`*_dyn8.tflite`), ~4× smaller and ~25% faster than fp32; diverges from fp32 after a few notes but sounds musically fine (listened 2027-01-01). Decoder: fp32 only (dyn8 is 12 dB SNR). The GTX 1050 has no fp16 shaders, and fp16 weight-only export is a no-op. |
| Validation | Teacher-forced parity against the JAX reference (`magenta_rt/jax`) run on this PC; plus listening. |
| MusicCoCa | Use Google's `.tflite` files as-is. Text encoder + mapper + quantizer stay resident during a session; audio preprocessor + music encoder load on demand for an audio prompt and close afterwards. The text encoder is only correct on WebGPU with a LiteRT build that includes the ML Drift rank-2 + rank-3 constant broadcast fix (upstream `4fb4ac63c`, 2026-12-08). |
| Distribution | Converted models hosted at `rjxl/magenta-realtime-2-litert` (fused dyn8 + fp32, decoder), downloaded into `~/.litert-lm/models/<id>/`; MusicCoCa downloaded unmodified from Google's HF repo (pinned to `mrt2-2.1.0`). The fp32 fused graph (~930 MB) is an optional file: when it is present the Collider uses it (`MRT_PRECISION=dyn8|fp32` overrides). Credit Google DeepMind / Magenta RT (CC-BY-4.0). |
| Platforms | Windows (LiteRT WebGPU) required. macOS/Android not required for v1. |
| Perf bar | Best effort on the dev PC (GTX 1050, 3 GB VRAM). Offline render covers machines that are too slow. Show frame time as % of the 40 ms budget, dropout warning, buffer-size choice (2048/4096/8192 samples). |
| App entry | Two use cases, `Jam` and `Collider`, sharing one MRT engine/controller. |
| Audio out | Small native C lib (built via `hooks`): lock-free stereo float ring buffer written by the inference isolate, drained by a miniaudio 48 kHz callback. Underrun → zeros + dropped-frame counter. |
| Notes input (Jam) | QWERTY keyboard, on-screen piano, hardware MIDI devices (WinMM). Velocity ignored. Notes travel UI isolate → native note queue → inference isolate like the other live parameters; a key held across a model reset is pressed again after it. |
| Solo shaping | The output gate and the note-CFG ramp run per generated frame in the inference isolate (`SoloShaper`, `engine/solo_shaper.dart`), not in the audio callback as in the reference Jam: the ring sits between the two here, so shaping follows the notes at generation time (40 ms granularity, a gate that opens with the note instead of before it). One extra control cell (`MrtCtl.solo`) carries the mode. |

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

#### Collider status
Done: surface with up to 6 text/audio prompts and a listener (inverse-square
weights, 10 Hz leading+trailing throttle, weight-only changes never
re-encode), add (double-click, "+", shuffled suggestion deck), inline edit,
delete (trash zone at the right edge, Delete/Backspace), throw physics with
wall bounce, optional ball collisions and speed slider, prompt/volume rings,
loading rings, audio-file prompts (ffmpeg or WAV to 16 kHz mono, max 10 s),
Play/Reset/Volume, settings drawer (temperature, top-k, no drums, seed,
restore defaults, credits), frame-time %, buffer menu and dropout warning,
Render… to WAV (pauses live playback, restarts it after), Record to WAV,
layout and settings persisted (shared_preferences, `params.collider`).
Differences from the original: the trash zone is on the right edge (the
original CSS puts it on the left); Render writes WAV only (no MP3); recording
taps the generated audio before volume and fade-in; deleting an audio prompt
frees its slot but the engine keeps the cached embedding until the session
ends.

#### Collider stalls and the text-embedding cache
Measured on the GTX 1050 (`integration_test/music_collider_test.dart`, env
`COLLIDER_VARIANT` a/b/c/d, `PlayStats.profile` has the per-stage times):
- Generation alone is 34-39 ms per frame, so the 40 ms budget has little slack.
  Animating the surface (balls moving, 30 or 60 fps) did not measurably slow
  inference (34.1-34.8 ms vs 34.2 ms without the widget); the surface still
  animates at 30 fps while playing.
- A weight-only update re-blends cached embeddings and runs only the
  quantizer (CPU, 5-9 ms, 10 Hz = 6-9 % of the budget). Updates that move no
  weight by 0.004 or more are skipped.
- A typed prompt that was never encoded stalls generation for text encoder +
  mapper + quantizer: CPU text encoder about 700 + 100 + 8 ms (about 20
  frames, more than an 8192-sample buffer holds); GPU text encoder about 30 +
  100 + 8 ms (about 4 frames, absorbed by the buffer). The mapper (CPU) is the
  largest part once the text encoder is on the GPU.
- `ColliderLoadTask` attaches a persistent cache of text embeddings
  (`<cache>/music/musiccoca_text.bin`, append-only, keyed by lowercased text,
  invalidated by the model file sizes and accelerators) and pre-encodes the
  67 suggestion strings into it (30 s budget with a GPU text encoder, 6 s per
  launch with a CPU one), so dealing a deck card never encodes during play.
  Typed prompts are added to the cache when first encoded.

### Jam status
Done: one prompt (text or audio file) with a 400 ms typing debounce, Enter or
leaving the box sends at once (and only when the prompt changed), the model
resets after every applied prompt, preset rocker over the 39 genre / 28
instrument prompts (wraps, follows a typed prompt that matches a preset),
page colour from the prompt's first character, Jam/Solo tabs, Chaos elastic
slider (0.5/1.0/2.0 temperature with top-k 10/100/500, springs back to the
middle), Volume, Notes/Style strength (0-5, defaults 2.4/1.6), drums CFG 4.0,
settings drawer (temperature, top-k, Auto-Strum, No drums, seed, restore
defaults), Play/Reset, Record to WAV, buffer menu, frame-time % and dropout
warning, level meter, state persisted (`params.jam`: settings, mode, prompt,
rocker index, octave, MIDI device).

Notes: the computer keyboard plays from C4 (A W S E D F T G Y H U J K O L P ;
by physical key position, Z/X move the octave, -4..+4), the piano is
clickable with glissando and multi-touch, a MIDI device (WinMM
`midiInOpen`, `NativeCallable.listener`, polled every 2 s for hot-plug) turns
the computer keyboard off and shows C3..C5 widened by octaves when a note falls
outside. Several sources on one pitch are reference-counted, so the engine
hears one press. The first note starts playback. Releasing everything happens
on focus loss, a hidden page, a closed device and dispose.

Solo: `SOLO ` prefix on text prompts (an empty prompt is `silence`), unmask
width 127, output gate open while any key is held and fading linearly over 2 s
after the last release, note CFG at the slider value while held and ramping to
50 over the same 2 s, pause after 30 s without a note (a note resumes it).

Differences from the original: the page has no model selector (the Models page
downloads, the banner loads), the MIDI menu lists WinMM inputs by name, Render
is not offered in Jam (the offline render takes no notes; a notes-free render
is the same as Jam mode without keys) and a blur in the prompt box sends only
if the text changed (the original re-sends and resets every time).

#### Development
The Models page downloads the converted files from HF. To run against local exports set the environment variable
`MRT_MODEL_DIR` to the folder with the `.tflite` files (e.g.
`tools/mrt/.out`; the default mode needs
`mrt2_small_fused_b1_dyn8.tflite` and
`spectrostream_decoder_step_v3.tflite`) before starting the app. MusicCoCa
comes from `<MRT_MODEL_DIR>/musiccoca` if it exists, else from
`~/.litert-lm/models/mrt2-small/musiccoca`. Tests:
`flutter test test/music/collider_test.dart test/music/jam_test.dart
test/music/jam_widgets_test.dart`; on-device smoke tests:
`flutter test integration_test/music_collider_test.dart -d windows
--dart-define=MRT_DIR=tools/mrt/.out`, and
`integration_test/music_jam_test.dart` (real engine: Solo gate, held key across
a preset change, Jam mode).

## Milestones
1. `tools/mrt/` exporter with JAX parity checks; Dart engine that renders N seconds to WAV from a text prompt; profile on WebGPU and decide graph layout and precision.
2. Native ring buffer + miniaudio real-time playback; Collider UI.
3. Jam UI with QWERTY, piano and WinMM MIDI; Solo mode. **Done.**
4. Record, seed, render button polish; host converted models on HF.

## Reference facts
- Frame: 1920 stereo samples at 48 kHz (40 ms). Conditioning per frame: int32 `[141]` = 12 MusicCoCa tokens (last 6 masked) + 128 pitch states (off/sustain/onset/model-decides) + 1 drum token, offset by 7 reserved ids (mask id 6).
- CFG: `mrt2_small` is CFG-distilled and runs at batch 1; the three guidance scales (style, notes, drums) are binned in-graph into CFG tokens (published state metadata `signature_num_negative_inputs: 0`). The logit-space `[cond, neg_style, neg_notes]` batch (`logits = c + Σ s_i (c − n_i)`) is only an optional export mode. Sampling per RVQ level over its 1024-wide window: top-k then `argmax(logits + T·gumbel)`; `torch.sort`/`topk` lower to STABLEHLO_SORT, which LiteRT rejects, so in-graph top-k counts instead.
- Ported graphs and their contracts: `tools/mrt/README.md` (generator) and `tools/mrt/SPECTROSTREAM.md` (decoder; its audio lags its codes by one frame).
- Prompt blending: weighted mean of L2-normalized 768-d embeddings → L2-normalize → quantizer → 12 tokens. Text path: lowercase, SentencePiece, BOS=1, ≤127 tokens → text encoder → mapper(noise = numpy `RandomState(0).randn(768)`) → L2-normalize.
- After reset: 3 priming frames, ~40 ms fade-in.
- Source pointers: `magenta_rt/mlx/{depthformer,model,export,system}.py`, `magenta_rt/mlx/spectrostream/modeling.py`, `core/src/mlx_engine.cpp` (`populate_condition_tokens`, `reblend_musiccoca_tokens`, `generate_frame`), `core/src/realtime_runner.cpp`, `core/src/numpy_random_state.h`.
