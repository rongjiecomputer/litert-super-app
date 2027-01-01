# 2027-01-01 update: measurements on the rebuilt LiteRT runtime (no contract change)

With the rebuilt `libLiteRt`/WebGPU accelerator every v2 graph is 100% on the GPU, and the fused graph no
longer drops the temporal half to the CPU. GTX 1050, device-resident state, median ms per frame:

| Graph (dyn8 = `*_dyn8.tflite`, the files the app loads) | ops on GPU | ms |
|---|---|---|
| `temporal_b1_dyn8` | 1240/1240 | 11.0 |
| `depth_frame_b1_dyn8` | 1625/1625 | 10.7 |
| temporal + depth_frame (split) | | 21.7 |
| **`fused_b1_dyn8`** | 2864/2864 | **19.4-19.8** |
| `temporal_b1` fp32 | 1240/1240 | 22.9 |

`fused_b1_dyn8.tflite` is the fastest generator path (~2 ms under the split pair, one dispatch chain).
Experiments kept in the source (all parity-checked, same I/O contract, none faster, so the shipped files
are unchanged): one-hot sampler + folded adapter/embedding tables (`depth_frame` without
ARG_MAX/EMBEDDING_LOOKUP), sink slots inside the K/V concat with rank-3 caches (-208 temporal ops), FC-based
RMSNorm (`MRT_NORM_FC=1`), folded pre-norm scales (`MRT_FOLD_SCALE=1`, worse int8 quality: ctx cosine 0.990
vs 0.998). With ~2-3 us of GPU time per op saved, 17% fewer ops moved temporal by < 0.3 ms. Ablations
(temporal dyn8): no FFN -1.9 ms, no attention math -1.6 ms, state copies + invoke floor ~2 ms, weights int8 vs fp32
-12 ms: the remaining cost is weight traffic and per-layer projections, not op count. `MRT_ABL=noffn|noattn|nolayers|nosamp`
builds timing ablations only.

---

# CONTRACT v2 (WebGPU-friendly layouts) - supersedes the v1 interfaces below

Changed on 2026-12-30 after the WebGPU benchmark. v1 exports are kept as `*_v1.tflite`; every other
file name is unchanged and now holds v2. Numerics are unchanged (parity table in the report, <= 2e-6 relative).

| v1 | v2 |
|---|---|
| state `self_k/self_v/cross_k/cross_v [12,B,8,41,128]` (5D) | **4D `[12, B*8, 41, 128]`** (B-major, then head). WebGPU runs 5D slices/concats on the CPU. |
| input `n [1]` f32 in, `n` out | **`mask [1,42]` f32 input, no `n` output.** Host passes the additive window mask: slot j is 0 if `j >= 41 - min(frames_seen,41)` else `-30000`, where `frames_seen` counts frames before this step (`Depthformer.window_mask`). |
| `temporal_step` outputs `(ctx, sk, sv, ck, cv, n)` | `(ctx, sk, sv, ck, cv)` |
| `depth_step(context, prev_code, level [1] i32, depth_k, depth_v)` | `depth_step(context, prev_code [1] i32, level_onehot [1,12] f32, level_mask [1,12] f32, depth_k, depth_v)`; depth caches 4D `[2, B*6, 12, 128]`. `level_onehot` has a 1 at `level`; `level_mask[j]` is 0 for `j <= level` else `-30000` (`Depthformer.level_inputs`). |
| `frame_step(..., n, gumbel, temperature, top_k)` | `frame_step(..., mask, gumbel, temperature, top_k)` -> `(codes, sk, sv, ck, cv)` |
| - | new `depth_frame(context [B,1024], cfg_scales [1,3], gumbel [12,1024], temperature [1] f32, top_k [1] **f32**) -> tokens [1,12] i32` (`mrt2_small_depth_frame_b{1,3}.tflite`): all 12 levels with sampling in one graph. Outputs **raw window indices 0..1023**; host builds the next `prev_codes` as `6 + 1024*level + token`. |
| `frame_step(..., top_k [1] i32)` | `top_k` is **f32** in `frame_step` too (int->float CAST ran on the CPU). `frame_step` still returns unique ids. |

Why: LiteRT WebGPU falls back to the CPU for 5D slice/concat, GATHER_ND, POW and for compares/casts/clamps on scalar
level/counter tensors, and gives wrong results for some broadcast EQUAL / one-hot multiply+sum patterns
(`tools/mrt/lm_probe.py`, `integration_test/music_op_probe_test.dart`).

---

# tools/mrt: Magenta RealTime 2 generator (Depthformer) for LiteRT

PyTorch port of the `mrt2_small` generator, loaded straight from
`checkpoints/mrt2_small.safetensors`, shaped for `litert-torch` export. Spec: `docs/music.md`.
The codec decoder lives in `spectrostream*.py`; this package stops at the 12 RVQ tokens per frame.

All commands run inside WSL (`~/mrt-venv`), from the repo root, with `MAGENTA_HOME=~/magenta`.

| Script | Purpose |
|---|---|
| `depthformer.py` | The model (`load_model()`), split graphs, fused frame graph, samplers. |
| `depthformer_ref_jax.py` | Dumps teacher-forced JAX fp32 logits to `.out/depthformer_ref.npz` (own process: JAX + torch do not fit in 4 GB together). |
| `depthformer_parity.py` | Torch vs JAX parity (B=1, B=3), sampler and fused-vs-split checks, published initial state check. |
| `lm_export.py` | litert-torch smoke export of `temporal`, `depth`, `fused`; op histogram, size, CPU parity and ms/call. |

```sh
py=~/mrt-venv/bin/python
MAGENTA_HOME=~/magenta $py tools/mrt/depthformer_ref_jax.py 64
MAGENTA_HOME=~/magenta $py tools/mrt/depthformer_parity.py
MAGENTA_HOME=~/magenta $py tools/mrt/lm_export.py temporal --batch 1 3   # or depth / fused
```

## WebGPU results (GTX 1050 3 GB, LiteRT WebGPU fp32, B=1, ms per frame with state kept on device)

| Graph | v1 (host bench) | v2 fp32 | v2 dynamic-int8 (`*_dyn8.tflite`) |
|---|---|---|---|
| temporal_step | 32 (1070/1297 ops on GPU) | **19.8** (1240/1240 on GPU, cos 1.0 vs CPU) | **15.5** (1240/1240; cos 0.998 vs fp32 on random input; 202 MB; RSS +0.6 GB) |
| depth x12 as `depth_step` | 72 (12 x 6) | 74 (12 x 6.2, 189/189 on GPU, exact) - not worth it, per-call overhead | 5.2 per call |
| `depth_frame` (12 levels + sampling, 1 call) | - | **22.4** (1524/1625 on GPU) | ~18 (36 MB) |
| temporal + depth_frame | 104 | **42** | **~34** |
| fused `frame_step` | 70 (1536/2933, +3.5 GB RSS) | 60 (1525/2864 on GPU; RSS +2.5 GB) | **30.7** (RSS +0.83 GB, 227 MB) |

Weight-only int8 with explicit DEQUANTIZE (`lm_quant.py ... int8`) is accepted by WebGPU only partially (56 ops on CPU) and runs
543 ms/frame: unusable. Dynamic-range int8 (`dyn8`) runs fully on the GPU and is 4x smaller and ~25% faster. `fp16` weight-only is a
no-op in `litert_quantizer` 0.13. Dequantization quality has only been checked as cosine on random inputs: listen before shipping.

Still on the CPU in `depth_frame` B=1: ~100 ops (sampler compare/select/argmax/cast chain, per level ~8). B=3 `depth_frame` falls back almost
entirely (CFG combine on 1-element scale slices); mrt2_small is CFG-distilled, so B=1 is the intended mode.

## Graph interfaces (fp32, B = CFG arity)

`cond` is `[B,1,141]` int32 with ids already offset: MusicCoCa/pitch/drum raw token + 7, mask = 6
(MusicCoCa levels 6..11 are always 6, see `kMusicCoCaMaskedTailLevels`). Row 0 is the positive
condition; rows 1, 2 are `neg_style` (MusicCoCa slots = 6) and `neg_notes` (pitch slots = 6).
`cfg_scales` is `[1,3]` float (musiccoca, notes, drums); the graph bins them into the three CFG
tokens (`round((clamp(s, -1, ..) + 1) / step)`, step 0.2/0.2/1.0, offset 6) and appends them to every row.
Codes are "unique ids": `raw + 6 + 1024 * level`; SOS = 0, so an all-zero `prev_codes` is a fresh start.

State (zeros = fresh state, identical to the published `mrt2_small_state.safetensors`):
`self_k, self_v, cross_k, cross_v [12,B,8,41,128]` f32 (shifting windows of the last 41 frames) and `n [1]` f32
(valid history slots, saturates at 41). About 81 MB per B row in fp32.

- `temporal_step(cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, n)` returns `(context [B,1024], new state...)`.
- `depth_step(context, prev_code [1], level [1], depth_k, depth_v [2,B,6,12,128])` returns `(logits [B,1024], new caches)`.
  Caches are zeros at the start of every frame. `prev_code` is the unique id sampled at `level-1` (ignored at level 0).
  Logits are soft-capped (30 tanh(x/30)) window logits; id = `6 + 1024 * level + argmax index`.
- `frame_step(..., gumbel [12,1024], temperature [1], top_k [1] int32)` returns `(codes [1,12] int32, new state...)`.
  Host-side sampling uses `sample_level_ref` (NumPy) as the specification.

## Reference facts worth knowing

- mrt2_small is CFG-distilled. The JAX system (`jax/system.py:_build_conditioning`, constants carry only
  `temperature`/`top_k`) and the published MLX export (`signature_num_negative_inputs: 0` in
  the state metadata) run **B=1**: guidance comes from the three CFG scale *tokens*. The logit-space
  `[cond, neg_style, neg_notes]` batch only exists in `mlx/export.py --num-cfgs 2` and is optional.
- The "encoder" has no transformer: embeddings (MusicCoCa 12 levels summed, pitch/drum/CFG 132 channels
  averaged, both branches averaged) plus one LayerNorm. Cross-attention then attends over the last 41 encoded frames.
- Attention sink logits use the *unscaled* queries, real logits use per-dim-scaled queries
  (`sequence_layers/jax/attention/dot_product_self_attention.py:625`). The port folds the scale into `W_q`
  and divides it out of the sink key.
- Sampling happens once per CFG group; every batch row feeds back the same token.
