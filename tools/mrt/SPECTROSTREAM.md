# SpectroStream decoder (PyTorch, LiteRT-exportable)

Files: `spectrostream.py` (model + loader), `codec_ref_jax.py` (JAX reference dump),
`spectrostream_parity.py` (parity + WAVs), `spectrostream_export.py` (tflite + checks).
All Python runs in WSL (`~/mrt-venv`); outputs go to `tools/mrt/.out/` (git-ignored).

```sh
W='MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc'
$W 'cd /mnt/c/Users/jie/Github/ai-litert && ~/mrt-venv/bin/python tools/mrt/codec_ref_jax.py'          # JAX process
$W 'cd /mnt/c/Users/jie/Github/ai-litert && ~/mrt-venv/bin/python tools/mrt/spectrostream_parity.py'   # torch process
$W 'cd /mnt/c/Users/jie/Github/ai-litert && ~/mrt-venv/bin/python tools/mrt/spectrostream_export.py [--chunk N]'
```

## Graph contract (`spectrostream_decoder_step.tflite`, fp32, 168 MB)

Inputs: `codes` int32 `[N,12]` (per-level index 0..1023, N=1 real-time; the unique-code
`% 1024` of the LM output is the host's job), `valid` f32 `[1]` (0 on the first call after
a reset, else 1), then the 18 state tensors below (zeros after reset).
Outputs: `audio` f32 `[2, N*1920]` (planar L/R, x0.5 gain and clip to [-1,1] already
applied, as `_float_samples_to_int16` in `magenta_rt/mlx/system.py:80`), then the 18 new
states in the same order.

The decoder ends in `Lookahead(4)` (`mlx/spectrostream/modeling.py:~930`), so the frame
decoded right after a reset is dropped: discard the first 1920 output samples after a
reset; audio for code frame k is returned by call k+1 (40 ms latency).

State (NCHW: batch, channels, time, freq; total 4.1 MB): unit_a/unit_b `[1,512,2,5]`,
decoder_0_up `[1,512,1,5]`, decoder_0_conv `[1,1024,2,5]`, decoder_{1..6}_up/conv
(batch 2 = L/R sharing weights) `[2,512,1,5] [2,256,2,10]`, `[2,256,2,10] [2,256,2,20]`,
`[2,256,2,20] [2,256,2,40]`, `[2,256,2,40] [2,128,2,120]`, `[2,128,2,120] [2,128,2,240]`,
`[2,128,2,240] [2,64,2,480]`, out_conv `[2,64,6,480]`, ola_tail `[2,480]`.
`SpectroStreamDecoder.state_spec()` is the authoritative ordered list.

## Notes

- iSTFT is a real `[960,960]` matmul (cos/sin * inverse window) plus slice/concat overlap-add.
- Transposed convs are sub-pixel convs + depth-to-space because litert-torch cannot
  legalize lhs-dilated `stablehlo.convolution`. Depth-to-space uses rank <= 4 reshape/
  transpose only: the WebGPU delegate falls back to CPU on rank-5 tensors
  (`tflite_ranks.py <file>` lists any). The reference `same` padding makes the frequency
  taps 3 wide for 2 phases (about 1.5x the minimum MACs on those layers); not trimmed.
- ELU lowers to EXP/SUB/GREATER_EQUAL/SELECT (all run on WebGPU); about 2 TRANSPOSE per conv.
- Windows bench (GTX 1050, `integration_test/music_graph_bench_test.dart`, fp32): 251/251
  ops on WebGPU, 12.6 ms/frame looping with device-resident state (29.9 ms single invoke,
  CPU XNNPACK 70 ms), GPU vs CPU 107.8 dB over a 60-step loop. `_v1.tflite` is the old
  rank-5 variant (54/252 ops on GPU, ~70 ms).

## Variants in `.out/` (I/O contract identical in all)
- `spectrostream_decoder_step.tflite`: v2, rank-4 depth-to-space, 2.31 GMAC, 251 ops.
- `spectrostream_decoder_step_v3.tflite`: recommended. Phase-aligned frequency taps
  (`CausalConvT.mode_b`) cut MACs to 1.94 G, 258 ops (extra SLICEs), 159 MB. Bench
  (GTX 1050, WebGPU fp32): 258/258 ops on GPU, 11.1 ms/frame with device-resident state
  (v2: 12.6), 19.6 ms with host state, CPU XNNPACK 51 ms (v2: 71). GPU-vs-CPU 108 dB.
  Re-export: `spectrostream_export.py --name spectrostream_decoder_step_v3`.
- `spectrostream_decoder_step_dyn8.tflite`: dynamic-range int8 via `lm_quant.py ... dyn8`
  (42 MB). Not usable: 12.3 dB SNR vs JAX over the 100-frame reference (convs-only
  `codec_quant.py`: 12.8 dB; weight-only int8: 17.5 dB). Per-layer fake-quant in torch shows
  every layer alone costs ~33-38 dB, so int8 is inherently too lossy for this decoder.
  On GPU it is also no faster (20.8 ms vs 20.0 ms single invoke, same probe).
  Listening pair: `codec_dyn8.wav` vs `codec_torch_stream.wav`.
- `spectrostream_tflite_eval.py model.tflite name` runs a step graph over the reference
  codes (CPU) and reports SNR vs JAX.
