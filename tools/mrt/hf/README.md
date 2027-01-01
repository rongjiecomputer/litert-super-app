---
license: cc-by-4.0
base_model: google/magenta-realtime-2
base_model_relation: quantized
pipeline_tag: text-to-audio
tags:
  - litert
  - tflite
  - music
  - music-generation
  - magenta-realtime
  - webgpu
---

# Magenta RealTime 2 (small) for LiteRT

> **This is not an official Google release.** It is a community conversion of
> [`google/magenta-realtime-2`](https://huggingface.co/google/magenta-realtime-2)
> (Magenta RT 2, by Google DeepMind) to the
> [LiteRT](https://ai.google.dev/edge/litert) `CompiledModel` format. The model
> architecture, training and weights come from Google; all credit for the model
> belongs to the original authors. I only ported and converted it.

Real-time instrumental music generation (48 kHz stereo, 25 frames/s), steered by
text or audio prompts, running on-device with the LiteRT GPU (WebGPU) or CPU
accelerator. Used by the Jam/Collider-style music feature of
[litert-super-app](https://github.com/rongjiecomputer/litert-super-app/tree/music).

## Changes from the original

Derived from `mrt2_small` (230M parameters, checkpoint
`mrt2_small.safetensors`, revision `mrt2-2.1.0`):

- The Depthformer generator was re-implemented in PyTorch and loaded from the
  original safetensors checkpoint. Parity with the JAX reference was checked
  teacher-forced (<= 2e-6 relative for the fp32 graphs).
- The temporal step, the 12 RVQ depth levels and the sampling (top-k +
  Gumbel-max, with host-supplied noise) are **fused into a single graph per
  40 ms frame**. The attention state is exposed as inputs/outputs.
- The SpectroStream decoder was re-implemented as a streaming, single-frame
  step graph (fp32).
- The CFG scales are binned in-graph (the small model is CFG-distilled, so the
  batch size is 1).
- `*_dyn8` files use dynamic-range int8 weight quantization.

MusicCoCa (the text/audio prompt encoders) is **not** redistributed here: use
the unmodified `.tflite` files from the original repository's `musiccoca/`
folder.

## Files

| File | Size | Notes |
|---|---|---|
| `mrt2_small_fused_b1_dyn8.tflite` | ~236 MB | Generator, int8 weights. **Default**, runs in real time on a GTX 1050. |
| `mrt2_small_fused_b1.tflite` | ~930 MB | Generator, fp32 weights. For GPUs with more memory bandwidth and VRAM. |
| `spectrostream_decoder_step_v3.tflite` | ~159 MB | SpectroStream decoder, fp32 (int8 measured at 12 dB SNR, so not offered). |

Use either generator file with the same decoder. Both have the same I/O
contract; the app picks the file by precision.

### dyn8 vs fp32

- **dyn8**: about 4x smaller and faster (31.6 ms per 40 ms frame on a GTX 1050,
  1.24x real time). It diverges from fp32 after a few notes for the same
  noise, but the output is musically fine.
- **fp32**: reference quality, bit-comparable with the original for the same
  noise. TODO: measured ms/frame and VRAM on a newer GPU.

## Usage

The graphs are driven by the [litert-super-app](https://github.com/rongjiecomputer/litert-super-app/)
app, which downloads them into `~/.litert-lm/models/mrt2-small/`. To use them
yourself, see the I/O contract in `tools/mrt/README.md` and
`tools/mrt/SPECTROSTREAM.md` of that repo.

Frame contract summary: per frame the host feeds 141 conditioning ids (12
MusicCoCa tokens, 128 pitch states, 1 drum token), the three CFG scales,
the previous codes, the attention state, an attention mask and Gumbel noise;
the graph returns 12 RVQ codes and the new state, which the decoder turns into
1920 stereo samples.

## Terms of use

<!-- Paste the "Terms of Use" section of the original model card here verbatim,
     including the "Copyright 2026 Google LLC" line. -->

The model weights, and therefore these converted files, are licensed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode)
(CC-BY-4.0), as in the original release. Attribution: *Magenta RealTime 2,
Google DeepMind, https://huggingface.co/google/magenta-realtime-2. Converted to
LiteRT and quantized (int8 variant) with changes as listed above.* The Google
code the port is based on is Apache-2.0
([magenta/magenta-realtime](https://github.com/magenta/magenta-realtime)).

As in the original terms, you are responsible for the music you generate and
for not infringing others' rights with it.

## Citation

Please cite the original work:

```bibtex
@inproceedings{gdmlyria2025live,
  title     = {Live Music Models},
  booktitle = {NeurIPS Creative AI},
  year      = {2025}
}
```

(Copy the full author list from the original model card.) SpectroStream:
arXiv 2508.05207. Live Music Models: arXiv 2508.04651.
