---
license: apache-2.0
base_model:
  - Qwen/Qwen3-TTS-12Hz-0.6B-Base
  - Qwen/Qwen3-TTS-Tokenizer-12Hz
base_model_relation: adapter
pipeline_tag: text-to-speech
language:
  - en
  - zh
  - ja
  - ko
  - es
  - fr
  - de
  - it
  - pt
  - ru
tags:
  - litert
  - tflite
  - tts
  - voice-clone
  - speaker-encoder
  - audio-codec
  - qwen3-tts
---

# Qwen3-TTS voice-cloning encoders for LiteRT

> **This is not an official Qwen or Google release.** These are community
> conversions of two sub-networks of
> [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
> and [`Qwen/Qwen3-TTS-Tokenizer-12Hz`](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz)
> (Qwen Team, Alibaba) to the [LiteRT](https://ai.google.dev/edge/litert)
> format. The architecture, training and weights come from the Qwen team; all
> credit belongs to the original authors. I only ported and converted them.

[`litert-community/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/litert-community/Qwen3-TTS-12Hz-0.6B-Base)
packages the talker, MTP drafter and codec **decoder** for on-device synthesis
with a bundled `demo_speaker` voice, but it ships no way to compute a *new*
voice from a recording. This repo fills that gap with the two missing encoders,
so the **Base model's voice cloning runs fully on device**:

| File | Size | Replaces (upstream) | Enables |
|---|---|---|---|
| `speaker_encoder.tflite` | ~36 MB | `speaker_encoder.*` in the Base checkpoint (ECAPA-TDNN) | Clone from reference audio only (x-vector mode, `x_vector_only_mode=True`) |
| `codec_encoder.tflite` | ~220 MB | encoder half of `Qwen3-TTS-Tokenizer-12Hz` | Clone from reference audio **plus its transcript** (in-context mode, `x_vector_only_mode=False`) |

Use them next to the litert-community talker/MTP/codec graphs. Used by the
on-device TTS feature of
[litert-super-app](https://github.com/rongjiecomputer/litert-super-app/).

## Changes from the original

- Both networks were re-implemented in PyTorch (modules follow
  `qwen_tts/core/models/modeling_qwen3_tts.py` and transformers' Mimi, without
  the `transformers` dependency), loaded from the original safetensors and
  exported with `litert-torch`. Only the encoder tensors were used.
- All weights are **fp32** (no quantization).
- `litert-torch` cannot keep the time axis dynamic, so each file has **one
  signature per fixed input length** (table below). The host picks the bucket.
- `codec_encoder.tflite` keeps the **first 16 codebooks** of the tokenizer's
  quantizer (1 semantic + 15 acoustic), which is all the 12 Hz talker consumes.
- The log-mel front end of the speaker encoder is **not** in the graph: compute
  it on the host (see below).

The export scripts are in the app repo: `tools/tts/export_qwen3_speaker_encoder.py`
and `tools/tts/export_qwen3_codec_encoder.py`.

## I/O contract

### `speaker_encoder.tflite`

| Signature | Input | Output |
|---|---|---|
| `frames_281` (3 s) | `args_0` float32 `[1, 281, 128]` log-mel | `output_0` float32 `[1, 1024]` x-vector |
| `frames_562` (6 s) | `[1, 562, 128]` | `[1, 1024]` |
| `frames_937` (10 s) | `[1, 937, 128]` | `[1, 1024]` |

Host front end (matches upstream `mel_spectrogram`): 24 kHz mono, `n_fft` 1024,
periodic Hann window 1024, hop 256, reflect-pad `(n_fft - hop) / 2` on both
sides, `center=False`, magnitude `sqrt(re² + im² + 1e-9)`, 128 Slaney mel bins
over 0-12 kHz, `log(max(x, 1e-5))`, laid out time-major `[frames, 128]`. Crop
or tile the reference to a bucket length; the app averages up to 4 windows of
long references. The x-vector goes to the talker exactly like the
`voices/demo_speaker.npy` embedding of the litert-community repo.

### `codec_encoder.tflite`

| Signature | Input | Output |
|---|---|---|
| `samples_96000` (4 s) | `args_0` float32 `[1, 1, 96000]` waveform, 24 kHz, [-1, 1] | `output_0` int32 `[1, 16, 50]` codes |
| `samples_192000` (8 s) | `[1, 1, 192000]` | `[1, 16, 100]` |

One frame is 1920 samples (12.5 Hz). The encoder is causal, so zero-pad the
clip on the right to the smallest bucket that fits and keep the first
`ceil(n / 1920)` frames. Never crop or tile: the codes must stay aligned with
the reference transcript.

## Usage

The graphs are driven by [litert-super-app](https://github.com/rongjiecomputer/litert-super-app/),
which looks for them in `~/.litert-lm/models/qwen3-tts-0.6b/` (or import them
from its "Clone a voice" card). The Dart host code is a reference for how the
embeddings are consumed: `lib/features/tts/engines/speaker_encoder.dart`,
`codec_encoder.dart` and `qwen3_icl.dart`; `docs/tts.md` describes the
in-context prompt construction.

Quick sanity check with the Python runtime:

```python
import numpy as np
from ai_edge_litert.interpreter import Interpreter

interp = Interpreter(model_path="codec_encoder.tflite")
run = interp.get_signature_runner("samples_96000")
codes = run(args_0=np.zeros((1, 1, 96000), np.float32))["output_0"]  # [1, 16, 50]
```

## Verification

<!-- TODO before upload: re-run the export scripts and paste the printed numbers. -->

- `speaker_encoder.tflite`: cosine(PyTorch re-implementation, LiteRT) per
  bucket = TODO (printed by the export script).
- `codec_encoder.tflite`: code agreement with the official
  `Qwen3TTSTokenizer` = TODO (`--verify-with-qwen-tts`; the script aborts below
  0.98), and LiteRT vs PyTorch agreement = TODO.
- End to end: cloned voices were listened to and transcribed back with ASR in
  the app. TODO: WER/speaker-similarity numbers if measured.

## Terms of use

Both upstream models are licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), and so are
these converted files (see `LICENSE`). Modifications are listed under "Changes
from the original". This repo's conversion code follows Apache-2.0 code from
[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) and
[huggingface/transformers](https://github.com/huggingface/transformers).

Voice cloning can be misused. Clone only voices you have the right to use, and
do not use cloned voices to impersonate or deceive people.

## Citation

Please cite the original work:

```bibtex
@article{Qwen3-TTS,
  title={Qwen3-TTS Technical Report},
  author={Hangrui Hu and Xinfa Zhu and Ting He and Dake Guo and Bin Zhang and Xiong Wang and Zhifang Guo and Ziyue Jiang and Hongkun Hao and Zishan Guo and Xinyu Zhang and Pei Zhang and Baosong Yang and Jin Xu and Jingren Zhou and Junyang Lin},
  journal={arXiv preprint arXiv:2601.15621},
  year={2026}
}
```
