"""Run a decoder-step .tflite over the whole JAX reference sequence; report SNR, write WAV.

  python spectrostream_tflite_eval.py model.tflite out_name   (-> .out/codec_<out_name>.wav)
Compares with the JAX decode (gain 0.5 applied) and the torch streaming WAV.
"""
import os
import sys

import numpy as np
import soundfile as sf
from ai_edge_litert.interpreter import Interpreter

OUT = os.path.join(os.path.dirname(__file__), '.out')
FRAME = 1920


def snr(ref, x):
  return 10 * np.log10(np.sum(ref ** 2) / max(np.sum((x - ref) ** 2), 1e-30))


path, name = sys.argv[1:3]
ref = np.load(os.path.join(OUT, 'ref_jax.npz'))
codes = ref['codes'][0].astype(np.int32)
it = Interpreter(model_path=path, num_threads=4)
it.allocate_tensors()
ins, outs = it.get_input_details(), it.get_output_details()
states = [np.zeros(d['shape'], np.float32) for d in ins[2:]]
audio = []
for k in range(len(codes)):
  feed = [codes[k:k + 1], np.array([0.0 if k == 0 else 1.0], np.float32)] + states
  for d, v in zip(ins, feed):
    it.set_tensor(d['index'], v)
  it.invoke()
  res = [it.get_tensor(d['index']).copy() for d in outs]
  audio.append(res[0])
  states = res[1:]
got = np.concatenate(audio, axis=1)[:, FRAME:]
want = ref['wav'][0].T[:, :got.shape[1]] * 0.5
torch_wav, _ = sf.read(os.path.join(OUT, 'codec_torch_stream.wav'))
torch_wav = torch_wav.T[:, :got.shape[1]] * 0.5
print(f'{name}: vs JAX: SNR {snr(want, got):.1f} dB, max abs {np.abs(got - want).max():.2e}; '
      f'vs torch fp32 stream: SNR {snr(torch_wav, got):.1f} dB; peak {np.abs(want).max():.3f}')
sf.write(os.path.join(OUT, f'codec_{name}.wav'), got.T, 48000, subtype='FLOAT')
