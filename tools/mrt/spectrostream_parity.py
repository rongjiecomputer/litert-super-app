"""Parity of the PyTorch SpectroStream decoder against the JAX reference dump.

First run `py tools/mrt/codec_ref_jax.py` (JAX process) to create .out/ref_jax.npz.
"""
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(__file__))
import spectrostream as ss  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '.out')


def snr_db(ref, test):
  err = np.sum((ref - test) ** 2)
  return 10 * np.log10(np.sum(ref ** 2) / max(err, 1e-30))


def main():
  ref = np.load(os.path.join(OUT, 'ref_jax.npz'))
  codes = torch.from_numpy(ref['codes'][0].astype(np.int32))  # [T, 12]
  jax_wav = ref['wav'][0].T  # [2, N]
  model = ss.load_decoder()

  t0 = time.time()
  whole = model.decode_sequence(codes).numpy()
  stream = model.decode_streaming(codes).numpy()
  print(f'decode time {time.time() - t0:.1f}s; shapes jax {jax_wav.shape} '
        f'whole {whole.shape} stream {stream.shape}')

  emb = model.dequantize(codes).detach().numpy()
  print('dequantizer max abs err vs jax: %.3e' % np.abs(emb - ref['emb'][0]).max())

  for name, a in (('whole-sequence', whole), ('streaming', stream)):
    err = np.abs(a - jax_wav)
    print(f'{name} vs JAX: max abs err {err.max():.3e}, '
          f'SNR {snr_db(jax_wav, a):.1f} dB (ref peak {np.abs(jax_wav).max():.3f})')
  chunk = model.decode_streaming(codes[:96], chunk=8).numpy()
  n = chunk.shape[1]
  print(f'8-frame chunks vs whole-sequence: max abs err {np.abs(chunk - whole[:, :n]).max():.3e}')
  err = np.abs(stream - whole)
  print(f'streaming vs whole-sequence: max abs err {err.max():.3e}, '
        f'SNR {snr_db(whole, stream):.1f} dB')
  fb = np.arange(ss.FRAME, whole.shape[1], ss.FRAME)
  seam = max(np.abs(stream[:, f - 2:f + 2] - whole[:, f - 2:f + 2]).max() for f in fb)
  print(f'max abs diff at frame boundaries (+-2 samples): {seam:.3e}')

  sil = torch.from_numpy(ref['silent_codes'].astype(np.int32))[None].repeat(50, 1)
  sil_jax = ref['silent_wav'][0].T
  sil_pt = model.decode_streaming(sil).numpy()
  print(f'silent tokens: jax peak {np.abs(sil_jax).max():.2e} rms {np.sqrt((sil_jax**2).mean()):.2e}; '
        f'torch stream peak {np.abs(sil_pt).max():.2e} rms {np.sqrt((sil_pt**2).mean()):.2e}; '
        f'max |torch-jax| {np.abs(sil_pt - sil_jax).max():.2e}')

  for n, a in (('ref_jax', jax_wav), ('torch_stream', stream), ('torch_whole', whole),
               ('silent_torch', sil_pt)):
    sf.write(os.path.join(OUT, f'codec_{n}.wav'), a.T, ss.SAMPLE_RATE)
  sf.write(os.path.join(OUT, 'codec_input.wav'), ref['audio'][0], ss.SAMPLE_RATE)
  print('wavs written to', OUT)


if __name__ == '__main__':
  main()
