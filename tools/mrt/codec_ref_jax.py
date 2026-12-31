"""Dump JAX SpectroStream reference tensors (codes, waveforms, intermediates) to .npz.

Runs in its own process because JAX + torch together exceed the 4 GB WSL cap.
"""
import os
import sys

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import safetensors.flax as stf
import sequence_layers.jax as sl

from magenta_rt import paths

paths.set_magenta_home(os.path.expanduser('~/magenta/magenta-rt-v3'))
from magenta_rt.jax import spectrostream as ss

OUT = os.path.join(os.path.dirname(__file__), '.out')
SR = 48000
FRAME = 1920


def synth(seconds: float) -> np.ndarray:
  rng = np.random.default_rng(0)
  n = int(seconds * SR)
  t = np.arange(n) / SR
  left = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 1760 * t)
  chirp = 0.25 * np.sin(2 * np.pi * (50 + 3000 * t / t[-1]) * t)
  burst = rng.normal(0, 0.1, n) * (np.sin(2 * np.pi * 1.0 * t) > 0.3)
  audio = np.stack([left + burst, chirp + 0.5 * burst], axis=-1)
  # 0.5 s of exact silence to exercise the silent-token path.
  audio[n // 2: n // 2 + SR // 2] = 0
  return audio.astype(np.float32)[None]


def load(path):
  flat = stf.load_file(str(path))
  return flaxtu.unflatten_dict({tuple(k.split('/')): v for k, v in flat.items()})


def main(seconds=4.0):
  cfg = ss.stft_spectrostream_40ms_generic_48khz_stereo_config(
      rvq_truncation_level=12, encoded_truncation_level=12)
  model = cfg.make()
  d = paths.spectrostream_dir()
  dec = load(d / 'decoder.safetensors')['params']
  enc = load(d / 'encoder.safetensors')['params']
  params = {'params': {'decoder': dec['decoder'], 'encoder': enc['encoder'],
                       'quantizer': dec['quantizer']}}
  audio = synth(seconds)
  def enc_fn(m, a, training):
    # The reference STFT Lambda only accepts mono and tiles it to both audio
    # channels; run it once per channel and keep the first (re, im) pair of each.
    specs = []
    for ch in range(2):
      mono = sl.Sequence(a[..., ch], jnp.ones(a.shape[:2], bool))
      specs.append(m.stft.layer(mono, training=training).values[..., :2])
    spec = sl.Sequence(jnp.concatenate(specs, -1), jnp.ones((1, specs[0].shape[1]), bool))
    emb = m.encoder.layer(spec, training=training)
    return m.quantizer.embeddings_to_codes(emb)
  codes = model.apply(params, jnp.asarray(audio), training=False, method=enc_fn)
  codes_np = np.asarray(codes.values)
  print('codes', codes_np.shape, codes_np.min(), codes_np.max())

  def dec_fn(m, c, training):
    return m.codes_to_waveform(c, training)
  codes_in = sl.Sequence(jnp.asarray(codes_np, jnp.int32), codes.mask)
  out = model.apply(params, codes_in, training=False, method=dec_fn)
  wav_out = np.asarray(out.values)
  print('decoded', wav_out.shape)

  def emb_fn(m, c, training):
    return m.codes_to_features(c, training)
  feat = model.apply(params, codes_in, training=False, method=emb_fn)
  feat_np = np.asarray(feat.values)
  print('decoder features (pre-iSTFT)', feat_np.shape)

  def q_fn(m, c, training):
    return m.quantizer.codes_to_embeddings(c, use_gather=False)
  emb = np.asarray(model.apply(params, codes_in, training=False, method=q_fn).values)

  silent = np.array([681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6], np.int32)
  sc = np.tile(silent, (1, 50, 1))
  s_in = sl.Sequence(jnp.asarray(sc), jnp.ones(sc.shape[:2], bool))
  s_out = np.asarray(model.apply(params, s_in, training=False, method=dec_fn).values)

  np.savez(os.path.join(OUT, 'ref_jax.npz'), audio=audio, codes=codes_np,
           wav=wav_out, feat=feat_np, emb=emb, silent_wav=s_out,
           silent_codes=silent)
  print('saved')


if __name__ == '__main__':
  main()
