"""Dump teacher-forced JAX Depthformer reference tensors for mrt2_small to .npz.

Runs the JAX training-style `layer` path (whole sequence at once, fp32) so the
sliding window / attention sink masks are the reference ones. Lives in its own
process because JAX and torch together exceed the 4 GB WSL cap.

  MAGENTA_HOME=~/magenta python tools/mrt/depthformer_ref_jax.py [frames]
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
from magenta_rt.jax import model as model_cfg
from magenta_rt.jax.system import discretize_cfg
from magenta_rt import config as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out')
RESERVED = 7  # six reserved ids + the mask/dropout id (6) for non-CFG inputs
CFG_RESERVED = 6  # CFG scale tokens have no dropout row
MASK = 6


def make_inputs(frames: int, seed: int = 0):
  rng = np.random.default_rng(seed)
  cond = np.zeros((frames, 141), np.int32)
  prompts = [rng.integers(0, 1024, 6) for _ in range(3)]
  # Prompt changes mid-sequence so the cross-attention window sees two sources.
  mc_idx = np.where(np.arange(frames) < 25, 0, np.where(np.arange(frames) < 50, 1, 2))
  for t in range(frames):
    cond[t, :6] = prompts[mc_idx[t]] + RESERVED
    cond[t, 6:12] = MASK
  notes = np.full((frames, 128), RESERVED, np.int32)  # all pitches "off"
  for t in range(frames):
    for p in (48 + (t // 8) % 12, 60 + (t // 5) % 12, 72):
      notes[t, p] = RESERVED + 1 + (t + p) % 3
  notes[10:20, 0:30] = MASK  # masked region, as in the engine's unmask-width path
  cond[:, 12:140] = notes
  cond[:, 140] = np.where(np.arange(frames) < 30, RESERVED + 1, MASK)
  # Unique-code ids as stored in the sampler state: raw + 6 + 1024 * level.
  raw = rng.integers(0, 1024, (frames, 12))
  codes = (raw + (RESERVED - 1) + 1024 * np.arange(12)).astype(np.int32)
  return cond, codes


def cfg_tokens(scales):
  mus, notes, drums = scales
  t = [discretize_cfg(mus, 0.2, 40, -1.0), discretize_cfg(notes, 0.2, 40, -1.0),
       discretize_cfg(drums, 1.0, 8, -1.0)]
  return np.array(t, np.int32) + CFG_RESERVED


def main(frames=64):
  class Small32(model_cfg.MagentaRTMIDISmall):
    compute_dtype = jnp.float32

  m = Small32()
  df = m.depthformer_config().make()
  flat = stf.load_file(os.path.expanduser(
      '~/magenta/magenta-rt-v3/checkpoints/mrt2_small.safetensors'))
  flat = {k: v for k, v in flat.items() if k.startswith('params/depthformer/')}
  nested = flaxtu.unflatten_dict({tuple(k.split('/')[2:]): v for k, v in flat.items()})
  params = {'params': nested}

  cond, codes = make_inputs(frames)
  scales = (3.0, 1.0, 1.0)
  ct = cfg_tokens(scales)

  neg_style = cond.copy(); neg_style[:, :12] = MASK
  neg_notes = cond.copy(); neg_notes[:, 12:140] = MASK
  variants = [cond, neg_style, neg_notes]
  src = np.stack([np.concatenate([v, np.broadcast_to(ct, (frames, 3))], -1) for v in variants])
  tgt = np.broadcast_to(codes, (3, frames, 12)).astype(np.int32)

  def fn(mod, s, t):
    ss = sl.Sequence.from_values(s)
    enc = mod.encoder.body.layer(ss, training=False)
    out, _ = mod.decoder.layer_with_emits(
        sl.Sequence.from_values(t), training=False, constants={'source': enc})
    return enc.values, out.values

  rngs = {'params': jax.random.PRNGKey(0), 'random': jax.random.PRNGKey(0)}
  enc, logits = jax.jit(lambda p, s, t: df.apply(p, s, t, method=fn, rngs=rngs))(
      params, jnp.asarray(src), jnp.asarray(tgt))
  logits = np.asarray(logits)  # [3, T, 12, 12294]
  win = np.stack([logits[:, :, k, 6 + 1024 * k: 6 + 1024 * (k + 1)] for k in range(12)], axis=2)
  os.makedirs(OUT, exist_ok=True)
  np.savez(os.path.join(OUT, 'depthformer_ref.npz'),
           cond=np.stack(variants), cfg_scales=np.array(scales, np.float32),
           cfg_tokens=ct, codes=codes, enc=np.asarray(enc), logits_win=win.astype(np.float32),
           full_logits_t0=logits[:, 0].astype(np.float32))
  print('saved', win.shape, 'enc', np.asarray(enc).shape,
        'logit abs max', float(np.abs(win).max()))


if __name__ == '__main__':
  main(int(sys.argv[1]) if len(sys.argv) > 1 else 64)
