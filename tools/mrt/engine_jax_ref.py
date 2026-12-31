"""Cold-start ground truth from Google's JAX MagentaRTSystem (mrt2_small, fp32, CPU).

  MAGENTA_HOME=~/magenta python tools/mrt/engine_jax_ref.py 1 2 3 [--frames 101] [--silence 0]

Uses the same 12 MusicCoCa tokens as the Dart dump (style tokens read from
.out/engine_dump_dartcpu_seed1.json), levels 6..11 masked, temperature 1.0, top-k 100,
CFG style 1.6 / notes 2.4 / drums 4.0. The system's sampling RNG is baked into its jitted
step, so each seed rebuilds that step with its own `random` key.
Writes .out/blip_jax_seed<N>.wav (first decoded frame dropped, 1920-sample fade-in).
Run it alone: JAX + torch together exceed the WSL memory cap.
"""
import argparse
import functools
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl
import soundfile as sf

from magenta_rt import paths

paths.set_magenta_home(os.path.expanduser('~/magenta/magenta-rt-v3'))
from magenta_rt.jax import model as model_cfg
from magenta_rt.jax import system as sysm
from magenta_rt.config import MUSICCOCA

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out')


class _NoStyle:  # the style model is never used with explicit tokens
  pass


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('seeds', nargs='+', type=int)
  ap.add_argument('--frames', type=int, default=101)
  a = ap.parse_args()

  model_cfg.MagentaRTMIDISmall.compute_dtype = jnp.float32
  dump = json.load(open(os.path.join(OUT, 'engine_dump_dartcpu_seed1.json')))
  style = list(dump['style'][:6]) + [-1] * 6
  mrt = sysm.MagentaRTSystem(size='mrt2_small', style_model=_NoStyle(),
                             temperature=1.0, top_k=100,
                             cfg_scales={'musiccoca': 1.6, 'notes': 2.4, 'drums': 4.0})
  block, constants = mrt._build_conditioning({MUSICCOCA.key: style})
  print('cond', np.asarray(block.values).reshape(-1)[:20], '...')

  for seed in a.seeds:
    rngs = {'params': jax.random.PRNGKey(42), 'random': jax.random.PRNGKey(seed)}

    @functools.partial(jax.jit, donate_argnums=(3,))
    def step(params, x, consts, state):
      return mrt._sampler.apply(params, x=x, state=state, constants=consts,
                                training=False, rngs=rngs,
                                method=mrt._sampler.step_with_emits)

    state = mrt._jit_init_state(mrt._params, {})
    outs = []
    for _ in range(a.frames):
      o, state, _ = step(mrt._params, block, constants, state)
      outs.append(o)
    pcm = np.asarray(jax.device_get(
        sl.Sequence.concatenate_sequences(outs).values[0])).astype(np.float32) / 32768.0
    # [T*1920, 2]; drop the decoder's latency frame like the engine does.
    pcm = pcm[1920:].T.copy()
    pcm[:, :1920] *= (np.arange(1920) / 1920).astype(np.float32)
    path = os.path.join(OUT, f'blip_jax_seed{seed}.wav')
    sf.write(path, pcm.T, 48000, subtype='PCM_16')
    print('wrote', path, pcm.shape)


if __name__ == '__main__':
  main()
