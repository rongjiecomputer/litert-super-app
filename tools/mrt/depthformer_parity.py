"""Teacher-forced parity of the PyTorch Depthformer against the JAX reference dump.

  python tools/mrt/depthformer_ref_jax.py 64      # writes tools/mrt/.out/depthformer_ref.npz
  python tools/mrt/depthformer_parity.py          # this script (torch only)
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depthformer as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out')


def stream(m, cond, scales, codes, B_variants):
  """Runs the split graphs frame by frame; returns window logits [B,T,12,1024]."""
  s = m.spec
  B, T = cond.shape[0], cond.shape[1]
  assert B == B_variants
  state = m.empty_state(B)
  prev = torch.zeros(1, s.levels, dtype=torch.int32)  # SOS
  out = np.zeros((B, T, s.levels, s.codebook), np.float32)
  cs = torch.tensor(scales, dtype=torch.float32).reshape(1, 3)
  with torch.no_grad():
    for t in range(T):
      ctx, *new = m.temporal_step(cond[:, t:t + 1], cs, prev, *state, D.Depthformer.window_mask(t))
      state = tuple(new)
      dk, dv = m.empty_depth_cache(B)
      for lvl in range(s.levels):
        pc = torch.tensor([0 if lvl == 0 else int(codes[t, lvl - 1])], dtype=torch.int32)
        logits, dk, dv = m.depth_step(ctx, pc, *D.Depthformer.level_inputs(lvl), dk, dv)
        out[:, t, lvl] = logits.numpy()
      prev = torch.tensor(codes[t:t + 1], dtype=torch.int32)
  return out


def err(a, b):
  d = np.abs(a - b)
  return float(d.max()), float(d.max() / (np.abs(b).max() + 1e-12)), float(np.sqrt((d ** 2).mean() / (b ** 2).mean()))


def check_initial_state():
  from safetensors import safe_open
  path = os.path.join(os.path.expanduser('~/magenta/magenta-rt-v3/models/mrt2_small/mrt2_small_state.safetensors'))
  with safe_open(path, 'pt') as f:
    nz = []
    for i in range(0, 103):  # 0..102 = sampler/decoder/temporal state; 103+ is the codec
      a = f.get_tensor(f'state_{i}')
      if (a != 0).any():
        nz.append((i, tuple(a.shape), str(a.dtype), a.flatten()[:4].tolist()))
  print('published initial state, non-zero arrays among state_0..state_102:', nz)
  print('  (state_1/state_4 are mask=True for the SOS frame; state_2 is the PRNG key; everything else, incl. every KV buffer, mask and step counter, is zero)')


def check_fused(m, ref, frames=4, warm=45):
  """frame_step (fused graph) must equal temporal_step + depth_step + NumPy sampler."""
  s = m.spec
  scales = ref['cfg_scales']
  cs = torch.tensor(scales).reshape(1, 3)
  rng = np.random.default_rng(3)
  for B in (1, 3):
    cond = torch.tensor(ref['cond'][:B], dtype=torch.int32)
    st_a = st_b = m.empty_state(B)
    prev_a = prev_b = torch.zeros(1, s.levels, dtype=torch.int32)
    codes_eq = True
    with torch.no_grad():
      for t in range(warm + frames):
        g = -np.log(-np.log(rng.uniform(1e-9, 1, (12, 1024)))).astype(np.float32)
        wm = D.Depthformer.window_mask(t)
        out = m.frame_step(cond[:, t:t + 1], cs, prev_a, *st_a, wm, torch.tensor(g), torch.tensor([1.3]),
                           torch.tensor([40.0]))
        prev_a, st_a = out[0], tuple(out[1:])
        ctx, *new = m.temporal_step(cond[:, t:t + 1], cs, prev_b, *st_b, wm)
        st_b = tuple(new)
        dk, dv = m.empty_depth_cache(B)
        codes, pc = [], 0
        for lvl in range(s.levels):
          lg, dk, dv = m.depth_step(ctx, torch.tensor([pc], dtype=torch.int32), *D.Depthformer.level_inputs(lvl), dk, dv)
          tok = D.sample_level_ref(lg.numpy(), scales[:B - 1], g[lvl], 1.3, 40)
          pc = tok + s.reserved + lvl * s.codebook
          codes.append(pc)
        prev_b = torch.tensor([codes], dtype=torch.int32)
        if t >= warm:
          codes_eq &= bool((prev_a == prev_b).all())
    print('fused vs split+numpy sampler, B=%d, frames %d..%d: tokens identical = %s' % (B, warm, warm + frames - 1, codes_eq))


def main():
  ref = np.load(os.path.join(OUT, 'depthformer_ref.npz'))
  cond_all = ref['cond']  # [3,T,141]: pos, neg_style, neg_notes
  scales = ref['cfg_scales']
  codes = ref['codes']
  jl = ref['logits_win']  # [3,T,12,1024]
  m = D.load_model()
  T = cond_all.shape[1]
  print('frames', T, 'cfg scales', scales, 'ref cfg tokens', ref['cfg_tokens'].tolist(),
        'torch cfg tokens', D.Depthformer.cfg_tokens(torch.tensor(scales).reshape(1, 3)).tolist())

  # Encoder check (JAX returns the layer-normed source).
  with torch.no_grad():
    enc = torch.cat([m.encode(torch.tensor(cond_all[v, t:t + 1]).reshape(1, 1, 141), torch.tensor(scales).reshape(1, 3))
                     for v in range(1) for t in range(T)], dim=0)[:, 0].numpy()
  print('encoder  max abs %.3e  rel %.3e  rms-rel %.3e' % err(enc, ref['enc'][0]))

  cond_t = torch.tensor(cond_all, dtype=torch.int32)
  t0 = time.time()
  lg1 = stream(m, cond_t[:1], scales, codes, 1)
  print('B=1  (%.0fs)' % (time.time() - t0))
  per_frame = [err(lg1[0, t], jl[0, t])[1] for t in range(T)]
  print('  all frames  max abs %.3e  rel(max/ref-absmax) %.3e  rms-rel %.3e' % err(lg1[0], jl[0]))
  print('  worst frame rel %.3e at t=%d; frame 0 rel %.3e; frame 41 rel %.3e; last rel %.3e' % (
      max(per_frame), int(np.argmax(per_frame)), per_frame[0], per_frame[41], per_frame[-1]))
  per_level = [err(lg1[0, :, k], jl[0, :, k])[1] for k in range(12)]
  print('  per-level rel:', ' '.join('%.1e' % e for e in per_level))
  print('  argmax agreement: %.4f' % (lg1[0].argmax(-1) == jl[0].argmax(-1)).mean())

  t0 = time.time()
  lg3 = stream(m, cond_t, scales, codes, 3)
  print('B=3  (%.0fs)' % (time.time() - t0))
  for v, name in enumerate(['cond', 'neg_style', 'neg_notes']):
    print('  %-9s max abs %.3e  rel %.3e  rms-rel %.3e' % ((name,) + err(lg3[v], jl[v])))
  # Logit CFG combination, exercised on the JAX logits so only the combine is under test.
  s = np.array([scales[0], scales[1]], np.float32)
  comb_ref = jl[0] + s[0] * (jl[0] - jl[1]) + s[1] * (jl[0] - jl[2])
  comb = lg3[0] + s[0] * (lg3[0] - lg3[1]) + s[1] * (lg3[0] - lg3[2])
  print('  combined CFG logits  max abs %.3e  rel %.3e  rms-rel %.3e' % err(comb, comb_ref))

  # Torch sampler vs NumPy reference, and fused-graph consistency with split graphs.
  rng = np.random.default_rng(1)
  g = -np.log(-np.log(rng.uniform(1e-9, 1, (12, 1024)))).astype(np.float32)
  bad = 0
  for t in range(0, T, 7):
    for k in range(12):
      for topk, temp in ((40, 1.3), (1, 1.0), (1024, 0.5), (10, 2.0)):
        a = D.sample_level(torch.tensor(lg3[:, t, k]), torch.tensor(s), torch.tensor(g[k:k + 1]),
                           torch.tensor([temp]), torch.tensor([float(topk)])).item()
        b = D.sample_level_ref(lg3[:, t, k], s, g[k], temp, topk)
        bad += a != b
  print('sampler torch vs numpy mismatches:', bad)
  check_fused(m, ref)
  check_initial_state()


if __name__ == '__main__':
  main()
