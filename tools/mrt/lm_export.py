"""Smoke-export the mrt2_small Depthformer graphs with litert-torch and check them on CPU.

  python tools/mrt/lm_export.py [temporal|depth|fused|all] [--batch 1 3]

Writes tools/mrt/.out/mrt2_small_{temporal,depth,fused}_b{B}.tflite, runs each through
ai_edge_litert (XNNPACK CPU) against the torch module, and prints builtin op histograms.
"""
import argparse
import collections
import gc
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depthformer as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out')


class Temporal(nn.Module):
  def __init__(self, m):
    super().__init__()
    self.m = m

  def forward(self, cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask):
    return self.m.temporal_step(cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask)


class Depth(nn.Module):
  def __init__(self, m):
    super().__init__()
    self.m = m

  def forward(self, context, prev_code, level_onehot, level_mask, depth_k, depth_v):
    return self.m.depth_step(context, prev_code, level_onehot, level_mask, depth_k, depth_v)


class DepthFrame(nn.Module):
  def __init__(self, m):
    super().__init__()
    self.m = m

  def forward(self, context, cfg_scales, gumbel, temperature, top_k):
    return self.m.depth_frame(context, cfg_scales, gumbel, temperature, top_k)


class Fused(nn.Module):
  def __init__(self, m):
    super().__init__()
    self.m = m

  def forward(self, cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask, gumbel, temperature, top_k):
    return self.m.frame_step(cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask,
                             gumbel, temperature, top_k)


def sample_inputs(m, B, kind, warm=45):
  """Mid-stream inputs (state warmed with `warm` real frames) so every window slot is live."""
  s = m.spec
  ref = np.load(os.path.join(OUT, 'depthformer_ref.npz'))
  cond = torch.tensor(ref['cond'][:1], dtype=torch.int32)
  codes = ref['codes']
  cs = torch.tensor(ref['cfg_scales']).reshape(1, 3)
  st = m.empty_state(1)
  prev = torch.zeros(1, 12, dtype=torch.int32)
  with torch.no_grad():
    for t in range(warm):
      _, *new = m.temporal_step(cond[:, t:t + 1], cs, prev, *st, D.Depthformer.window_mask(t))
      st = tuple(new)
      prev = torch.tensor(codes[t:t + 1], dtype=torch.int32)
  st = tuple(x.repeat(1, B, 1, 1) for x in st)
  wmask = D.Depthformer.window_mask(warm)
  cond_b = torch.tensor(np.concatenate([ref['cond'][v:v + 1, warm:warm + 1] for v in range(B)], 0), dtype=torch.int32)
  if kind == 'temporal':
    return (cond_b, cs, prev, *st, wmask)
  if kind == 'depth':
    ctx = torch.randn(B, s.t_dim)
    dk, dv = m.empty_depth_cache(B)
    dk, dv = torch.randn_like(dk), torch.randn_like(dv)
    return (ctx, torch.tensor([int(codes[warm, 4])], dtype=torch.int32), *D.Depthformer.level_inputs(5), dk, dv)
  if kind == 'depth_frame':
    g = torch.tensor(-np.log(-np.log(np.random.default_rng(0).uniform(1e-9, 1, (12, 1024)))), dtype=torch.float32)
    return (torch.randn(B, s.t_dim), cs, g, torch.tensor([1.3]), torch.tensor([40.0]))
  g = torch.tensor(-np.log(-np.log(np.random.default_rng(0).uniform(1e-9, 1, (12, 1024)))), dtype=torch.float32)
  return (cond_b, cs, prev, *st, wmask, g, torch.tensor([1.3]), torch.tensor([40.0]))


def ops_of(path):
  from ai_edge_litert.interpreter import Interpreter
  it = Interpreter(model_path=path)
  names = collections.Counter(d['op_name'] for d in it._get_ops_details())
  return names


def run_tflite(path, args, repeats=5, threads=4):
  from ai_edge_litert.interpreter import Interpreter
  it = Interpreter(model_path=path, num_threads=threads)
  runner = it.get_signature_runner()
  inputs = runner.get_input_details()
  names = sorted(inputs, key=lambda k: int(k.split('_')[-1]) if k.split('_')[-1].isdigit() else 0)
  feed = {n: a.numpy() for n, a in zip(names, args)}
  out = runner(**feed)
  t0 = time.time()
  for _ in range(repeats):
    out = runner(**feed)
  ms = (time.time() - t0) / repeats * 1000
  return out, ms, names


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('which', nargs='?', default='all')
  ap.add_argument('--suffix', default='')
  ap.add_argument('--batch', type=int, nargs='+', default=[1, 3])
  a = ap.parse_args()
  import litert_torch
  m = D.load_model()
  os.makedirs(OUT, exist_ok=True)
  kinds = ['temporal', 'depth', 'depth_frame', 'fused'] if a.which == 'all' else [a.which]
  for kind in kinds:
    for B in a.batch:
      if kind == 'fused' and B != 1:
        continue
      if kind != 'fused' and kind != 'depth_frame' and False:
        continue
      wrap = {'temporal': Temporal, 'depth': Depth, 'depth_frame': DepthFrame, 'fused': Fused}[kind](m).eval()
      args = sample_inputs(m, B, kind)
      path = os.path.join(OUT, f'mrt2_small_{kind}_b{B}{a.suffix}.tflite')
      print(f'=== {kind} B={B}', flush=True)
      with torch.no_grad():
        ref = wrap(*args)
      t0 = time.time()
      try:
        edge = litert_torch.convert(wrap, args)
        edge.export(path)
      except Exception as e:  # keep going: a failed fused export is a finding, not an abort
        print('  EXPORT FAILED:', type(e).__name__, str(e)[:600])
        gc.collect()
        continue
      print('  convert %.0fs, size %.1f MB' % (time.time() - t0, os.path.getsize(path) / 1e6))
      ops = ops_of(path)
      print('  ops (%d distinct):' % len(ops), dict(sorted(ops.items())))
      out, ms, names = run_tflite(path, args)
      outs = [out[k] for k in sorted(out, key=lambda k: int(k.split('_')[-1]) if k.split('_')[-1].isdigit() else 0)]
      for i, (o, r) in enumerate(zip(outs, ref)):
        r = r.numpy()
        d = np.abs(o.astype(np.float64) - r)
        print('  out%d %s %s max abs %.2e rel %.2e' % (i, r.shape, r.dtype, d.max(), d.max() / (np.abs(r).max() + 1e-12)))
      print('  CPU %.1f ms/call' % ms)
      del edge
      gc.collect()


if __name__ == '__main__':
  main()
