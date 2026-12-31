"""Sampler-chain probes: which pieces of the per-level sampler stay on the WebGPU delegate.

Writes tools/mrt/.out/probes3/*.tflite (run with integration_test/music_op_probe_test.dart).
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out', 'probes3')
os.makedirs(OUT, exist_ok=True)
NEG = -30000.0
N = 1024


class P(nn.Module):
  def __init__(self, fn, **bufs):
    super().__init__()
    self.fn = fn
    for k, v in bufs.items():
      self.register_buffer(k, v)

  def forward(self, *a):
    return self.fn(self, *a)


def count_of(c):
  return (c.reshape(1, N, 1) <= c.reshape(1, 1, N)).float().sum(-1)


def kth_of(c, k):
  kk = torch.clamp(k, 1.0, float(N)).reshape(1, 1)
  return torch.where(count_of(c) >= kk, c, torch.full_like(c, NEG)).max(-1, keepdim=True).values


def probes():
  r = torch.randn
  c, g, T, k = r(1, N) * 5, r(1, N), torch.tensor([1.3]), torch.tensor([40.0])
  iota = torch.arange(N).float()
  yield 'p_count', P(lambda s, c: count_of(c)), (c,)
  yield 'p_le_only', P(lambda s, c: (c.reshape(1, N, 1) <= c.reshape(1, 1, N)).float()), (c,)
  yield 'p_kth', P(lambda s, c, k: kth_of(c, k)), (c, k)
  yield 'p_mask', P(lambda s, c, k: torch.where(c >= kth_of(c, k), c, torch.full_like(c, NEG))), (c, k)
  yield 'p_old', P(lambda s, c, g, T, k: torch.argmax(torch.where(c >= kth_of(c, k), c, torch.full_like(c, NEG)) + g * T, -1).to(torch.int32)), (c, g, T, k)
  def new(s, c, g, T, k):
    v = torch.where(c >= kth_of(c, k), c, torch.full_like(c, NEG)) + g * T
    oh = (v >= v.max(-1, keepdim=True).values).float()
    return oh, (oh * s.iota).sum(-1)
  yield 'p_new', P(new, iota=iota), (c, g, T, k)
  def new_emb(s, c, g, T, k):
    oh, tf = new(s, c, g, T, k)
    return F.linear(oh, s.w), tf
  yield 'p_new_emb', P(new_emb, iota=iota, w=r(768, N)), (c, g, T, k)
  yield 'p_cast_f2i', P(lambda s, x: x.to(torch.int32)), (r(1, 12) * 100,)
  yield 'p_cat_scalars', P(lambda s, *x: torch.cat(x, 0).reshape(1, 12)), tuple(r(1) for _ in range(12))
  yield 'p_argmax_cast', P(lambda s, c: torch.argmax(c, -1).to(torch.int32)), (c,)
  yield 'p_ge_max', P(lambda s, v: (v >= v.max(-1, keepdim=True).values).float()), (c,)
  yield 'p_dot_iota', P(lambda s, oh: (oh * s.iota).sum(-1), iota=iota), (r(1, N),)
  yield 'p_where_only', P(lambda s, c, kth: torch.where(c >= kth, c, torch.full_like(c, NEG))), (c, r(1, 1))
  yield 'p_sum_last', P(lambda s, x: x.sum(-1)), (r(1, N, N),)
  import depthformer as D
  iota_ = torch.arange(N).float()
  def s12(s, lg, g, T, k):
    toks = []
    for l in range(12):
      oh, tf = D.sample_level_onehot(lg[l:l + 1], torch.zeros(0), g[l:l + 1], T, k, s.iota)
      toks.append(tf)
    return torch.cat(toks, 0).reshape(1, 12).to(torch.int32)
  yield 's12_new', P(s12, iota=iota_), (r(12, N) * 5, r(12, N), T, k)
  def s12_nokk(s, lg, g, T, k):
    toks = []
    for l in range(12):
      cc = lg[l:l + 1]
      v = cc + g[l:l + 1] * T
      oh = (v >= v.max(-1, keepdim=True).values).float()
      toks.append((oh * s.iota).sum(-1))
    return torch.cat(toks, 0).reshape(1, 12).to(torch.int32)
  yield 's12_notopk', P(s12_nokk, iota=iota_), (r(12, N) * 5, r(12, N), T, k)
  def s12_notopk_cat(s, lg, g, T, k):
    toks = []
    for l in range(12):
      cc = lg[l:l + 1]
      v = cc + g[l:l + 1] * T
      oh = (v >= v.max(-1, keepdim=True).values).float()
      toks.append((oh * s.iota).sum(-1))
    return torch.cat(toks, 0)
  yield 's12_notopk_nocast', P(s12_notopk_cat, iota=iota_), (r(12, N) * 5, r(12, N), T, k)
  def s12_topk_only(s, lg, g, T, k):
    out = []
    for l in range(12):
      out.append(kth_of(lg[l:l + 1], k))
    return torch.cat(out, 0)
  yield 's12_kth_only', P(s12_topk_only), (r(12, N) * 5, r(12, N), T, k)
  yield 'p_max_last', P(lambda s, x: x.max(-1, keepdim=True).values), (r(1, N),)


def main():
  import litert_torch
  only = sys.argv[1:]
  for name, m, args in probes():
    if only and name not in only:
      continue
    try:
      litert_torch.convert(m.eval(), args).export(os.path.join(OUT, name + '.tflite'))
      print('ok', name, flush=True)
    except Exception as e:
      print('FAIL', name, str(e)[:200], flush=True)


if __name__ == '__main__':
  main()
