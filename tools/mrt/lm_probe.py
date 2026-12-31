"""Micro-graphs that isolate one construct each, to find what LiteRT WebGPU runs on the CPU.

Writes tools/mrt/.out/probes/*.tflite; run them with integration_test/music_op_probe_test.dart.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out', 'probes')
os.makedirs(OUT, exist_ok=True)
NEG = -30000.0


class P(nn.Module):
  def __init__(self, fn, **bufs):
    super().__init__()
    self.fn = fn
    for k, v in bufs.items():
      self.register_buffer(k, v)

  def forward(self, *a):
    return self.fn(self, *a)


def probes():
  r = torch.randn
  w3 = r(12, 1024, 768)
  yield 'gather_nd_weight', P(lambda s, h, lv: F.linear(h, torch.index_select(s.w, 0, lv.long())[0]), w=w3), (r(1, 768), torch.tensor([5], dtype=torch.int32))
  yield 'embed_1', P(lambda s, i: s.e(i.long()), e=r(12294, 1024)) if False else P(lambda s, i: F.embedding(i.long(), s.e), e=r(12294, 1024)), (torch.tensor([7], dtype=torch.int32),)
  yield 'embed_12_mean', P(lambda s, i: F.embedding(i.long(), s.e).mean(1), e=r(12294, 1024)), (torch.randint(0, 12000, (1, 12), dtype=torch.int32),)
  yield 'rmsnorm', P(lambda s, x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * s.g, g=r(1024)), (r(1, 1, 1024),)
  yield 'layernorm', P(lambda s, x: F.layer_norm(x, (768,), s.g, s.b, 1e-6), g=r(768), b=r(768)), (r(1, 768),)
  yield 'slice5d', P(lambda s, st: st[3]), (r(12, 1, 8, 41, 128),)
  yield 'stack5d', P(lambda s, *x: torch.stack(x)), tuple(r(1, 8, 41, 128) for _ in range(12))
  yield 'concat_window4d', P(lambda s, w, k: torch.cat([w, k], 2)[:, :, 1:]), (r(1, 8, 41, 128), r(1, 8, 1, 128))
  yield 'bmm_qk', P(lambda s, q, k: torch.matmul(q, k.transpose(-1, -2))), (r(1, 8, 1, 128), r(1, 8, 42, 128))
  yield 'softmax_mask', P(lambda s, l, m: torch.softmax(l + m, -1)), (r(1, 8, 1, 43), r(1, 1, 1, 43))
  yield 'attn_sink', P(lambda s, q, k, v: torch.matmul(torch.softmax(torch.cat([torch.matmul(q, s.sk.transpose(-1, -2)), torch.matmul(q, k.transpose(-1, -2))], -1), -1), torch.cat([s.sv.unsqueeze(0), v], 2)), sk=r(8, 1, 128), sv=r(8, 1, 128)), (r(1, 8, 1, 128), r(1, 8, 42, 128), r(1, 8, 42, 128))
  yield 'gelu_fc', P(lambda s, x: F.gelu(F.linear(x, s.w, s.b), approximate='tanh'), w=r(4096, 1024), b=r(4096)), (r(1, 1, 1024),)
  yield 'mask_where', P(lambda s, n: torch.where(s.slot >= (41 - n), 0.0, NEG).reshape(1, 1, 1, -1), slot=torch.arange(42).float()), (torch.tensor([3.0]),)
  yield 'n_clamp', P(lambda s, n: torch.clamp(n + 1.0, max=41.0)), (torch.tensor([3.0]),)
  yield 'level_is0', P(lambda s, c, lv: c * (lv == 0).float().reshape(1, 1), ), (r(1, 1024), torch.tensor([0], dtype=torch.int32))
  yield 'softcap_tanh', P(lambda s, x: torch.tanh(x / 30.0) * 30.0), (r(1, 1024),)
  yield 'onehot_cache5d', P(lambda s, c, k, lv: c * (1.0 - (s.d == lv.float()).float().reshape(1, 1, -1, 1)) + k * (s.d == lv.float()).float().reshape(1, 1, -1, 1), d=torch.arange(12).float()), (r(1, 6, 12, 128), r(1, 6, 1, 128), torch.tensor([4], dtype=torch.int32))
  yield 'heads_reshape', P(lambda s, x: x.reshape(1, 1, 8, 128).transpose(1, 2)), (r(1, 1, 1024),)
  yield 'merge_heads', P(lambda s, x: x.transpose(1, 2).reshape(1, 1, -1)), (r(1, 8, 1, 128),)
  yield 'split_qkv', P(lambda s, x: x.split(1024, -1)[1]), (r(1, 1, 3072),)
  yield 'count_topk', P(lambda s, c, k: torch.where((c.reshape(1, 1024, 1) <= c.reshape(1, 1, 1024)).float().sum(-1) >= k.float().reshape(1, 1), c, torch.full_like(c, NEG)).max(-1, keepdim=True).values), (r(1, 1024), torch.tensor([40], dtype=torch.int32))
  yield 'argmax', P(lambda s, c: torch.argmax(c, -1).to(torch.int32)), (r(1, 1024),)
  yield 'cfg_round', P(lambda s, x: torch.round((torch.clamp(x, -1.0, 7.0) + 1.0) / 0.2).to(torch.int32)), (r(1, 3),)
  yield 'slice4d_lead', P(lambda s, st: st[3:4]), (r(12, 8, 41, 128),)
  yield 'slice4d_lead_idx', P(lambda s, st: st[3]), (r(12, 8, 41, 128),)
  yield 'cat4d_lead', P(lambda s, *x: torch.cat(x, 0)), tuple(r(1, 8, 41, 128) for _ in range(12))
  yield 'slice3d_lead', P(lambda s, st: st[3 * 8:4 * 8]), (r(96, 41, 128),)
  yield 'cat3d_lead', P(lambda s, *x: torch.cat(x, 0)), tuple(r(8, 41, 128) for _ in range(12))
  yield 'slice_last_dim4d', P(lambda s, st: st[:, :, 1:]), (r(1, 8, 42, 128),)
  yield 'logits_onehot', P(lambda s, h, lv: (F.linear(h, s.w, s.b).reshape(-1, 12, 1024) * (s.d == lv.float()).float().reshape(1, 12, 1)).sum(1), w=r(12288, 768), b=r(12288), d=torch.arange(12).float()), (r(1, 768), torch.tensor([5], dtype=torch.int32))
  yield 'cache_update4d', P(lambda s, c, k, lv: c * (1.0 - (s.d == lv.float()).float().reshape(1, 1, -1, 1)) + k * (s.d == lv.float()).float().reshape(1, 1, -1, 1), d=torch.arange(12).float()), (r(6, 12, 128), r(6, 1, 128), torch.tensor([4], dtype=torch.int32))
  yield 'fc_big', P(lambda s, h: F.linear(h, s.w, s.b), w=r(12288, 768), b=r(12288)), (r(1, 768),)
  yield 'fc_big_reshape', P(lambda s, h: F.linear(h, s.w, s.b).reshape(1, 12, 1024), w=r(12288, 768), b=r(12288)), (r(1, 768),)
  yield 'bmm12_onehot', P(lambda s, h, lv: (torch.matmul(h.reshape(1, 1, 768), s.w.transpose(1, 2)) + s.b.unsqueeze(1)).reshape(12, 1024).mul((s.d == lv.float()).float().reshape(12, 1)).sum(0, keepdim=True), w=r(12, 1024, 768), b=r(12, 1024), d=torch.arange(12).float()), (r(1, 768), torch.tensor([5], dtype=torch.int32))
  yield 'fc12_onehot', P(lambda s, h, lv: sum(F.linear(h, s.w[k], s.b[k]) * (s.d[k] == lv.float()).float() for k in range(12)), w=r(12, 1024, 768), b=r(12, 1024), d=torch.arange(12).float()), (r(1, 768), torch.tensor([5], dtype=torch.int32))
  yield 'onehot_sum_only', P(lambda s, x, lv: (x * (s.d == lv.float()).float().reshape(1, 12, 1)).sum(1), d=torch.arange(12).float()), (r(1, 12, 1024), torch.tensor([5], dtype=torch.int32))
  def arith_topk(s, c, g, T, k):
    n = 1024
    ge = ((c.reshape(1, 1, n) - c.reshape(1, n, 1)) * 1e7 + 1.0).clamp(0.0, 1.0)  # [i,j] = c_j >= c_i
    count = ge.sum(-1)
    kth = (c + ((count - k + 1.0).clamp(0.0, 1.0) - 1.0) * 60000.0).max(-1, keepdim=True).values
    keep = ((c - kth) * 1e7 + 1.0).clamp(0.0, 1.0)
    return torch.argmax(c + (keep - 1.0) * 60000.0 + g * T, -1).to(torch.int32)
  yield 'arith_topk', P(arith_topk), (r(1, 1024) * 5, r(1, 1024), torch.tensor([1.3]), torch.tensor([40.0]))
  yield 'cmp_topk_full', P(lambda s, c, g, T, k: torch.argmax(torch.where(c >= torch.where((c.reshape(1, 1024, 1) <= c.reshape(1, 1, 1024)).float().sum(-1) >= k.reshape(1, 1), c, torch.full_like(c, -3e4)).max(-1, keepdim=True).values, c, torch.full_like(c, -3e4)) + g * T, -1).to(torch.int32)), (r(1, 1024) * 5, r(1, 1024), torch.tensor([1.3]), torch.tensor([40.0]))
  yield 'mulan_sum', P(lambda s, i: F.embedding(i.long() + s.o, s.e).sum(1), e=r(12372, 256), o=(torch.arange(12) * 1031).long()), (torch.randint(0, 1000, (1, 12), dtype=torch.int32),)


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
