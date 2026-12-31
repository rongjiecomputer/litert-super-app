"""Depth-loop variants without the sampler, to find which cache layout WebGPU keeps on the GPU."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import depthformer as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out', 'probes3')


class Loop(nn.Module):
  def __init__(self, m, mode):
    super().__init__()
    self.m, self.mode = m, mode
    L = m.spec.levels
    for l in range(L):
      oh = torch.zeros(1, 1, L, 1); oh[0, 0, l, 0] = 1.0
      self.register_buffer(f'oh{l}', oh)
      mk = torch.full((1, 1, 1, L), D.NEG); mk[..., :l + 1] = 0.0
      self.register_buffer(f'mk{l}', mk)

  def forward(self, ctx):
    m, s = self.m, self.m.spec
    x = m.adapter(ctx).unsqueeze(1)
    if self.mode == 'cat':
      ks = [[] for _ in m.depth]; vs = [[] for _ in m.depth]
    else:
      K = [torch.zeros(1, s.d_heads, s.levels, s.head_dim) for _ in m.depth]
      V = [torch.zeros(1, s.d_heads, s.levels, s.head_dim) for _ in m.depth]
    for lvl in range(s.levels):
      for i, layer in enumerate(m.depth):
        q, k, v = layer.project(x)
        if self.mode == 'cat':
          ks[i].append(k); vs[i].append(v)
          x = layer.finish(x, D.attend(q, torch.cat(ks[i], 2), torch.cat(vs[i], 2), None, None, None))
        else:
          oh = getattr(self, f'oh{lvl}')
          K[i] = K[i] + k * oh; V[i] = V[i] + v * oh
          x = layer.finish(x, D.attend(q, K[i], V[i], getattr(self, f'mk{lvl}'), None, None))
      h = m.final_ln(x)[:, 0]
    return h


def main():
  import litert_torch
  m = D.load_model()
  for mode in sys.argv[1:] or ['cat', 'onehot']:
    w = Loop(m, mode).eval()
    litert_torch.convert(w, (torch.randn(1, 1024),)).export(os.path.join(OUT, f'loop_{mode}.tflite'))
    print('ok', mode, flush=True)


if __name__ == '__main__':
  main()
