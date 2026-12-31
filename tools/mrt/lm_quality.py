"""Quantized vs fp32 generator graphs on the 64 real frames of depthformer_ref.npz (CPU interpreter).

  python lm_quality.py temporal_fp32.tflite temporal_q.tflite depth_frame_fp32.tflite depth_frame_q.tflite
Teacher forced with the reference codes. Reports the temporal context cosine and the fraction of
depth_frame tokens that equal the fp32 graph's tokens for the same Gumbel noise.
"""
import os
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import depthformer as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out')


def runner(path):
  it = Interpreter(model_path=os.path.join(OUT, path), num_threads=4)
  return it.get_signature_runner()


def call(r, args):
  names = sorted(r.get_input_details(), key=lambda k: int(k.split('_')[-1]))
  out = r(**{n: np.asarray(a) for n, a in zip(names, args)})
  return [out[k] for k in sorted(out, key=lambda k: int(k.split('_')[-1]))]


def main():
  tf, tq, df, dq = (runner(p) for p in sys.argv[1:5])
  ref = np.load(os.path.join(OUT, 'depthformer_ref.npz'))
  cond, codes = ref['cond'][:1].astype(np.int32), ref['codes'].astype(np.int32)
  cs = ref['cfg_scales'].reshape(1, 3).astype(np.float32)
  z = np.zeros((12, 8, 41, 128), np.float32)
  sf, sq = [z.copy() for _ in range(4)], [z.copy() for _ in range(4)]
  rng = np.random.default_rng(1)
  prev = np.zeros((1, 12), np.int32)
  coss, agree, tot = [], 0, 0
  for t in range(64):
    mask = D.Depthformer.window_mask(t).numpy()
    of = call(tf, [cond[:, t:t + 1], cs, prev, *sf, mask])
    oq = call(tq, [cond[:, t:t + 1], cs, prev, *sq, mask])
    sf, sq = of[1:], oq[1:]
    a, b = of[0].ravel(), oq[0].ravel()
    coss.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    g = -np.log(-np.log(rng.uniform(1e-9, 1, (12, 1024)))).astype(np.float32)
    args = [of[0], cs, g, np.array([1.0], np.float32), np.array([40.0], np.float32)]
    tk_f = call(df, args)[0].ravel()
    tk_q = call(dq, [oq[0], cs, g, np.array([1.0], np.float32), np.array([40.0], np.float32)])[0].ravel()
    agree += int((tk_f == tk_q).sum()); tot += 12
    prev = codes[t:t + 1]
  print('temporal ctx cos: mean %.5f min %.5f' % (np.mean(coss), np.min(coss)))
  print('depth_frame token agreement (each side fed its own ctx): %.3f' % (agree / tot))


if __name__ == '__main__':
  main()
