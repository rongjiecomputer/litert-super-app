"""Export the streaming SpectroStream decoder step to .tflite and sanity-check it.

Graph signature (all fixed shape, no dynamic dims):
  inputs : codes int32 [1,12] (levels 0..1023), valid f32 [1], then every state
           tensor in SpectroStreamDecoder.state_spec() order
  outputs: audio f32 [2,1920] (after gain/clip), then the updated states in the
           same order
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import spectrostream as ss  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '.out')


class StepWrapper(torch.nn.Module):
  """Adds the app-side output gain (0.5, from magenta_rt/mlx/system.py:80) and clip."""

  def __init__(self, dec, gain=0.5):
    super().__init__()
    self.dec = dec
    self.gain = gain

  def forward(self, codes, valid, *states):
    audio, *new = self.dec.step(codes, valid, *states)
    audio = torch.clamp(audio * self.gain, -1.0, 1.0)
    return (audio, *new)


def op_histogram(path):
  from ai_edge_litert.interpreter import Interpreter
  it = Interpreter(model_path=path)
  ops = it._get_ops_details()
  return collections.Counter(o['op_name'] for o in ops), len(ops)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--name', default='spectrostream_decoder_step')
  ap.add_argument('--frames', type=int, default=24, help='frames to run in the check')
  ap.add_argument('--chunk', type=int, default=1, help='code frames per graph call')
  args = ap.parse_args()
  import litert_torch

  dec = ss.load_decoder()
  wrapper = StepWrapper(dec).eval()
  states = dec.init_state()
  codes = torch.zeros(args.chunk, ss.NUM_LEVELS, dtype=torch.int32)
  sample = (codes, torch.zeros(1), *states)
  suffix = '' if args.chunk == 1 else f'_x{args.chunk}'
  path = os.path.join(OUT, args.name + suffix + '.tflite')
  t0 = time.time()
  with torch.no_grad():
    edge = litert_torch.convert(wrapper, sample)
  edge.export(path)
  print(f'exported {path} in {time.time() - t0:.0f}s, {os.path.getsize(path) / 1e6:.1f} MB')

  hist, n = op_histogram(path)
  print(f'{n} ops:')
  for k, v in sorted(hist.items(), key=lambda kv: -kv[1]):
    print(f'  {k}: {v}')

  from ai_edge_litert.interpreter import Interpreter
  it = Interpreter(model_path=path, num_threads=4)
  it.allocate_tensors()
  ins = it.get_input_details()
  outs = it.get_output_details()
  print('inputs:', [(d['name'], tuple(d['shape']), np.dtype(d['dtype']).name) for d in ins[:4]], '...')
  print(len(ins), 'inputs,', len(outs), 'outputs')

  # Match inputs by shape/dtype order: converter keeps argument order.
  ref = np.load(os.path.join(OUT, 'ref_jax.npz'))
  all_codes = ref['codes'][0].astype(np.int32)
  jax_wav = ref['wav'][0].T  # [2, N], un-gained
  t_states = [s.clone() for s in states]
  l_states = [s.numpy().copy() for s in states]
  snrs, times, l_all = [], [], []
  calls = args.frames // args.chunk
  for k in range(calls):
    valid = np.array([0.0 if k == 0 else 1.0], np.float32)
    c = all_codes[k * args.chunk:(k + 1) * args.chunk]
    with torch.no_grad():
      t_audio, *t_states = wrapper(torch.from_numpy(c), torch.from_numpy(valid), *t_states)
    for d, v in zip(ins, [c, valid] + l_states):
      it.set_tensor(d['index'], v.astype(d['dtype']))
    t0 = time.perf_counter()
    it.invoke()
    times.append((time.perf_counter() - t0) * 1000)
    res = [it.get_tensor(d['index']).copy() for d in outs]
    l_audio, l_states = res[0], res[1:]
    l_all.append(l_audio)
    if k > 0:
      ref_a = t_audio.numpy()
      err = np.sum((ref_a - l_audio) ** 2)
      snrs.append(10 * np.log10(np.sum(ref_a ** 2) / max(err, 1e-30)))
  print(f'tflite vs torch over {calls} calls: min SNR {min(snrs):.1f} dB, mean {np.mean(snrs):.1f} dB')
  got = np.concatenate(l_all, axis=1)[:, ss.FRAME:] / 0.5
  want = jax_wav[:, :got.shape[1]]
  print(f'tflite stream vs JAX (gain removed): max abs err {np.abs(got - want).max():.2e}, '
        f'SNR {10 * np.log10(np.sum(want ** 2) / np.sum((got - want) ** 2)):.1f} dB')
  skip = min(2, len(times) - 1)
  print(f'CPU invoke ms/call ({args.chunk} frame(s); 4 threads): median {np.median(times[skip:]):.0f}, '
        f'min {min(times[skip:]):.0f}, max {max(times[skip:]):.0f}; '
        f'per 40 ms frame: {np.median(times[skip:]) / args.chunk:.0f} ms')

  # The converter dropped no clamp in the op list, so verify clipping explicitly.
  big = [x.copy() for x in l_states]
  big[-2] = big[-2] * 1e6  # out_conv state -> huge features
  for d, v in zip(ins, [c, np.ones(1, np.float32)] + big):
    it.set_tensor(d['index'], v.astype(d['dtype']))
  it.invoke()
  y = it.get_tensor(outs[0]['index'])
  print(f'clip check: |audio| max with huge activations = {np.abs(y).max():.4f} (must be <= 1)')


if __name__ == '__main__':
  main()
