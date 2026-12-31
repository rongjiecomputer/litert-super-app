"""Frame-by-frame checks of the Dart engine against the PyTorch reference.

  python tools/mrt/engine_frames.py parity  .out/engine_dump_dartcpu_seed1.json [--frames 40]
  python tools/mrt/engine_frames.py table   a.wav b.wav ...      # per-40 ms RMS / centroid, first 1.5 s
  python tools/mrt/engine_frames.py torch   .out/engine_dump_X_seedN.json out.wav

`parity` rebuilds cond/cfg/Gumbel exactly as the Dart engine does (splitmix64 noise,
12 style levels with the 6-level masked tail, notes masked, drums masked) and runs
`Depthformer.frame_step` at B=1, both free-running and teacher-forced on Dart's own
previous codes, then decodes Dart's codes with the torch streaming decoder and compares
audio with the Dart WAV. Needs ~/mrt-venv, MAGENTA_HOME=~/magenta.
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.out')
RESERVED, MASK, FRAME, SR = 7, 6, 1920, 48000
GAMMA = np.uint64(0x9E3779B97F4A7C15)


def gumbel_stream(seed, frames):
  """Dart `SeededRng.fillGumbel`: 12*1024 draws per frame, sequential per reset."""
  n = frames * 12288
  i = np.arange(1, n + 1, dtype=np.uint64)
  with np.errstate(over='ignore'):
    z = np.uint64(seed) + i * GAMMA
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
  u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) / 9007199254740992.0
  return (-np.log(-np.log(u))).astype(np.float32).reshape(frames, 12, 1024)


def build_cond(style):
  c = np.full(141, MASK, np.int32)
  for i in range(6):
    c[i] = style[i] + RESERVED
  return c  # pitches and drum stay masked (no notes, drums not conditioned)


def load_dump(path):
  d = json.load(open(path))
  d['codes'] = np.array(d['codes'], np.int32).reshape(-1, 12)
  return d


def fade(audio, samples):
  if samples:
    audio[:, :samples] *= (np.arange(samples) / samples).astype(np.float32)
  return audio


def run_torch(d, frames, teacher=None):
  import torch
  import depthformer as df
  torch.set_grad_enabled(False)
  m = df.load_model()
  g = gumbel_stream(d['seed'], frames)
  cond = torch.from_numpy(build_cond(d['style'])).reshape(1, 1, 141)
  cfg = torch.tensor([d['cfg']], dtype=torch.float32)
  temp = torch.tensor([d['temperature']], dtype=torch.float32)
  topk = torch.tensor([d['top_k']], dtype=torch.int32)
  seen0 = 0
  st = list(m.empty_state(1))
  prev = torch.zeros(1, 12, dtype=torch.int32)
  offs = torch.arange(12) * 1024 + 6
  out = []
  for f in range(frames):
    if teacher is not None and f > 0:
      prev = (torch.from_numpy(teacher[f - 1]).int() + offs).reshape(1, 12).int()
    mask = df.Depthformer.window_mask(seen0 + f)
    codes, *st = m.frame_step(cond, cfg, prev, *st, mask, torch.from_numpy(g[f]),
                              temp, topk)
    prev = codes
    out.append((codes[0] - offs).numpy())
  return np.stack(out).astype(np.int32)


def decode(codes):
  import torch
  import spectrostream as ss
  dec = ss.load_decoder()
  # The exported graph (and the reference's int16 conversion) applies x0.5 and clips.
  a = dec.decode_streaming(torch.from_numpy(codes.astype(np.int32))).numpy()
  return np.clip(a * 0.5, -1.0, 1.0)


def snr(ref, x):
  return 10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - x) ** 2), 1e-30))


def cmd_parity(a):
  d = load_dump(a.dump)
  n = min(a.frames, len(d['codes']))
  want = d['codes'][:n]
  free = run_torch(d, n)
  tf = run_torch(d, n, teacher=want)
  for name, got in (('free-running', free), ('teacher-forced', tf)):
    eq = (got == want)
    first = np.argwhere(~eq)
    print(f'{name}: {eq.sum()}/{eq.size} codes equal; frames fully equal '
          f'{int(eq.all(1).sum())}/{n}; first mismatch '
          f'{tuple(first[0]) if len(first) else None}')
  wav, sr = sf.read(os.path.join(os.path.dirname(a.dump), os.path.basename(a.dump)
                                 .replace('engine_dump_', 'blip_').replace('.json', '.wav')))
  dart = wav.T[:, :(len(d['codes']) - 1) * FRAME]
  ref = fade(decode(d['codes']), d['fade_in_samples'])[:, :dart.shape[1]]
  print(f'decoder: Dart wav vs torch streaming decode of Dart codes: SNR {snr(ref, dart):.1f} dB, '
        f'max abs {np.abs(ref - dart).max():.2e} (16-bit quantization ~3e-5), '
        f'first 5 frames SNR {snr(ref[:, :5 * FRAME], dart[:, :5 * FRAME]):.1f} dB')


def frame_table(path, seconds=1.5):
  x, sr = sf.read(path)
  x = x.mean(1) if x.ndim > 1 else x
  rows = []
  for f in range(int(seconds * 25)):
    w = x[f * FRAME:(f + 1) * FRAME]
    rms = np.sqrt(np.mean(w ** 2)) if len(w) else 0.0
    spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) if len(w) else np.zeros(2)
    fr = np.fft.rfftfreq(len(w), 1 / sr) if len(w) else np.zeros(2)
    cen = (spec * fr).sum() / spec.sum() if spec.sum() > 0 else 0.0
    rows.append((rms, cen, np.abs(w).max() if len(w) else 0.0))
  return rows


def cmd_table(a):
  tabs = [frame_table(p) for p in a.wavs]
  print('ms   ' + '  '.join(f'{os.path.basename(p)[:22]:>22}' for p in a.wavs))
  for f in range(len(tabs[0])):
    cells = []
    for t in tabs:
      rms, cen, _ = t[f]
      db = 20 * np.log10(max(rms, 1e-7))
      cells.append(f'{db:7.1f} dB {cen:6.0f} Hz   ')
    print(f'{f * 40:4d} ' + ' '.join(cells))


def cmd_torch(a):
  d = load_dump(a.dump)
  n = len(d['codes'])
  codes = run_torch(d, n)
  audio = fade(decode(codes), d['fade_in_samples'])
  sf.write(a.out, audio.T, SR, subtype='PCM_16')
  print('wrote', a.out, audio.shape, 'codes equal to dump:', float((codes == d['codes']).mean()))


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('parity'); p.add_argument('dump'); p.add_argument('--frames', type=int, default=40)
  p.set_defaults(fn=cmd_parity)
  p = sub.add_parser('table'); p.add_argument('wavs', nargs='+'); p.set_defaults(fn=cmd_table)
  p = sub.add_parser('torch'); p.add_argument('dump'); p.add_argument('out')
  p.set_defaults(fn=cmd_torch)
  a = ap.parse_args()
  a.fn(a)
