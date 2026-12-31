"""Golden conditioning tokens for the Dart engine (test/music/engine_test.dart).

Independent transcription of `MidiNoteTracker` and
`MLXEngine::Impl::populate_condition_tokens` / the MusicCoCa prefix of
`generate_frame` (third_party/magenta-realtime/core/src), not of the Dart port.
Pure Python, no dependencies:

  MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc 'cd /mnt/c/Users/jie/Github/ai-litert && MAGENTA_HOME=~/magenta ~/mrt-venv/bin/python tools/mrt/engine_ref.py'
"""
import json
import os

RESERVED = 7
IDLE, ONSET, SUSTAIN, ONSET_RELEASED = 0, 1, 2, 3
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                   'test', 'goldens', 'music', 'engine_cond.json')


class Tracker:
  def __init__(self):
    self.s = [IDLE] * 128

  def note_on(self, p):
    self.s[p] = ONSET

  def note_off(self, p):
    if self.s[p] == ONSET:
      self.s[p] = ONSET_RELEASED
    elif self.s[p] == SUSTAIN:
      self.s[p] = IDLE

  def evaluate(self, p):
    cur = self.s[p]
    if cur == ONSET:
      self.s[p] = SUSTAIN
    elif cur == ONSET_RELEASED:
      self.s[p] = IDLE
    return cur


def token(state, onset_mode):
  if state == IDLE:
    return 0
  if onset_mode == 1:
    return 2 if state in (ONSET, ONSET_RELEASED) else 1
  return 3


def cond(tr, musiccoca, onset_mode, width, drumless, masked_tail=6):
  c = [0] * 141
  for i in range(12):
    c[i] = musiccoca[i] + RESERVED if i < 12 - masked_tail else RESERVED - 1
  if width >= 127:
    for i in range(128):
      c[12 + i] = RESERVED + token(tr.evaluate(i), onset_mode)
  else:
    states, active = [0] * 128, []
    for i in range(128):
      c[12 + i] = RESERVED - 1
      states[i] = tr.evaluate(i)
      if states[i] != IDLE:
        active.append(i)
    for i in active:
      for j in range(max(0, i - width), min(128, i + width + 1)):
        c[12 + j] = RESERVED
    for i in active:
      c[12 + i] = RESERVED + token(states[i], onset_mode)
  c[12 + 128] = RESERVED if drumless else RESERVED - 1
  return c


MC = [325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782]
MC2 = [(i * 97 + 13) % 1024 for i in range(12)]

# Per frame: (notes on, notes off) applied before the frame is evaluated.
SCRIPT = [
    ([], []),
    ([60, 64, 67], []),          # chord
    ([], []),                    # sustain
    ([72], [72]),                # on and off inside one frame: onset latch
    ([], [60]),
    ([0, 127], []),              # edge pitches
    ([], [64, 67, 0, 127]),
    ([], []),
]

CASES = [
    ('mask_default', MC, 0, 0, False),
    ('mask_width3', MC2, 0, 3, False),
    ('unmask_width0', MC, 1, 0, False),
    ('unmask_width12_drumless', MC2, 1, 12, True),
    ('mask_full_width', MC, 0, 127, False),
    ('unmask_full_width_drumless', MC2, 1, 127, True),
]


def main():
  cases = []
  for name, mc, mode, width, drumless in CASES:
    tr, frames = Tracker(), []
    for on, off in SCRIPT:
      for p in on:
        tr.note_on(p)
      for p in off:
        tr.note_off(p)
      frames.append(cond(tr, mc, mode, width, drumless))
    cases.append(dict(name=name, musiccoca=mc, onset_mode=mode, unmask_width=width,
                      drumless=drumless,
                      script=[dict(on=on, off=off) for on, off in SCRIPT],
                      cond=frames))
  os.makedirs(os.path.dirname(OUT), exist_ok=True)
  with open(OUT, 'w') as f:
    json.dump(cases, f)
  print('wrote', os.path.normpath(OUT), len(cases), 'cases')


def sampler_cases():
  """Top-k + Gumbel-max reference (`sample_level_ref` in depthformer.py, B=1)."""
  import numpy as np
  rng = np.random.default_rng(7)
  out = []
  for i, (temp, k) in enumerate([(1.0, 100), (0.5, 10), (2.0, 500), (1.0, 1),
                                 (1.0, 1024), (3.0, 40), (1.0, 2000)]):
    logits = (rng.standard_normal(1024) * 5).astype(np.float32)
    gumbel = (-np.log(-np.log(rng.random(1024)))).astype(np.float32)
    kk = int(np.clip(k, 1, 1024))
    kth = np.sort(logits)[-kk]
    c = np.where(logits >= kth, logits, np.float32(-30000.0))
    idx = int(np.argmax(c + gumbel * np.float32(temp)))
    out.append(dict(temperature=temp, top_k=k, logits=logits.tolist(),
                    gumbel=gumbel.tolist(), index=idx,
                    argmax=int(np.argmax(logits))))
  path = os.path.join(os.path.dirname(OUT), 'engine_sampler.json')
  with open(path, 'w') as f:
    json.dump(out, f)
  print('wrote', os.path.normpath(path), len(out), 'cases')


if __name__ == '__main__':
  main()
  sampler_cases()
