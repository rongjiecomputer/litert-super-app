"""Writes MusicCoCa goldens (tokenizer ids, embeddings, RVQ tokens) from the
Python reference in magenta_rt.musiccoca to test/goldens/music/.

    MAGENTA_HOME=~/magenta ~/mrt-venv/bin/python tools/mrt/musiccoca_ref.py

Models are loaded one at a time to stay inside a small WSL RAM budget.
"""

import gc
import json
import os
import pathlib

import numpy as np

from magenta_rt import audio as mrt_audio
from magenta_rt import musiccoca

OUT = pathlib.Path(__file__).resolve().parents[2] / 'test' / 'goldens' / 'music'
HOME = pathlib.Path(os.path.expanduser(os.environ.get('MAGENTA_HOME', '~/magenta')))
RES = HOME / 'magenta-rt-v3' / 'resources' / 'musiccoca'

PROMPTS = [
    'Dreamy Ambient Pads',
    'SOLO Jazz Guitar',
    '',
    'Heavy metal, 140 BPM!!! (drums & bass)',
    'lo-fi hip hop beats 90s',
    'Café música — 日本語のジャズ 🎷',
    '  multiple   spaces\tand\nnewline  ',
    'Éxito Ünïcode ÀÉÎÕ ß ǅ',
    '808 trap 2024-12-31 #1 @home',
    'Sitar & Tabla, raga "Yaman" [slow] {alap}',
    ' '.join(['epic orchestral crescendo'] * 40),  # > 127 tokens
]


def test_signal(n):
  """Deterministic integer-derived signal that the Dart test reproduces."""
  i = np.arange(n, dtype=np.int64)
  noise = ((i * 2654435761) >> 7 & 0xFFFF) / 32768.0 - 1.0
  saw = (i * 440 % 16000) / 8000.0 - 1.0
  return (0.1 * (0.5 * noise + 0.5 * saw)).astype(np.float32)


def l2(x):
  x = np.asarray(x, np.float32)
  n = np.linalg.norm(x, axis=-1, keepdims=True)
  return np.divide(x, n, out=x.copy(), where=n > 0)


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  mc = musiccoca.MusicCoCa(resource_dir=RES)

  ids_list, raw, mapped = [], [], []
  for text in PROMPTS:
    labels = mc._vocab.EncodeAsIds(text.lower())[:127]
    ids_list.append([1] + labels)

  enc = mc._text_encoder
  ins = enc.get_input_details()
  out_idx = enc.get_output_details()[0]['index']
  id_d = next(d for d in ins if d['dtype'] == np.int32)
  pad_d = next(d for d in ins if d['dtype'] == np.float32)
  for ids in ids_list:
    a = np.zeros(128, np.int32)
    a[:len(ids)] = ids
    p = np.ones(128, np.float32)
    p[:len(ids)] = 0.0
    enc.set_tensor(id_d['index'], a.reshape(id_d['shape']))
    enc.set_tensor(pad_d['index'], p.reshape(pad_d['shape']))
    enc.invoke()
    raw.append(enc.get_tensor(out_idx).flatten().astype(np.float32))
  raw = np.array(raw)
  del enc, mc._text_encoder
  gc.collect()

  mapped = mc.embed_batch_text(PROMPTS, use_mapper=True, seed=0)
  del mc._mapper
  gc.collect()

  audio_cases = {}
  for name, seconds in (('short', 1.5), ('long', 12.0)):
    sig = test_signal(int(seconds * 16000))
    if name == 'short':
      # The apps loop-pad short clips to 10 s before encoding.
      full = np.resize(sig, 160000)
      wav = mrt_audio.Waveform(full[:, None], 16000)
    else:
      wav = mrt_audio.Waveform(sig[:, None], 16000)
    audio_cases[name] = mc.embed_batch_audio([wav])[0]
  del mc._audio_preprocessor, mc._music_encoder
  gc.collect()

  blend_inputs = [
      ('text0+text1+text3', [mapped[0], mapped[1], mapped[3]], [0.5, 0.3, 0.2]),
      ('text0+audio_short', [mapped[0], audio_cases['short']], [1.0, 3.0]),
  ]
  blends = {}
  for name, embs, w in blend_inputs:
    w = np.asarray(w, np.float32)
    mix = sum(e * (wi / w.sum()) for e, wi in zip(embs, w))
    blends[name] = (w.tolist(), mix)

  all_embs = np.concatenate([
      mapped, np.array(list(audio_cases.values())),
      np.array([b[1] for b in blends.values()])])
  tokens = mc.tokenize(all_embs)

  n = len(PROMPTS)
  np.save(OUT / 'text_raw.npy', raw)
  np.save(OUT / 'text_mapped.npy', mapped.astype(np.float32))
  np.save(OUT / 'audio_embeddings.npy',
          np.array(list(audio_cases.values()), np.float32))
  np.save(OUT / 'blend_embeddings.npy',
          np.array([b[1] for b in blends.values()], np.float32))
  meta = {
      'prompts': PROMPTS,
      'ids': ids_list,
      'text_tokens': tokens[:n].tolist(),
      'audio_cases': {'short': {'seconds': 1.5, 'loop_pad': True},
                      'long': {'seconds': 12.0, 'loop_pad': False}},
      'audio_tokens': tokens[n:n + 2].tolist(),
      'blends': {
          k: {'weights': v[0], 'tokens': tokens[n + 2 + i].tolist()}
          for i, (k, v) in enumerate(blends.items())
      },
      'blend_members': {
          'text0+text1+text3': ['text:0', 'text:1', 'text:3'],
          'text0+audio_short': ['text:0', 'audio:short'],
      },
  }
  (OUT / 'musiccoca.json').write_text(json.dumps(meta, ensure_ascii=False))
  print('wrote', OUT)


if __name__ == '__main__':
  main()
