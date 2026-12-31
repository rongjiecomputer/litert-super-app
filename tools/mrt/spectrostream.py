"""PyTorch SpectroStream decoder (RVQ dequantizer + conv2d decoder + real-valued iSTFT).

Port of magenta_rt/jax/spectrostream.py (stft_spectrostream_40ms_generic_48khz_stereo).
One call decodes one 25 Hz code frame into 1920 stereo samples. Every piece of
streaming state is an explicit fixed-shape tensor so the step can be exported as a
stateless LiteRT graph.

Layout inside the network is NCHW with H = time (STFT steps), W = frequency bins.

Latency: the reference decoder ends in Lookahead(4), which drops the first 4 STFT
steps (one code frame) of decoder output. Streaming therefore emits one frame of
garbage on the first call after a reset (`valid = 0`); audio for code frame k
arrives with call k+1.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SAMPLE_RATE = 48000
FRAME = 1920  # samples per code frame
STFT_LEN = 960
STFT_HOP = 480
BINS = 480  # DC..bin 479; Nyquist bin is implicitly zero
STEPS_PER_FRAME = FRAME // STFT_HOP  # 4
NUM_LEVELS = 12  # RVQ levels used by the LM (of 64)
CODEBOOK = 1024
EMB_DIM = 256
LATENT_FREQ = 5
LATENT_CH = 512  # base_conv_depth 64 * prod(mults) 8

DEFAULT_DIR = os.path.expanduser('~/magenta/magenta-rt-v3/resources/spectrostream')


def _same_pad(k: int) -> tuple[int, int]:
  """Spatial padding of the reference Conv2D for stride 1: (k-1)//2 left."""
  total = k - 1
  return total // 2, total - total // 2


def _tconv_left_pad(k: int, s: int) -> int:
  """pad_left of sequence_layers.transpose_conv_explicit_padding mode 'same'."""
  amount = k + s - 2
  return k - 1 if s > k - 1 else math.ceil(amount / 2)


class CausalConv(nn.Module):
  """Conv2d, causal in time (state = last kt-1 input steps), 'same' in frequency."""

  def __init__(self, cin: int, cout: int, kt: int, kf: int):
    super().__init__()
    self.kt, self.kf = kt, kf
    self.weight = nn.Parameter(torch.zeros(cout, cin, kt, kf))
    self.bias = nn.Parameter(torch.zeros(cout))
    self.fpad = _same_pad(kf)
    assert self.fpad[0] == self.fpad[1]

  def forward(self, x, state):
    win = torch.cat([state, x], dim=2) if self.kt > 1 else x
    y = F.conv2d(win, self.weight, self.bias, padding=(0, self.fpad[0]))
    new_state = win[:, :, win.shape[2] - (self.kt - 1):] if self.kt > 1 else state
    return y, new_state


def _phase_taps(k: int, s: int, causal: bool = False):
  """Sub-pixel decomposition of one axis of a transposed conv (k multiple of s).

  Output index n = q*s + r reads input q + o. Returns (m, lo, hi, table) with the
  union of taps o in [lo, hi] and table[r] = list of (tap_index, kernel_index).
  """
  m = k // s
  cl = 0 if causal else k - 1 - _tconv_left_pad(k, s)  # leading outputs the reference crops
  offs = []
  for r in range(s):
    a, r2 = divmod(r + cl, s)
    offs.append([(a - j, j * s + r2) for j in range(m)])
  lo = min(o for row in offs for o, _ in row)
  hi = max(o for row in offs for o, _ in row)
  table = [[(o - lo, kk) for o, kk in row] for row in offs]
  return m, lo, hi, table


class CausalConvT(nn.Module):
  """ConvTranspose2d, causal in time, 'same' in frequency, as sub-pixel conv.

  litert-torch cannot legalize the lhs-dilated stablehlo.convolution a transposed
  conv lowers to, so each phase of the stride is computed by an ordinary conv with
  S_t*S_f*cout channels and interleaved afterwards (depth-to-space, kept at rank
  <= 5). Time runs over a window of the last m-1 input steps plus the new steps,
  which is the overlap-add the reference keeps as output state. The reference
  weights are stored as [kt,kf,cin,cout] (lhs-dilated cross-correlation).
  """

  def __init__(self, cin: int, cout: int, kt: int, kf: int, st: int, sf: int,
               freq: int, trim: bool = True):
    super().__init__()
    assert kt % st == 0 and kf % sf == 0
    self.cout, self.st, self.sf = cout, st, sf
    self.mt, lo_t, hi_t, _ = _phase_taps(kt, st, causal=True)
    assert lo_t == -(self.mt - 1) and hi_t == 0
    _, self.lo_f, self.hi_f, _ = _phase_taps(kf, sf)
    self.kt, self.kf = kt, kf
    # Mode A: one tap window covering every phase (hi-lo+1 taps). Mode B: the
    # reference crops cl leading outputs, so phase-aligned blocks q0..q1 with only
    # m taps each (plus one extra block) need fewer MACs when the union window is
    # wider than m+extra; the leading samples are sliced off afterwards.
    mf = kf // sf
    cl = kf - 1 - _tconv_left_pad(kf, sf)
    q0, q1 = cl // sf, (cl + freq * sf - 1) // sf
    self.mode_b = trim and (q1 - q0 + 1) * mf < freq * (self.hi_f - self.lo_f + 1)
    if self.mode_b:
      self.f_pad = (mf - 1 - q0, q1 - (freq - 1))
      assert min(self.f_pad) >= 0
      self.f_off = cl - q0 * sf
      nf_taps = mf
    else:
      self.f_pad = (-self.lo_f, self.hi_f)
      nf_taps = self.hi_f - self.lo_f + 1
    self.weight = nn.Parameter(torch.zeros(sf * st * cout, cin, self.mt, nf_taps))
    self.bias = nn.Parameter(torch.zeros(sf * st * cout))

  def load_reference(self, kernel: np.ndarray, bias: np.ndarray):
    """kernel [kt,kf,cin,cout] from the JAX checkpoint."""
    w_pt = np.ascontiguousarray(kernel[::-1, ::-1])  # transposed-conv convention
    tab_t = _phase_taps(self.kt, self.st, causal=True)[3]
    tab_f = _phase_taps(self.kf, self.sf, causal=self.mode_b)[3]
    w = np.zeros(tuple(self.weight.shape), np.float32)  # [(rf,rt,c), cin, tap_t, tap_f]
    for rf in range(self.sf):
      for rt in range(self.st):
        base = (rf * self.st + rt) * self.cout
        for (et, kt_i) in tab_t[rt]:
          for (ef, kf_i) in tab_f[rf]:
            w[base:base + self.cout, :, et, ef] = w_pt[kt_i, kf_i].T
    self.weight.data.copy_(torch.from_numpy(w))
    self.bias.data.copy_(torch.from_numpy(np.tile(bias, self.sf * self.st)))

  def forward(self, x, state):
    win = torch.cat([state, x], dim=2) if self.mt > 1 else x
    xp = F.pad(win, self.f_pad)
    y = F.conv2d(xp, self.weight, self.bias)  # [B, sf*st*C, L, F]
    # Depth-to-space with rank <= 4 only: the LiteRT WebGPU delegate falls back to
    # CPU for rank-5 reshape/transpose, which splits the graph at every upsample.
    b, _, length, freq = y.shape
    if self.sf > 1:
      y = y.reshape(b, self.sf, self.st * self.cout * length, freq)
      y = y.permute(0, 2, 3, 1).reshape(b, self.st * self.cout, length, freq * self.sf)
      freq *= self.sf
      if self.mode_b:
        y = y[:, :, :, self.f_off:self.f_off + x.shape[3] * self.sf]
        freq = x.shape[3] * self.sf
    if self.st > 1:
      y = y.reshape(b, self.st, self.cout * length, freq)
      y = y.permute(0, 2, 1, 3).reshape(b, self.cout, length * self.st, freq)
    new_state = win[:, :, win.shape[2] - (self.mt - 1):] if self.mt > 1 else state
    return y, new_state


class Conv1x1(nn.Module):
  def __init__(self, cin: int, cout: int):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros(cout, cin, 1, 1))
    self.bias = nn.Parameter(torch.zeros(cout))

  def forward(self, x):
    return F.conv2d(x, self.weight, self.bias)


class UpResUnit(nn.Module):
  """ELU -> ConvT -> ELU -> Conv3x3, plus [conv1x1] -> nearest upsample shortcut."""

  def __init__(self, cin: int, cout: int, kt: int, kf: int, st: int, sf: int,
               shortcut_conv: bool, freq: int):
    super().__init__()
    self.st, self.sf = st, sf
    self.up = CausalConvT(cin, cout, kt, kf, st, sf, freq)
    self.conv = CausalConv(cout, cout, 3, 3)
    self.shortcut = Conv1x1(cin, cout) if shortcut_conv else None

  def forward(self, x, s_up, s_conv):
    y, s_up = self.up(F.elu(x), s_up)
    y, s_conv = self.conv(F.elu(y), s_conv)
    sc = self.shortcut(x) if self.shortcut is not None else x
    sc = F.interpolate(sc, scale_factor=(self.st, self.sf), mode='nearest')
    return y + sc, s_up, s_conv


class FlatResUnit(nn.Module):
  """Stride-1 unit: two ELU -> Conv3x3 layers with identity shortcut."""

  def __init__(self, ch: int):
    super().__init__()
    self.conv_a = CausalConv(ch, ch, 3, 3)
    self.conv = CausalConv(ch, ch, 3, 3)

  def forward(self, x, s_a, s_b):
    y, s_a = self.conv_a(F.elu(x), s_a)
    y, s_b = self.conv(F.elu(y), s_b)
    return y + x, s_a, s_b


def _inverse_window() -> np.ndarray:
  """inverse_stft_window_fn(480, hann)(960): periodic hann / overlap-sum of hann^2."""
  n = np.arange(STFT_LEN)
  hann = 0.5 - 0.5 * np.cos(2 * np.pi * n / STFT_LEN)
  denom = (hann ** 2).reshape(-1, STFT_HOP).sum(0)
  denom = np.tile(denom, STFT_LEN // STFT_HOP)
  return np.where(denom == 0, 0, hann / denom).astype(np.float64)


def build_istft_matrix() -> np.ndarray:
  """Real matrix [2*BINS, 960]: (re|im bins) -> windowed time frame.

  Replaces complex irfft with real ops (LiteRT has no complex dtype on GPU). The
  Nyquist bin is zero in this codec (the decoder emits bins 0..479), and irfft
  drops the imaginary part of DC, which the sin term does for free.
  """
  k = np.arange(BINS)[:, None]
  n = np.arange(STFT_LEN)[None, :]
  ang = 2 * np.pi * k * n / STFT_LEN
  coef = np.where(k == 0, 1.0, 2.0) / STFT_LEN
  win = _inverse_window()[None, :]
  re = coef * np.cos(ang) * win
  im = -coef * np.sin(ang) * win
  return np.concatenate([re, im], axis=0).astype(np.float32)


# (name, cin, cout, kt, kf, st, sf, shortcut_conv) for decoder_0..6 in the checkpoint
_UP_LAYERS = [
    ('decoder_0', 512, 1024, 4, 3, 2, 1, True),
    ('decoder_1', 512, 256, 4, 4, 2, 2, True),
    ('decoder_2', 256, 256, 3, 4, 1, 2, False),
    ('decoder_3', 256, 256, 3, 4, 1, 2, False),
    ('decoder_4', 256, 128, 3, 6, 1, 3, True),
    ('decoder_5', 128, 128, 3, 4, 1, 2, False),
    ('decoder_6', 128, 64, 3, 4, 1, 2, True),
]
# frequency size at the input of decoder_i
_UP_FREQ = [5, 5, 10, 20, 40, 120, 240]


class SpectroStreamDecoder(nn.Module):
  GROUPS = 2  # stereo channels share the decoder_1.. weights and run as batch 2

  def __init__(self, num_levels: int = NUM_LEVELS):
    super().__init__()
    self.num_levels = num_levels
    self.register_buffer('rvq_table',
                         torch.zeros(num_levels * CODEBOOK, EMB_DIM))
    self.register_buffer('rvq_offsets',
                         torch.arange(num_levels, dtype=torch.int32) * CODEBOOK)
    self.in_first = Conv1x1(EMB_DIM, LATENT_FREQ * LATENT_CH)
    self.in_b1 = Conv1x1(EMB_DIM, LATENT_FREQ * LATENT_CH)
    self.in_b2 = Conv1x1(LATENT_FREQ * LATENT_CH, LATENT_FREQ * LATENT_CH)
    self.unit = FlatResUnit(LATENT_CH)
    self.ups = nn.ModuleList([
        UpResUnit(ci, co, kt, kf, st, sf, sc, fr)
        for (_, ci, co, kt, kf, st, sf, sc), fr in zip(_UP_LAYERS, _UP_FREQ)])
    self.out_conv = CausalConv(64, 2, 7, 7)
    self.register_buffer('istft_matrix', torch.from_numpy(build_istft_matrix()))

  # ---- state ------------------------------------------------------------
  def state_spec(self) -> list[tuple[str, tuple[int, ...]]]:
    """Ordered (name, shape) of every streaming state tensor (batch included)."""
    spec = [('unit_a', (1, LATENT_CH, 2, LATENT_FREQ)),
            ('unit_b', (1, LATENT_CH, 2, LATENT_FREQ))]
    for i, (name, ci, co, kt, kf, st, sf, _) in enumerate(_UP_LAYERS):
      b = 1 if i == 0 else self.GROUPS
      f = _UP_FREQ[i]
      spec.append((f'{name}_up', (b, ci, kt // st - 1, f)))
      spec.append((f'{name}_conv', (b, co, 2, f * sf)))
    spec.append(('out_conv', (self.GROUPS, 64, 6, BINS)))
    spec.append(('ola_tail', (2, STFT_LEN - STFT_HOP)))
    return spec

  def init_state(self) -> list[torch.Tensor]:
    return [torch.zeros(s) for _, s in self.state_spec()]

  # ---- pieces -----------------------------------------------------------
  def dequantize(self, codes):
    """codes: int32 [T, num_levels] in 0..1023 -> embeddings [T, 256]."""
    idx = codes + self.rvq_offsets
    emb = F.embedding(idx, self.rvq_table)  # [T, L, 256]
    return emb.sum(dim=1)

  def _decode_features(self, emb, states):
    """emb [T,256] -> raw decoder features [2*? ...]; returns ([4T steps, 480, 4], states)."""
    t = emb.shape[0]
    x = emb.t().reshape(1, EMB_DIM, t, 1)
    main = self.in_first(x)
    sc = self.in_b2(F.elu(self.in_b1(x)))
    x = main + sc  # [1, 5*512, T, 1]
    x = x.reshape(1, LATENT_FREQ, LATENT_CH, t).permute(0, 2, 3, 1)  # [1,512,T,5]
    it = iter(states)
    s_a, s_b = next(it), next(it)
    x, s_a, s_b = self.unit(x, s_a, s_b)
    new = [s_a, s_b]
    for i, up in enumerate(self.ups):
      s_up, s_conv = next(it), next(it)
      x, s_up, s_conv = up(x, s_up, s_conv)
      new += [s_up, s_conv]
      if i == 0:
        # channel_splits=2: split the 1024 channels into two stereo groups
        c = x.shape[1] // self.GROUPS
        x = torch.cat([x[:, :c], x[:, c:]], dim=0)
    y, s_out = self.out_conv(F.elu(x), next(it))
    new.append(s_out)
    # [2, 2(re,im), steps, 480] -> [4, steps, 480] = (L re, L im, R re, R im)
    y = y.reshape(1, 4, y.shape[2], BINS)
    return y, new

  def _istft(self, feat, tail, valid):
    """feat [1,4,S,480] -> audio [2, S*480], new tail [2, 480].

    `valid` zeroes the overlap-add contribution of the first (dropped) frame's last
    STFT step, which would otherwise leak into the first real output frame.
    """
    s = feat.shape[2]
    ri = feat.reshape(2, 2, s, BINS)  # [chan, (re,im), S, bins]
    ri = torch.cat([ri[:, 0], ri[:, 1]], dim=-1)  # [2, S, 960]
    frames = torch.matmul(ri, self.istft_matrix)  # [2, S, 960]
    head = frames[:, :, :STFT_HOP]
    back = frames[:, :, STFT_HOP:]
    prev = torch.cat([tail.reshape(2, 1, STFT_HOP), back[:, :-1]], dim=1)
    new_tail = back[:, -1]
    if s == STEPS_PER_FRAME:
      new_tail = new_tail * valid
    else:
      at_step = (torch.arange(s) == STEPS_PER_FRAME).to(prev.dtype).reshape(1, s, 1)
      prev = prev * (1.0 + at_step * (valid - 1.0))
    audio = (head + prev).reshape(2, s * STFT_HOP)
    return audio, new_tail

  # ---- public entry points ----------------------------------------------
  def step(self, codes, valid, *states):
    """codes int32 [N, levels] (N frames, 1 for the real-time graph); valid f32 [1].

    Returns (audio [2, N*1920], *new_states). The first frame decoded after a reset
    is the one the reference Lookahead drops: its audio is meaningless and must be
    discarded. Pass valid=0 on the first call after a reset and 1 afterwards; it
    blocks the dropped frame's overlap-add tail from reaching the first real frame.
    """
    emb = self.dequantize(codes)
    feat, new = self._decode_features(emb, states[:-1])
    audio, tail = self._istft(feat, states[-1], valid)
    return (audio, *new, tail)

  @torch.no_grad()
  def decode_sequence(self, codes: torch.Tensor) -> torch.Tensor:
    """Whole-sequence decode. codes int32 [T, L] -> audio [2, (T-1)*1920].

    Same arithmetic as the reference layer(): zero state, all frames at once,
    first STFT frame group dropped by the lookahead.
    """
    states = self.init_state()
    emb = self.dequantize(codes)
    feat, _ = self._decode_features(emb, states[:-1])
    feat = feat[:, :, STEPS_PER_FRAME:]
    audio, _ = self._istft(feat, states[-1], torch.ones(1))
    return audio

  @torch.no_grad()
  def decode_streaming(self, codes: torch.Tensor, chunk: int = 1):
    """Chunked streaming decode; returns audio [2, (T-1)*1920] (first frame dropped)."""
    states = self.init_state()
    outs = []
    for k in range(0, codes.shape[0], chunk):
      valid = torch.full((1,), 0.0 if k == 0 else 1.0)
      audio, *states = self.step(codes[k:k + chunk], valid, *states)
      outs.append(audio)
    return torch.cat(outs, dim=1)[:, FRAME:]


def load_decoder(directory: str = DEFAULT_DIR, num_levels: int = NUM_LEVELS,
                 dtype=torch.float32) -> SpectroStreamDecoder:
  model = SpectroStreamDecoder(num_levels)
  with safe_open(os.path.join(directory, 'decoder.safetensors'), 'np') as f:
    w = {k.removeprefix('params/decoder/'): f.get_tensor(k)
         for k in f.keys() if k.startswith('params/decoder/')}
    emb = f.get_tensor('params/quantizer/embedding')

  def conv(name):
    k = w[f'{name}/conv/kernel']  # (kt, kf, cin, cout)
    return torch.from_numpy(k).permute(3, 2, 0, 1).contiguous(), \
        torch.from_numpy(w[f'{name}/conv/bias'])

  def put(mod, wb):
    mod.weight.data.copy_(wb[0])
    mod.bias.data.copy_(wb[1])

  put(model.in_first, conv('input_layer/conv1x1_first'))
  put(model.in_b1, conv('input_layer/shortcut_layer/conv1x1_b1'))
  put(model.in_b2, conv('input_layer/shortcut_layer/conv1x1_b2'))
  put(model.unit.conv_a, conv('input_layers_residual_unit/conv2d_3x3_a'))
  put(model.unit.conv, conv('input_layers_residual_unit/conv2d_3x3'))
  for up, (name, ci, co, kt, kf, st, sf, sc) in zip(model.ups, _UP_LAYERS):
    up.up.load_reference(w[f'{name}/conv2dtranspose_{kt}x{kf}/conv/kernel'],
                         w[f'{name}/conv2dtranspose_{kt}x{kf}/conv/bias'])
    put(up.conv, conv(f'{name}/conv2d_3x3'))
    if sc:
      put(up.shortcut, conv(f'{name}/shortcut_layer/conv1x1'))
  put(model.out_conv, conv('output_layer/base_conv_last'))
  table = emb[:num_levels].reshape(num_levels * CODEBOOK, EMB_DIM)
  model.rvq_table.copy_(torch.from_numpy(np.ascontiguousarray(table)))
  return model.eval().to(dtype)
