"""PyTorch port of the Magenta RealTime 2 Depthformer generator, built for LiteRT export.

Only the single-frame streaming step exists: every piece of state is an explicit
fixed-shape tensor, there is no data-dependent Python control flow, and the batch
dimension B is the CFG arity (1 = no logit CFG, 3 = [cond, neg_style, neg_notes]).

Reference: magenta_rt/jax/depthformer.py (training layout), magenta_rt/mlx/{model,export}.py
(mrt2_small hyper-parameters and the streaming step), core/src/mlx_engine.cpp
(conditioning layout).
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Large enough to never win an argmax but representable in fp16, which a later
# precision pass may use.
# Folding the pre-norm scales into the next linear saves one op per norm but makes the int8 per-channel
# weight quantization coarser; MRT_FOLD_SCALE=0 keeps them as a separate multiply.
FOLD_SCALE = os.environ.get('MRT_FOLD_SCALE', '0') == '1'
# FC-based mean(x^2)+eps (saves an op) was not faster on WebGPU (a 1-output FC is a slow kernel).
NORM_FC = os.environ.get('MRT_NORM_FC', '0') == '1'
_ABL = os.environ.get('MRT_ABL', '')  # timing ablations only, never for shipped graphs
NEG = -30000.0
_R_SOFTPLUS_0 = 1.442695041  # 1 / softplus(0), baked into the reference query scale

# Conditioning layout: 12 MusicCoCa + 128 pitches + 1 drum, then 3 in-graph CFG tokens.
N_MUSICCOCA, N_PITCH, N_DRUM, N_CFG = 12, 128, 1, 3
N_COND = N_MUSICCOCA + N_PITCH + N_DRUM
# Per-channel vocab of the "regular" embedder: pianoroll 4 states, drum 2, CFG 41/41/9 values,
# plus 6 reserved ids (and a mask id for the non-CFG inputs).
_PER_CHANNEL_VOCAB = [4 + 7] * N_PITCH + [2 + 7] + [41 + 6] * 2 + [9 + 6]
_MULAN_VOCAB = 1024 + 7
CFG_RESERVED = 6  # CFG scale tokens have no dropout/mask row


@dataclasses.dataclass(frozen=True)
class Spec:
  enc_dim: int = 256
  t_layers: int = 12
  t_dim: int = 1024
  t_heads: int = 8
  t_ffn: int = 4096
  d_layers: int = 2
  d_dim: int = 768
  d_heads: int = 6
  d_ffn: int = 3072
  head_dim: int = 128
  window: int = 41  # past frames visible to temporal self/cross attention
  levels: int = 12
  codebook: int = 1024
  reserved: int = 6
  soft_cap: float = 30.0

  @property
  def vocab(self) -> int:
    return self.levels * self.codebook + self.reserved


MRT2_SMALL = Spec()


def rms_norm(x, scale, eps=1e-6):
  return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * scale


class RMSNorm(nn.Module):
  """x * rsqrt(mean(x^2) + eps) [* scale].

  mean+add run as one FULLY_CONNECTED (weight 1/dim, bias eps): one op fewer than MEAN+ADD, and
  per-op dispatch cost dominates under WebGPU. With scaled=False the scale is folded into the
  following linear at load (`fold_scale`)."""

  def __init__(self, dim, scaled=True):
    super().__init__()
    self.scaled = scaled
    if scaled:
      self.scale = nn.Parameter(torch.ones(dim))
    self.register_buffer('mean_w', torch.full((1, dim), 1.0 / dim))
    self.register_buffer('eps_b', torch.full((1,), 1e-6))

  def forward(self, x):
    if NORM_FC:
      y = x * torch.rsqrt(F.linear(x * x, self.mean_w, self.eps_b))
    else:
      y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return y * self.scale if self.scaled else y


def attend(q, k, v, mask_add, sink_k, sink_v):
  """Single-query attention with optional sink; q is pre-scaled except for the sink logit.

  The reference computes sink logits from the *unscaled* queries and real logits from
  per_dim_scale-scaled ones (sequence_layers jax dot_product_self_attention.py:625), so the
  per-dim scale is folded into the query projection and divided out of `sink_k` at load.
  """
  logits = torch.matmul(q, k.transpose(-1, -2))
  if mask_add is not None:
    logits = logits + mask_add
  if sink_k is not None:
    logits = torch.cat([torch.matmul(q, sink_k.transpose(-1, -2)), logits], dim=-1)
    sv = sink_v.unsqueeze(0).expand(v.shape[0], -1, -1, -1)
    v = torch.cat([sv, v], dim=2)
  return torch.matmul(torch.softmax(logits, dim=-1), v)


def _heads(x, h, d):  # [B,1,H*D] -> [B,H,1,D]
  return x.reshape(x.shape[0], 1, h, d).transpose(1, 2)


def _merge(x):  # [B,H,1,D] -> [B,1,H*D]
  return x.transpose(1, 2).reshape(x.shape[0], 1, -1)


class TemporalLayer(nn.Module):
  def __init__(self, s: Spec):
    super().__init__()
    d, hd = s.t_dim, s.t_heads * s.head_dim
    self.s = s
    self.sa_pre, self.sa_post = RMSNorm(d, scaled=not FOLD_SCALE), RMSNorm(d)
    self.sa_q, self.sa_k, self.sa_v = (nn.Linear(d, hd, bias=False) for _ in range(3))
    self.sa_out = nn.Linear(hd, d, bias=False)
    self.register_buffer('sa_sink_k', torch.zeros(s.t_heads, 1, s.head_dim))
    self.register_buffer('sa_sink_v', torch.zeros(s.t_heads, 1, s.head_dim))
    self.ca_pre, self.ca_post = RMSNorm(d, scaled=not FOLD_SCALE), RMSNorm(d)
    self.ca_q = nn.Linear(d, hd, bias=False)
    self.ca_k, self.ca_v = (nn.Linear(s.enc_dim, hd, bias=False) for _ in range(2))
    self.ca_out = nn.Linear(hd, d, bias=False)
    self.register_buffer('ca_sink_k', torch.zeros(s.t_heads, 1, s.head_dim))
    self.register_buffer('ca_sink_v', torch.zeros(s.t_heads, 1, s.head_dim))
    self.ffn_pre, self.ffn_post = RMSNorm(d, scaled=not FOLD_SCALE), RMSNorm(d)
    self.ffn1 = nn.Linear(d, s.t_ffn)
    self.ffn2 = nn.Linear(s.t_ffn, d)

  def forward(self, x, enc, sk, sv, ck, cv, mask_add):
    """x [B,1,D]; enc [B,1,E]; sk/sv/ck/cv [B*H,W,Dh] windows (rank 3: no layer reshapes);
    mask_add [1,1,W+2]: 0 for the sink slot, then the window mask. The sink key/value sit in the
    same concatenation as the window, so attention is one matmul/softmax/matmul."""
    s, B = self.s, x.shape[0]
    h, dh = s.t_heads, s.head_dim
    heads = lambda y: y.reshape(B * h, 1, dh)  # [B,1,H*Dh] -> [B*H,1,Dh] keeps (b,h) order
    sink = lambda c: c if B == 1 else c.repeat(B, 1, 1)
    xn = self.sa_pre(x)
    q, k, v = heads(self.sa_q(xn)), heads(self.sa_k(xn)), heads(self.sa_v(xn))
    K = torch.cat([sink(self.sa_sink_k), sk, k], 1)
    V = torch.cat([sink(self.sa_sink_v), sv, v], 1)
    x = x + self.sa_post(self.sa_out(_attn3(q, K, V, mask_add, B, h, dh)))
    new_sk, new_sv = K[:, 2:], V[:, 2:]

    q = heads(self.ca_q(self.ca_pre(x)))
    K = torch.cat([sink(self.ca_sink_k), ck, heads(self.ca_k(enc))], 1)
    V = torch.cat([sink(self.ca_sink_v), cv, heads(self.ca_v(enc))], 1)
    x = x + self.ca_post(self.ca_out(_attn3(q, K, V, mask_add, B, h, dh)))
    new_ck, new_cv = K[:, 2:], V[:, 2:]

    if 'noffn' not in _ABL:
      x = x + self.ffn_post(self.ffn2(F.gelu(self.ffn1(self.ffn_pre(x)), approximate='tanh')))
    return x, new_sk, new_sv, new_ck, new_cv


def _attn3(q, K, V, mask_add, B, h, dh):
  p = torch.softmax(torch.matmul(q, K.transpose(-1, -2)) + mask_add, dim=-1)
  return torch.matmul(p, V).reshape(B, 1, h * dh)


class DepthLayer(nn.Module):
  def __init__(self, s: Spec):
    super().__init__()
    d, hd = s.d_dim, s.d_heads * s.head_dim
    self.s = s
    self.pre, self.post = RMSNorm(d, scaled=not FOLD_SCALE), RMSNorm(d)
    self.q, self.k, self.v = (nn.Linear(d, hd, bias=False) for _ in range(3))
    self.out = nn.Linear(hd, d, bias=False)
    self.ffn_pre, self.ffn_post = RMSNorm(d, scaled=not FOLD_SCALE), RMSNorm(d)
    self.ffn1 = nn.Linear(d, s.d_ffn)
    self.ffn2 = nn.Linear(s.d_ffn, d)

  def project(self, x):
    h, dh = self.s.d_heads, self.s.head_dim
    xn = self.pre(x)
    q, k, v = self.q(xn), self.k(xn), self.v(xn)
    return _heads(q, h, dh), _heads(k, h, dh), _heads(v, h, dh)

  def finish(self, x, ctx):
    x = x + self.post(self.out(_merge(ctx)))
    return x + self.ffn_post(self.ffn2(F.gelu(self.ffn1(self.ffn_pre(x)), approximate='tanh')))


class Depthformer(nn.Module):
  """Conditioning encoder + temporal decoder + depth decoder of one mrt2 generator."""

  def __init__(self, spec: Spec = MRT2_SMALL):
    super().__init__()
    s = self.spec = spec
    # Encoder embeddings. The MusicCoCa table already includes the 768->enc_dim adapter
    # (linear, so sum-then-project == project-then-sum).
    self.mulan = nn.Embedding(12 * _MULAN_VOCAB, s.enc_dim)
    self.regular = nn.Embedding(1536, s.enc_dim)
    self.enc_ln = nn.LayerNorm(s.enc_dim, eps=1e-6)
    self.register_buffer('mulan_off', (torch.arange(N_MUSICCOCA) * _MULAN_VOCAB).long())
    offs = np.concatenate([[0], np.cumsum(_PER_CHANNEL_VOCAB)[:-1]])
    self.register_buffer('regular_off', torch.tensor(offs, dtype=torch.long))
    # The sqrt(model_dim) embedding scale is folded into the table at load.
    self.embed = nn.Embedding(s.vocab, s.t_dim)
    self.temporal = nn.ModuleList(TemporalLayer(s) for _ in range(s.t_layers))
    self.adapter = nn.Linear(s.t_dim, s.d_dim, bias=False)
    self.depth = nn.ModuleList(DepthLayer(s) for _ in range(s.d_layers))
    self.final_ln = nn.LayerNorm(s.d_dim, eps=1e-6)
    # Per-level window of the output projection; rows outside a level's 1024 ids are never sampled.
    self.register_buffer('logit_w', torch.zeros(s.levels, s.codebook, s.d_dim))
    self.register_buffer('logit_b', torch.zeros(s.levels, s.codebook))
    self.register_buffer('iota', torch.arange(s.codebook).float())
    # Separate constants per level (a stacked table needs a slice op in the graph).
    for k in range(s.levels - 1):
      self.register_buffer(f'sampler_t{k}', torch.zeros(s.d_dim, s.codebook))

  # ------------------------------------------------------------------ conditioning
  @staticmethod
  def cfg_tokens(scales: torch.Tensor) -> torch.Tensor:
    """[B,3] float CFG scales (musiccoca, notes, drums) -> int tokens incl. the reserved offset."""
    lo = torch.tensor([-1.0, -1.0, -1.0])
    step = torch.tensor([0.2, 0.2, 1.0])
    nbin = torch.tensor([40.0, 40.0, 8.0])
    b = torch.round((torch.minimum(torch.maximum(scales, lo), lo + step * nbin) - lo) / step)
    return torch.minimum(torch.clamp(b, min=0.0), nbin).to(torch.int32) + CFG_RESERVED

  def encode(self, cond, cfg_scales):
    """cond [B,1,141] int32 (ids already offset by the reserved count), cfg_scales [1,3] -> [B,1,E]."""
    B = cond.shape[0]
    cond = cond.reshape(B, N_COND).long()
    cfg = self.cfg_tokens(cfg_scales).long().expand(B, N_CFG)
    mulan = self.mulan(cond[:, :N_MUSICCOCA] + self.mulan_off).sum(1)
    reg_ids = torch.cat([cond[:, N_MUSICCOCA:], cfg], dim=1) + self.regular_off
    regular = self.regular(reg_ids).mean(1)
    return self.enc_ln(0.5 * (mulan + regular)).unsqueeze(1)

  # ------------------------------------------------------------------ temporal step
  @staticmethod
  def window_mask(frames_seen: int, window: int = 41) -> torch.Tensor:
    """[1,window+1] additive mask for the host to pass: history slot j is live iff j >= window - frames_seen."""
    seen = min(frames_seen, window)
    m = torch.full((1, window + 1), NEG)
    m[0, window - seen:] = 0.0
    return m

  @staticmethod
  def level_inputs(level: int, levels: int = 12):
    """(onehot [1,12], additive causal mask [1,12]) for depth_step; computed on the host because
    WebGPU runs int casts, compares and clamps on scalar tensors on the CPU."""
    oh = torch.zeros(1, levels)
    oh[0, level] = 1.0
    mask = torch.full((1, levels), NEG)
    mask[0, :level + 1] = 0.0
    return oh, mask

  def temporal_step(self, cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask):
    """One 40 ms frame of the temporal decoder.

    cond [B,1,141] int32; cfg_scales [1,3] f32; prev_codes [1,12] int32 (previous frame as
    unique code ids, SOS = 0 -> zeros); self_k/self_v/cross_k/cross_v [L,B*H,W,Dh] (4D: WebGPU
    runs 5D slices on the CPU); mask [1,W+1] f32 from `window_mask(frames_seen_before_this_step)`.
    Returns depth_context [B,1024] and the new (self_k, self_v, cross_k, cross_v).
    """
    s = self.spec
    enc = self.encode(cond, cfg_scales)
    x = self.embed(prev_codes.long()).mean(1, keepdim=True).expand(cond.shape[0], 1, s.t_dim)
    mask_add = torch.cat([torch.zeros(1, 1), mask], 1).reshape(1, 1, -1)  # sink slot is always visible
    B, H, W, Dh = cond.shape[0], s.t_heads, s.window, s.head_dim
    BH = B * H
    flat = lambda st: st.reshape(s.t_layers * BH, W, Dh)
    self_k, self_v, cross_k, cross_v = flat(self_k), flat(self_v), flat(cross_k), flat(cross_v)
    win = lambda st, i: st[i * BH:(i + 1) * BH]
    sks, svs, cks, cvs = [], [], [], []
    for i, layer in enumerate(self.temporal):
      if 'nolayers' in _ABL:
        a, b, c, d = win(self_k, i), win(self_v, i), win(cross_k, i), win(cross_v, i)
      else:
        x, a, b, c, d = layer(x, enc, win(self_k, i), win(self_v, i), win(cross_k, i), win(cross_v, i), mask_add)
      sks.append(a); svs.append(b); cks.append(c); cvs.append(d)
    out = lambda parts: torch.cat(parts, 0).reshape(s.t_layers, BH, W, Dh)
    return x[:, 0], out(sks), out(svs), out(cks), out(cvs)

  # ------------------------------------------------------------------ depth step (split graph)
  def depth_step(self, context, prev_code, level_onehot, level_mask, depth_k, depth_v):
    """One RVQ level. context [B,1024]; prev_code [1] int32 (unique id of the level-1 sample, ignored
    at level 0); level_onehot/level_mask [1,12] from `level_inputs`; depth_k/v [Ld,B*Hd,12,Dh]
    (zeros at the start of every frame). Returns window logits [B,1024] (soft-capped) and caches.
    """
    s = self.spec
    is0 = level_onehot[:, 0:1]
    x = self.adapter(context * is0 + self.embed(prev_code.long()) * (1.0 - is0)).unsqueeze(1)
    onehot = level_onehot.reshape(1, 1, -1, 1)
    mask_add = level_mask.reshape(1, 1, 1, -1)
    B, Hd, Dh = context.shape[0], s.d_heads, s.head_dim
    nk, nv = [], []
    for i, layer in enumerate(self.depth):
      q, k, v = layer.project(x)
      K = depth_k[i:i + 1].reshape(B, Hd, s.levels, Dh) * (1.0 - onehot) + k * onehot
      V = depth_v[i:i + 1].reshape(B, Hd, s.levels, Dh) * (1.0 - onehot) + v * onehot
      x = layer.finish(x, attend(q, K, V, mask_add, None, None))
      nk.append(K.reshape(1, B * Hd, s.levels, Dh)); nv.append(V.reshape(1, B * Hd, s.levels, Dh))
    h = self.final_ln(x)[:, 0]
    # One FC per level weighted by the one-hot: index_select on the weight lowers to GATHER_ND (CPU
    # on WebGPU) and a single [B,12,1024] multiply+sum gave wrong WebGPU results.
    logits = sum(F.linear(h, self.logit_w[k], self.logit_b[k]) * level_onehot[:, k:k + 1]
                 for k in range(s.levels))
    logits = torch.tanh(logits / s.soft_cap) * s.soft_cap
    return logits, torch.cat(nk, 0), torch.cat(nv, 0)

  def empty_depth_cache(self, B):
    s = self.spec
    z = torch.zeros(s.d_layers, B * s.d_heads, s.levels, s.head_dim)
    return z, z.clone()

  def empty_state(self, B):
    s = self.spec
    z = torch.zeros(s.t_layers, B * s.t_heads, s.window, s.head_dim)
    return z, z.clone(), z.clone(), z.clone()

  # ------------------------------------------------------------------ fused frame
  def frame_step(self, cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask,
                 gumbel, temperature, top_k):
    """Whole frame: temporal step, 12 depth levels, CFG combine, top-k + Gumbel-max sampling.

    gumbel [12,1024] f32 (one noise draw shared by the CFG group); temperature [1] f32;
    top_k [1] f32. With B > 1 the extra rows are negatives and use cfg_scales[0,:B-1]
    (musiccoca then notes) as logit-guidance weights.
    Returns codes [1,12] int32 (unique ids) and the new state.
    """
    ctx, sk, sv, ck, cv = self.temporal_step(
        cond, cfg_scales, prev_codes, self_k, self_v, cross_k, cross_v, mask)
    codes = self.depth_frame(ctx, cfg_scales, gumbel, temperature, top_k, unique_ids=True)
    return codes, sk, sv, ck, cv

  def depth_frame(self, context, cfg_scales, gumbel, temperature, top_k, unique_ids=False):
    """The 12-level depth loop in one graph: context [B,1024] -> codes [1,12] int32.

    By default the codes are window indices 0..1023 (raw tokens): the host adds `6 + 1024*level` for
    the next frame's `prev_codes`. Integer arithmetic in-graph ran on the CPU under WebGPU.
    """
    s = self.spec
    B = context.shape[0]
    x = self.adapter(context).unsqueeze(1)
    ks = [[] for _ in self.depth]
    vs = [[] for _ in self.depth]
    toks = []
    for lvl in range(s.levels):
      for i, layer in enumerate(self.depth):
        q, k, v = layer.project(x)
        ks[i].append(k); vs[i].append(v)
        x = layer.finish(x, attend(q, torch.cat(ks[i], 2), torch.cat(vs[i], 2), None, None, None))
      h = self.final_ln(x)[:, 0]
      logits = F.linear(h, self.logit_w[lvl], self.logit_b[lvl])
      logits = torch.tanh(logits / s.soft_cap) * s.soft_cap
      oh, tokf = sample_level_onehot(logits, cfg_scales[0, :B - 1], gumbel[lvl:lvl + 1], temperature, top_k,
                                     self.iota)
      toks.append(tokf)
      if lvl + 1 < s.levels:
        # Embedding row + adapter folded into one [1024,768] table per level: a one-hot FULLY_CONNECTED
        # replaces ARG_MAX/CAST/EMBEDDING_LOOKUP/adapter, which ran partly on the CPU under WebGPU.
        x = F.linear(oh, getattr(self, f'sampler_t{lvl}')).unsqueeze(1).expand(B, 1, -1)
    out = torch.cat(toks, 0).reshape(1, s.levels).to(torch.int32)  # one CAST at the end; ids < 2^24 are exact
    if unique_ids:
      out = out + (s.reserved + torch.arange(s.levels) * s.codebook).to(torch.int32)
    return out


def sample_level_onehot(logits, scales, gumbel, temperature, top_k, iota):
  """Same sampler as `sample_level`, but returns (one-hot [1,1024] f32, index [1] f32) so the next
  level's embedding can be a matmul. Ties at the maximum would give a multi-hot; with continuous
  Gumbel noise they do not occur."""
  c = logits[0:1]
  for i in range(1, logits.shape[0]):
    c = c + scales[i - 1] * (logits[0:1] - logits[i:i + 1])
  n = c.shape[-1]
  if 'nosamp' in _ABL:
    v = c + gumbel * temperature
  else:
    count = (c.reshape(1, n, 1) <= c.reshape(1, 1, n)).float().sum(-1)
    kk = torch.clamp(top_k, 1.0, float(n)).reshape(1, 1)
    kth = torch.where(count >= kk, c, torch.full_like(c, NEG)).max(-1, keepdim=True).values
    v = torch.where(c >= kth, c, torch.full_like(c, NEG)) + gumbel * temperature
  oh = (v >= v.max(-1, keepdim=True).values).float()
  return oh, (oh * iota).sum(-1)


def sample_level(logits, scales, gumbel, temperature, top_k):
  """logits [B,1024] -> window index [1] int. CFG: c + sum_i s_i (c - n_i), then top-k, Gumbel-max."""
  c = logits[0:1]
  for i in range(1, logits.shape[0]):
    c = c + scales[i - 1] * (logits[0:1] - logits[i:i + 1])
  # k-th largest value without sort/topk: both lower to STABLEHLO_SORT, which the LiteRT
  # runtimes lack. Rank by counting (N^2 = 1M compares per level) and take the largest value
  # whose count of values >= it reaches k; identical to sort-based thresholding, ties included.
  n = c.shape[-1]
  count = (c.reshape(1, n, 1) <= c.reshape(1, 1, n)).float().sum(-1)
  kk = torch.clamp(top_k, 1.0, float(n)).reshape(1, 1)  # float: an in-graph int->float CAST ran on the CPU
  kth = torch.where(count >= kk, c, torch.full_like(c, NEG)).max(-1, keepdim=True).values
  masked = torch.where(c >= kth, c, torch.full_like(c, NEG))
  return torch.argmax(masked + gumbel * temperature, dim=-1)


def sample_level_ref(logits: np.ndarray, scales: Sequence[float], gumbel: np.ndarray,
                     temperature: float, top_k: int) -> int:
  """Plain NumPy reference of the host-side sampler (mirrors mlx/depthformer.py sampling)."""
  c = logits[0].astype(np.float64)
  for i in range(1, logits.shape[0]):
    c = c + scales[i - 1] * (logits[0] - logits[i])
  k = int(np.clip(top_k, 1, c.shape[-1]))
  kth = np.sort(c)[-k]
  c = np.where(c >= kth, c, NEG)
  return int(np.argmax(c + gumbel * temperature))


# ---------------------------------------------------------------------- weights
def default_checkpoint() -> str:
  home = os.environ.get('MAGENTA_HOME', os.path.expanduser('~/magenta'))
  return os.path.join(home, 'magenta-rt-v3', 'checkpoints', 'mrt2_small.safetensors')


def load_model(path: str | None = None, spec: Spec = MRT2_SMALL) -> Depthformer:
  from safetensors import safe_open
  path = path or default_checkpoint()
  m = Depthformer(spec)
  s = spec
  P = 'params/depthformer/'
  with safe_open(path, 'pt') as f:
    g = lambda k: f.get_tensor(P + k).float()

    def lin(kernel):  # [in, N, H] or [out, N, H] projections -> torch [out, in] rows
      return kernel.reshape(kernel.shape[0], -1)

    def qscale(base):  # per-dim query scale, softplus(per_dim_scale) * r / sqrt(dh)
      return F.softplus(g(base + '/per_dim_scale')) * (_R_SOFTPLUS_0 / math.sqrt(s.head_dim))

    def fold_q(kernel, scale, heads):  # [D,N,H] -> [N*H, D], q scale folded per head dim
      return (kernel * scale).reshape(kernel.shape[0], -1).T

    def put(mods, w, scale=None):
      # split a stacked [sum(out), in] weight over separate Linears; the pre-norm scale multiplies the
      # input columns, so the norm itself has no scale op
      if scale is not None:
        w = w * scale[None, :]
      for mod, part in zip(mods, w.split(mod_out(mods), dim=0)):
        mod.weight.copy_(part)

    def mod_out(mods):
      return [mod.weight.shape[0] for mod in mods]

    with torch.no_grad():
      mulan = g('encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding')
      adapter = g('encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel')
      m.mulan.weight.copy_(mulan @ adapter)
      m.regular.weight.copy_(g('encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding'))
      m.enc_ln.weight.copy_(g('encoder/body/encoder_ln/scale'))
      m.enc_ln.bias.copy_(g('encoder/body/encoder_ln/bias'))
      m.embed.weight.copy_(g('decoder/decoder_embedding/embedding/embedding') * math.sqrt(s.t_dim))

      for i, L in enumerate(m.temporal):
        b = f'decoder/temporal_body/transformer/x_layers_{i}/'
        sa, ca = b + 'self_attention/', b + 'cross_attention/'
        qs = qscale(sa + 'attention')
        put((L.sa_q, L.sa_k, L.sa_v), torch.cat([
            fold_q(g(sa + 'attention/query_projection/kernel'), qs, s.t_heads),
            lin(g(sa + 'attention/key_projection/kernel')).T,
            lin(g(sa + 'attention/value_projection/kernel')).T,
        ], dim=0), g(sa + 'pre_norm/scale') if FOLD_SCALE else None)
        if not FOLD_SCALE: L.sa_pre.scale.copy_(g(sa + 'pre_norm/scale'))
        L.sa_out.weight.copy_(lin(g(sa + 'output_projection/kernel')))
        L.sa_post.scale.copy_(g(sa + 'post_norm/scale'))
        L.sa_sink_k.copy_(g(sa + 'attention/sink_key_embeddings').permute(1, 0, 2) / qs)
        L.sa_sink_v.copy_(g(sa + 'attention/sink_value_embeddings').permute(1, 0, 2))
        qs = qscale(ca + 'attention')
        put((L.ca_q,), fold_q(g(ca + 'attention/query_projection/kernel'), qs, s.t_heads), g(ca + 'pre_norm/scale') if FOLD_SCALE else None)
        if not FOLD_SCALE: L.ca_pre.scale.copy_(g(ca + 'pre_norm/scale'))
        put((L.ca_k, L.ca_v), torch.cat([
            lin(g(ca + 'attention/key_projection/kernel')).T,
            lin(g(ca + 'attention/value_projection/kernel')).T], dim=0))
        L.ca_out.weight.copy_(lin(g(ca + 'output_projection/kernel')))
        L.ca_post.scale.copy_(g(ca + 'post_norm/scale'))
        L.ca_sink_k.copy_(g(ca + 'attention/sink_key_embeddings').permute(1, 0, 2) / qs)
        L.ca_sink_v.copy_(g(ca + 'attention/sink_value_embeddings').permute(1, 0, 2))
        ff = b + 'ffn/'
        L.ffn1.weight.copy_(g(ff + 'ffn_layer1/kernel').T * (g(ff + 'pre_norm/scale')[None, :] if FOLD_SCALE else 1.0)); L.ffn1.bias.copy_(g(ff + 'ffn_layer1/bias'))
        if not FOLD_SCALE: L.ffn_pre.scale.copy_(g(ff + 'pre_norm/scale'))
        L.ffn2.weight.copy_(g(ff + 'ffn_layer2/kernel').T); L.ffn2.bias.copy_(g(ff + 'ffn_layer2/bias'))
        L.ffn_post.scale.copy_(g(ff + 'post_norm/scale'))

      m.adapter.weight.copy_(g('decoder/depth_body/depth_input_adapter/kernel').T)
      for i, L in enumerate(m.depth):
        b = f'decoder/depth_body/transformer/x_layers_{i}/'
        sa = b + 'self_attention/'
        qs = qscale(sa + 'attention')
        put((L.q, L.k, L.v), torch.cat([
            fold_q(g(sa + 'attention/query_projection/kernel'), qs, s.d_heads),
            lin(g(sa + 'attention/key_projection/kernel')).T,
            lin(g(sa + 'attention/value_projection/kernel')).T], dim=0), g(sa + 'pre_norm/scale') if FOLD_SCALE else None)
        if not FOLD_SCALE: L.pre.scale.copy_(g(sa + 'pre_norm/scale'))
        L.out.weight.copy_(lin(g(sa + 'output_projection/kernel')))
        L.post.scale.copy_(g(sa + 'post_norm/scale'))
        ff = b + 'ffn/'
        L.ffn1.weight.copy_(g(ff + 'ffn_layer1/kernel').T * (g(ff + 'pre_norm/scale')[None, :] if FOLD_SCALE else 1.0)); L.ffn1.bias.copy_(g(ff + 'ffn_layer1/bias'))
        if not FOLD_SCALE: L.ffn_pre.scale.copy_(g(ff + 'pre_norm/scale'))
        L.ffn2.weight.copy_(g(ff + 'ffn_layer2/kernel').T); L.ffn2.bias.copy_(g(ff + 'ffn_layer2/bias'))
        L.ffn_post.scale.copy_(g(ff + 'post_norm/scale'))
      m.final_ln.weight.copy_(g('decoder/depth_body/final_ln/scale'))
      m.final_ln.bias.copy_(g('decoder/depth_body/final_ln/bias'))
      w = g('decoder/depth_body/to_logits/kernel').T  # [vocab, d]
      bias = g('decoder/depth_body/to_logits/bias')
      for k in range(s.levels):
        lo = s.reserved + k * s.codebook
        m.logit_w[k].copy_(w[lo:lo + s.codebook]); m.logit_b[k].copy_(bias[lo:lo + s.codebook])
      for k in range(s.levels - 1):
        lo = s.reserved + k * s.codebook
        getattr(m, f'sampler_t{k}').copy_(m.adapter.weight @ m.embed.weight[lo:lo + s.codebook].T)
  return m.eval()
