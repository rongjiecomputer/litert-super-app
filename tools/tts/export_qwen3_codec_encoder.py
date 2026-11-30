"""Exports the Qwen3-TTS speech-tokenizer encoder (audio -> codec codes) to LiteRT.

Cloning a voice from a reference recording *and its transcript* (upstream
`x_vector_only_mode=False`) feeds the reference audio to the talker as codec
codes. The LiteRT community conversion only ships the codec *decoder*, so this
script builds `codec_encoder.tflite` from the encoder half of
`Qwen/Qwen3-TTS-Tokenizer-12Hz` (a Mimi-style codec: SEANet conv encoder,
8-layer causal transformer, stride-2 downsample to 12.5 Hz, split residual
vector quantizer; the first 16 codebooks are kept).

Run on Linux or macOS (litert-torch has no Windows wheels; on Windows use
WSL):

    python3 -m venv ~/litert-venv
    ~/litert-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch<2.15'
    ~/litert-venv/bin/pip install litert-torch safetensors numpy requests
    ~/litert-venv/bin/python tools/tts/export_qwen3_codec_encoder.py \
        --out ~/.litert-lm/models/qwen3-tts-0.6b/codec_encoder.tflite

Only the encoder tensors (~190 MB) are fetched from the tokenizer's
`model.safetensors` with HTTP range requests, not the 682 MB file (pass
--safetensors to use a local copy instead). Pass --verify-with-qwen-tts (needs
`pip install qwen-tts`) to check this re-implementation against the official
tokenizer's codes.

The graph has one signature per fixed input length (litert-torch cannot keep
the time axis dynamic): `samples_<N>` takes a 24 kHz waveform `[1, 1, N]` and
returns `codes` `[1, 16, N / 1920]` (int32). The model is causal, so the app
zero-pads a clip to the smallest bucket and keeps the first ceil(n / 1920)
frames. Buckets are multiples of 1920 samples (one frame) so no extra
padding is inserted inside the strided convolutions.

The modules below follow transformers' Mimi implementation (Apache-2.0)
without the transformers dependency.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = 'Qwen/Qwen3-TTS-Tokenizer-12Hz'
PREFIX = 'encoder.'
SAMPLE_RATE = 24000
FRAME = 1920  # samples per 12.5 Hz frame
NUM_CODES = 16
BUCKET_SECONDS = (4, 8)
ROOT = Path(__file__).resolve().parents[2]


# ---- Encoder (structure of transformers' Mimi, config from config.json) ----

class CausalConv1d(nn.Module):
    """Mimi's causal conv: left pad `effective_kernel - stride`, plus the
    extra right padding that makes the last frame complete."""

    def __init__(self, cin, cout, kernel, stride=1, bias=True,
                 pad_mode='constant'):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel, stride=stride, bias=bias)
        self.kernel, self.stride, self.pad_mode = kernel, stride, pad_mode
        self.pad_total = kernel - stride

    def forward(self, x):
        length = x.shape[-1]
        frames = (length - self.kernel + self.pad_total) / self.stride + 1
        ideal = (math.ceil(frames) - 1) * self.stride + (
            self.kernel - self.pad_total)
        x = F.pad(x, (self.pad_total, ideal - length), mode=self.pad_mode)
        return self.conv(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim, kernel=3, compress=2):
        super().__init__()
        hidden = dim // compress
        # Indices match the checkpoint keys (block.1 / block.3).
        self.block = nn.ModuleList([
            nn.ELU(), CausalConv1d(dim, hidden, kernel),
            nn.ELU(), CausalConv1d(hidden, dim, 1)])

    def forward(self, x):
        y = x
        for layer in self.block:
            y = layer(y)
        return x + y


class SeanetEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        f = cfg['num_filters']
        ratios = list(reversed(cfg['upsampling_ratios']))  # 4, 5, 6, 8
        layers = [CausalConv1d(cfg['audio_channels'], f, cfg['kernel_size'])]
        for r in ratios:
            layers += [ResidualBlock(f, cfg['residual_kernel_size'],
                                     cfg['compress']),
                       nn.ELU(), CausalConv1d(f, f * 2, r * 2, stride=r)]
            f *= 2
        layers += [nn.ELU(), CausalConv1d(f, cfg['hidden_size'],
                                          cfg['last_kernel_size'])]
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * self.scale


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['hidden_size']
        self.heads, self.head_dim = cfg['num_attention_heads'], cfg['head_dim']
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.theta = cfg['rope_theta']
        self.window = cfg['sliding_window']

    def forward(self, x):
        t = x.shape[1]
        h, dh = self.heads, self.head_dim

        def split(y):
            return y.view(1, t, h, dh).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(
            self.v_proj(x))
        inv = 1.0 / (self.theta ** (torch.arange(0, dh, 2).float() / dh))
        freqs = torch.arange(t).float()[:, None] * inv[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        i = torch.arange(t)[:, None]
        j = torch.arange(t)[None, :]
        allowed = (j <= i) & (i - j < self.window)
        mask = torch.zeros(t, t).masked_fill(~allowed, -1e9)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + mask
        out = F.softmax(att, dim=-1) @ v
        return self.o_proj(out.transpose(1, 2).reshape(1, t, h * dh))


def gelu_exact(x):
    # litert-torch lowers erf through jax's polynomial, which emits vhlo.fma
    # and fails StableHLO serialization (v1.19). Abramowitz-Stegun 7.1.26
    # (|err| < 1.5e-7) uses only abs/exp/div, which lower cleanly.
    z = x * 0.7071067811865476
    a = z.abs()
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    erf = torch.sign(z) * (1.0 - poly * torch.exp(-a * a))
    return 0.5 * x * (1.0 + erf)


class Mlp(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg['hidden_size'], cfg['intermediate_size'],
                             bias=False)
        self.fc2 = nn.Linear(cfg['intermediate_size'], cfg['hidden_size'],
                             bias=False)

    def forward(self, x):
        return self.fc2(gelu_exact(self.fc1(x)))


class TransformerLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, eps = cfg['hidden_size'], cfg['norm_eps']
        self.input_layernorm = nn.LayerNorm(d, eps=eps)
        self.post_attention_layernorm = nn.LayerNorm(d, eps=eps)
        self.self_attn = Attention(cfg)
        self.mlp = Mlp(cfg)
        self.self_attn_layer_scale = LayerScale(d)
        self.mlp_layer_scale = LayerScale(d)

    def forward(self, x):
        x = x + self.self_attn_layer_scale(
            self.self_attn(self.input_layernorm(x)))
        return x + self.mlp_layer_scale(
            self.mlp(self.post_attention_layernorm(x)))


class EncoderTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerLayer(cfg) for _ in range(cfg['num_hidden_layers'])])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Codebook(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.register_buffer('embed', torch.zeros(size, dim))

    def forward(self, r):  # r: [T, dim] -> (indices [T], quantized [T, dim])
        # argmin ||r - e||^2 == argmin ||e||^2 - 2 r.e
        dist = (self.embed ** 2).sum(-1)[None] - 2 * (r @ self.embed.t())
        idx = dist.argmin(dim=-1)
        return idx, F.embedding(idx, self.embed)


class ResidualVQ(nn.Module):
    def __init__(self, cfg, layers):
        super().__init__()
        self.input_proj = nn.Conv1d(cfg['hidden_size'],
                                    cfg['vector_quantization_hidden_dimension'],
                                    1, bias=False)
        self.layers = nn.ModuleList([
            Codebook(cfg['codebook_size'], cfg['codebook_dim'])
            for _ in range(layers)])

    def forward(self, x):  # x: [1, hidden, T] -> list of [T] index tensors
        r = self.input_proj(x)[0].t()
        codes = []
        for cb in self.layers:
            idx, q = cb(r)
            r = r - q
            codes.append(idx)
        return codes


class CodecEncoder(nn.Module):
    def __init__(self, cfg, num_codes=NUM_CODES):
        super().__init__()
        sem = cfg['num_semantic_quantizers']
        self.encoder = SeanetEncoder(cfg)
        self.encoder_transformer = EncoderTransformer(cfg)
        self.downsample = CausalConv1d(
            cfg['hidden_size'], cfg['hidden_size'], 4, stride=2, bias=False,
            pad_mode='replicate')
        self.semantic = ResidualVQ(cfg, sem)
        self.acoustic = ResidualVQ(cfg, num_codes - sem)

    def forward(self, wav):  # [1, 1, N] -> int32 [1, 16, N / 1920]
        x = self.encoder(wav)
        x = self.encoder_transformer(x.transpose(1, 2)).transpose(1, 2)
        x = self.downsample(x)
        codes = self.semantic(x) + self.acoustic(x)
        return torch.stack(codes, dim=0).unsqueeze(0).to(torch.int32)


# ---- Weights ---------------------------------------------------------------

_DTYPES = {'F16': np.float16, 'F32': np.float32}


def _decode(raw, dtype, shape):
    if dtype == 'BF16':
        u16 = np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype=_DTYPES[dtype]).astype(
        np.float32).reshape(shape)


def load_weights(safetensors=None):
    """Returns ({name: np.ndarray}, encoder_config) for the encoder."""
    if safetensors:
        data = Path(safetensors).read_bytes()
        n = struct.unpack('<Q', data[:8])[0]
        header = json.loads(data[8:8 + n])
        read = lambda a, b: data[8 + n + a:8 + n + b]  # noqa: E731
        config = json.loads(
            Path(safetensors).with_name('config.json').read_text())
    else:
        import requests
        url = f'https://huggingface.co/{REPO}/resolve/main/model.safetensors'
        s = requests.Session()

        def get(a, b):  # inclusive byte range
            r = s.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=300)
            r.raise_for_status()
            if len(r.content) != b - a + 1:
                raise RuntimeError('Server ignored the Range request')
            return r.content

        n = struct.unpack('<Q', get(0, 7))[0]
        header = json.loads(get(8, 8 + n - 1))
        keys = [k for k in header if k.startswith(PREFIX)]
        lo = min(header[k]['data_offsets'][0] for k in keys)
        hi = max(header[k]['data_offsets'][1] for k in keys)
        print(f'fetching {len(keys)} tensors ({(hi - lo) / 1e6:.1f} MB)')
        blob = get(8 + n + lo, 8 + n + hi - 1)
        read = lambda a, b: blob[a - lo:b - lo]  # noqa: E731
        config = s.get(f'https://huggingface.co/{REPO}/resolve/main/'
                       'config.json', timeout=60).json()
    weights = {}
    for k, v in header.items():
        if k.startswith(PREFIX):
            a, b = v['data_offsets']
            weights[k[len(PREFIX):]] = _decode(read(a, b), v['dtype'],
                                               v['shape'])
    return weights, config


def state_dict_from(weights, cfg):
    """Maps checkpoint tensors onto CodecEncoder's parameters: codebooks are
    `embed_sum / clamp(cluster_usage, eps)`; decode-only tensors are dropped."""
    out = {}
    for k, v in weights.items():
        k = (k.replace('quantizer.semantic_residual_vector_quantizer.',
                       'semantic.')
              .replace('quantizer.acoustic_residual_vector_quantizer.',
                       'acoustic.'))
        if k.endswith('.output_proj.weight') or k.endswith('.initialized') \
                or k.endswith('.cluster_usage'):
            continue
        if k.endswith('.codebook.embed_sum'):
            usage = weights[k_orig_usage(k, weights)]
            emb = v / np.maximum(usage, 1e-5)[:, None]
            out[k.replace('.codebook.embed_sum', '.embed')] = emb
            continue
        out[k] = v
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in
            out.items()}


def k_orig_usage(k, weights):
    prefix = ('quantizer.semantic_residual_vector_quantizer.'
              if k.startswith('semantic.') else
              'quantizer.acoustic_residual_vector_quantizer.')
    stem = k.split('.', 1)[1].replace('.codebook.embed_sum',
                                      '.codebook.cluster_usage')
    return prefix + stem


def test_signal(seconds=4.0):
    """Deterministic voiced-like test signal (regenerated by the Dart parity
    test): harmonic stack with vibrato and tremolo."""
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    f0 = 140 + 25 * np.sin(2 * math.pi * 3 * t)
    phase = 2 * math.pi * np.cumsum(f0) / SAMPLE_RATE
    y = sum(0.3 / h * np.sin(h * phase) for h in range(1, 9))
    y = y * (0.6 + 0.4 * np.sin(2 * math.pi * 0.5 * t))
    return y.astype(np.float32)


def official_codes(y):
    """Codes from the official tokenizer, or None if qwen-tts is missing."""
    try:
        from qwen_tts import Qwen3TTSTokenizer
    except ImportError:
        print('qwen-tts is not installed: skipping the official check')
        return None
    tok = Qwen3TTSTokenizer.from_pretrained(REPO)
    enc = tok.encode(y, sr=SAMPLE_RATE)
    return enc.audio_codes[0].cpu().numpy()[:, :NUM_CODES]  # [T, 16]


def agreement(a, b):
    n = min(len(a), len(b))
    return float((a[:n] == b[:n]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='codec_encoder.tflite')
    ap.add_argument('--safetensors', help='local model.safetensors')
    ap.add_argument('--verify-with-qwen-tts', action='store_true')
    ap.add_argument('--fixture', default=str(
        ROOT / 'test' / 'goldens' / 'tts' / 'codec_encoder_fixture.json'))
    a = ap.parse_args()

    weights, config = load_weights(a.safetensors)
    cfg = config['encoder_config']
    model = CodecEncoder(cfg).eval()
    missing, unexpected = model.load_state_dict(
        state_dict_from(weights, cfg), strict=False)
    # The 16 kept codebooks are the first 1 + 15 of the 1 + 31 stored.
    unexpected = [k for k in unexpected if not (
        k.startswith('acoustic.layers.') and int(k.split('.')[2]) >= 15)]
    if missing or unexpected:
        raise SystemExit(f'weight mismatch: missing={missing} '
                         f'unexpected={unexpected}')

    buckets = [s * SAMPLE_RATE for s in BUCKET_SECONDS]
    assert all(b % FRAME == 0 for b in buckets)
    y = test_signal(BUCKET_SECONDS[0])
    with torch.no_grad():
        ref = model(torch.from_numpy(y)[None, None])[0].t().numpy()  # [T, 16]
    print(f'torch codes: {ref.shape}')

    if a.verify_with_qwen_tts:
        off = official_codes(y)
        if off is not None:
            agree = agreement(ref, off)
            print(f'agreement(torch re-implementation, official) = {agree:.4f}')
            if agree < 0.98:
                raise SystemExit('re-implementation differs from the official '
                                 'tokenizer')
            ref = off

    import litert_torch
    builder = None
    for n in buckets:
        args = (torch.randn(1, 1, n),)
        builder = (litert_torch.signature(f'samples_{n}', model, args)
                   if builder is None else
                   builder.signature(f'samples_{n}', model, args))
    edge = builder.convert()
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    edge.export(str(out))
    print(f'wrote {out} ({out.stat().st_size / 1e6:.1f} MB), '
          f'signatures {[f"samples_{n}" for n in buckets]}')

    # Parity: LiteRT vs the reference codes on the test signal.
    from ai_edge_litert.interpreter import Interpreter
    interp = Interpreter(model_path=str(out))
    runner = interp.get_signature_runner(f'samples_{buckets[0]}')
    name = next(iter(runner.get_input_details()))
    got = next(iter(runner(**{name: y[None, None]}).values()))[0].T  # [T, 16]
    agree = agreement(got, ref)
    print(f'agreement(litert, reference) = {agree:.4f}')
    if agree < 0.95:
        raise SystemExit('LiteRT codes do not match the reference')

    fixture = {
        'seconds': float(BUCKET_SECONDS[0]),
        'frames': int(ref.shape[0]),
        'codes': [[int(c) for c in row] for row in ref],
    }
    Path(a.fixture).parent.mkdir(parents=True, exist_ok=True)
    Path(a.fixture).write_text(json.dumps(fixture))
    print('wrote', a.fixture)


if __name__ == '__main__':
    main()
