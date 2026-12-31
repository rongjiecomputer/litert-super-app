import 'dart:math' as math;
import 'dart:typed_data';

const mrtLevels = 12;
const mrtCodebook = 1024;

/// Ids below the first codebook: six reserved plus SOS (`reserved + 1024 *
/// level + index` is the "unique id" the generator embeds).
const mrtCodeOffset = 6;

/// Deterministic uniform source (splitmix64). The reference apps use an
/// unseeded device RNG, so only per-seed determinism matters here.
class SeededRng {
  SeededRng(int seed) : _s = seed;
  int _s;

  int _next() {
    _s = (_s + 0x9E3779B97F4A7C15);
    var z = _s;
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EB;
    return z ^ (z >>> 31);
  }

  /// Uniform in (0, 1).
  double nextDouble() => ((_next() >>> 11) + 0.5) / 9007199254740992.0;

  /// Fills [out] with standard Gumbel noise, `-log(-log(u))`.
  void fillGumbel(Float32List out) {
    for (var i = 0; i < out.length; i++) {
      out[i] = -math.log(-math.log(nextDouble()));
    }
  }
}

final _f1 = Float32List(1);
double _f32(double x) {
  _f1[0] = x;
  return _f1[0];
}

/// Top-k + Gumbel-max over one level's 1024 logits, the host twin of
/// `sample_level` in `tools/mrt/depthformer.py` for a single CFG row:
/// `argmax(where(c >= kth, c, -inf) + gumbel * temperature)`. Ties at the
/// k-th value are all kept, as in the graph. Returns the window index.
///
/// [scratch] must hold [mrtCodebook] floats.
int sampleLevel(
  Float32List logits,
  Float32List gumbel,
  int gumbelOffset,
  double temperature,
  int topK,
  Float32List scratch,
) {
  const n = mrtCodebook;
  final k = topK < 1 ? 1 : (topK > n ? n : topK);
  var kth = double.negativeInfinity;
  if (k < n) {
    scratch.setRange(0, n, logits);
    scratch.sort();
    kth = scratch[n - k];
  }
  var best = -1;
  var bestV = double.negativeInfinity;
  final t = _f32(temperature);
  for (var i = 0; i < n; i++) {
    final c = logits[i];
    if (c < kth) continue;
    final v = _f32(c + _f32(gumbel[gumbelOffset + i] * t));
    if (best < 0 || v > bestV) {
      best = i;
      bestV = v;
    }
  }
  return best;
}
