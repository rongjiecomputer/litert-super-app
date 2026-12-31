import 'dart:math' as math;
import 'dart:typed_data';

/// `np.random.RandomState(seed).randn(n)` reproduced bit-exactly: MT19937
/// with numpy's scalar seeding and the legacy polar Box-Muller transform.
///
/// MusicCoCa's mapper was trained with this exact noise, and the reference
/// apps feed `RandomState(0).randn(768)`; any other Gaussian source changes
/// the mapped embedding and the RVQ tokens.
class NumpyRandomState {
  NumpyRandomState(int seed) {
    _key[0] = seed & 0xffffffff;
    for (var i = 1; i < _n; i++) {
      final prev = _key[i - 1];
      _key[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xffffffff;
    }
  }

  static const _n = 624, _m = 397;
  final _key = Uint32List(_n);
  var _pos = _n;
  var _hasGauss = false;
  var _gauss = 0.0;

  void _generate() {
    int mix(int a, int b) {
      final y = (a & 0x80000000) | (b & 0x7fffffff);
      return (y >> 1) ^ ((y & 1) != 0 ? 0x9908b0df : 0);
    }

    var i = 0;
    for (; i < _n - _m; i++) {
      _key[i] = _key[i + _m] ^ mix(_key[i], _key[i + 1]);
    }
    for (; i < _n - 1; i++) {
      _key[i] = _key[i + _m - _n] ^ mix(_key[i], _key[i + 1]);
    }
    _key[_n - 1] = _key[_m - 1] ^ mix(_key[_n - 1], _key[0]);
    _pos = 0;
  }

  int _nextUint32() {
    if (_pos == _n) _generate();
    var y = _key[_pos++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >> 18;
    return y & 0xffffffff;
  }

  double _nextDouble() {
    final a = _nextUint32() >> 5;
    final b = _nextUint32() >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
  }

  double nextGauss() {
    if (_hasGauss) {
      _hasGauss = false;
      return _gauss;
    }
    double x1, x2, r2;
    do {
      x1 = 2.0 * _nextDouble() - 1.0;
      x2 = 2.0 * _nextDouble() - 1.0;
      r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1.0 || r2 == 0.0);
    final f = math.sqrt(-2.0 * math.log(r2) / r2);
    _gauss = f * x1;
    _hasGauss = true;
    return f * x2;
  }

  /// Standard-normal samples as float32 (numpy's `.astype(np.float32)`).
  Float32List randn(int count) {
    final out = Float32List(count);
    for (var i = 0; i < count; i++) {
      out[i] = nextGauss();
    }
    return out;
  }
}
