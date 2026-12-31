import 'dart:io';
import 'dart:typed_data';

/// Streams interleaved stereo float samples into a RIFF/WAVE file, patching
/// the sizes on [close]. 16-bit PCM by default, or 32-bit float.
class StereoWavWriter {
  StereoWavWriter(String path, {this.sampleRate = 48000, this.float32 = false})
    : _file = File(path).openSync(mode: FileMode.write) {
    _file.writeFromSync(Uint8List(44));
  }

  final int sampleRate;
  final bool float32;
  final RandomAccessFile _file;
  var _bytes = 0;
  var _closed = false;

  int get frames => _bytes ~/ (float32 ? 8 : 4);

  /// [interleaved] is L R L R ...
  void add(Float32List interleaved) {
    if (float32) {
      final b = interleaved.buffer.asUint8List(
        interleaved.offsetInBytes,
        interleaved.lengthInBytes,
      );
      _file.writeFromSync(b);
      _bytes += b.length;
      return;
    }
    final out = Uint8List(interleaved.length * 2);
    final bd = ByteData.sublistView(out);
    for (var i = 0; i < interleaved.length; i++) {
      final v = (interleaved[i].clamp(-1.0, 1.0) * 32767).round();
      bd.setInt16(i * 2, v, Endian.little);
    }
    _file.writeFromSync(out);
    _bytes += out.length;
  }

  void close() {
    if (_closed) return;
    _closed = true;
    final h = ByteData(44);
    void tag(int o, String s) {
      for (var i = 0; i < 4; i++) {
        h.setUint8(o + i, s.codeUnitAt(i));
      }
    }

    final bits = float32 ? 32 : 16;
    tag(0, 'RIFF');
    h.setUint32(4, 36 + _bytes, Endian.little);
    tag(8, 'WAVE');
    tag(12, 'fmt ');
    h.setUint32(16, 16, Endian.little);
    h.setUint16(20, float32 ? 3 : 1, Endian.little);
    h.setUint16(22, 2, Endian.little);
    h.setUint32(24, sampleRate, Endian.little);
    h.setUint32(28, sampleRate * 2 * bits ~/ 8, Endian.little);
    h.setUint16(32, 2 * bits ~/ 8, Endian.little);
    h.setUint16(34, bits, Endian.little);
    tag(36, 'data');
    h.setUint32(40, _bytes, Endian.little);
    _file
      ..setPositionSync(0)
      ..writeFromSync(h.buffer.asUint8List())
      ..closeSync();
  }
}
