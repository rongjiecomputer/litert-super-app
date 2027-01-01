import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

/// Persistent store of MusicCoCa text embeddings (lowercased text to the
/// 768-d mapped, L2-normalized vector), so a prompt seen before never runs
/// the text encoder again, also across sessions.
///
/// Append-only: a header line with the model [fingerprint], then records of
/// `u16 key length, key (UTF-8), dim float32`. Appending is a few KB of
/// file I/O, cheap enough for the inference loop; a torn last record (crash
/// while writing) is ignored on load. A different fingerprint (other model
/// files or accelerator) discards the file.
class TextEmbeddingCache {
  TextEmbeddingCache(this.path, this.fingerprint, {this.dim = 768});

  final String path;
  final String fingerprint;
  final int dim;

  static const _magic = 'MCTE1';
  RandomAccessFile? _out;

  /// Reads the valid entries and opens the file for appending.
  Map<String, Float32List> open() {
    final entries = <String, Float32List>{};
    final file = File(path);
    var valid = false;
    if (file.existsSync()) {
      try {
        valid = _read(file.readAsBytesSync(), entries);
      } catch (_) {
        entries.clear();
      }
    }
    if (!valid) {
      entries.clear();
      file.parent.createSync(recursive: true);
      final tmp = File('$path.tmp')
        ..writeAsBytesSync(utf8.encode('$_magic $dim $fingerprint\n'));
      tmp.renameSync(path);
    }
    _out = file.openSync(mode: FileMode.append);
    return entries;
  }

  bool _read(Uint8List bytes, Map<String, Float32List> out) {
    final nl = bytes.indexOf(10);
    if (nl < 0) return false;
    final header = utf8.decode(bytes.sublist(0, nl), allowMalformed: true);
    if (header != '$_magic $dim $fingerprint') return false;
    final bd = ByteData.sublistView(bytes);
    var o = nl + 1;
    while (o + 2 <= bytes.length) {
      final kl = bd.getUint16(o, Endian.little);
      final end = o + 2 + kl + dim * 4;
      if (end > bytes.length) break;
      final key = utf8.decode(bytes.sublist(o + 2, o + 2 + kl));
      final v = Float32List(dim);
      final vo = o + 2 + kl;
      for (var i = 0; i < dim; i++) {
        v[i] = bd.getFloat32(vo + i * 4, Endian.little);
      }
      out[key] = v;
      o = end;
    }
    // Drop a torn tail so the next append starts on a record boundary.
    if (o < bytes.length) {
      File(path).writeAsBytesSync(bytes.sublist(0, o));
    }
    return true;
  }

  void add(String key, Float32List v) {
    final out = _out;
    if (out == null) return;
    final k = utf8.encode(key);
    final b = BytesBuilder(copy: false)
      ..add(
        (ByteData(
          2,
        )..setUint16(0, k.length, Endian.little)).buffer.asUint8List(),
      )
      ..add(k)
      ..add(v.buffer.asUint8List(v.offsetInBytes, dim * 4));
    try {
      out.writeFromSync(b.toBytes());
    } catch (_) {
      // A full disk only costs the cache.
    }
  }

  void close() {
    _out?.closeSync();
    _out = null;
  }
}
