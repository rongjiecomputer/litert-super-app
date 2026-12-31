import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

/// Pure-Dart SentencePiece unigram encoder for `spm.model` files, matching
/// the C++/Python `sentencepiece` implementation (nmt_nfkc normalization via
/// the precompiled darts-clone charsmap, Viterbi segmentation, byte
/// fallback). Only what MusicCoCa's tokenizer needs: [encodeAsIds].
class SentencePieceModel {
  SentencePieceModel._(
    this._ids,
    this._scores,
    this._maxLen,
    this._unkId,
    this._byteIds,
    this._minScore,
    this._trie,
    this._pool,
    this._addDummyPrefix,
    this._removeExtraWhitespaces,
    this._escapeWhitespaces,
  );

  /// Normal pieces only: control, unknown and byte pieces are never matched
  /// against text.
  final Map<String, int> _ids;
  final Float32List _scores;
  final int _maxLen;
  final int _unkId;
  final List<int> _byteIds; // 256 entries, or empty without byte fallback
  final double _minScore;
  final Uint32List _trie;
  final Uint8List _pool;
  final bool _addDummyPrefix, _removeExtraWhitespaces, _escapeWhitespaces;

  static const _unkPenalty = 10.0;
  static const _space = '\u2581';

  static SentencePieceModel fromFile(String path) =>
      parse(File(path).readAsBytesSync());

  static SentencePieceModel parse(Uint8List bytes) {
    final ids = <String, int>{};
    final scoreList = <double>[];
    final byteIds = List<int>.filled(256, -1);
    var unkId = 0, index = 0, maxLen = 1;
    var minScore = double.infinity;
    var addDummy = true, removeExtra = true, escape = true;
    Uint8List charsmap = Uint8List(0);

    for (final f in _fields(bytes)) {
      if (f.number == 1 && f.bytes != null) {
        String? piece;
        var score = 0.0;
        var type = 1;
        for (final g in _fields(f.bytes!)) {
          switch (g.number) {
            case 1:
              piece = utf8.decode(g.bytes!);
            case 2:
              score = g.float!;
            case 3:
              type = g.varint!;
          }
        }
        scoreList.add(score);
        if (type == 1) {
          ids[piece!] = index;
          if (score < minScore) minScore = score;
          final n = piece.runes.length;
          if (n > maxLen) maxLen = n;
        } else if (type == 2) {
          unkId = index;
        } else if (type == 6) {
          final m = RegExp(r'^<0x([0-9A-Fa-f]{2})>$').firstMatch(piece!);
          if (m != null) byteIds[int.parse(m[1]!, radix: 16)] = index;
        }
        index++;
      } else if (f.number == 3 && f.bytes != null) {
        for (final g in _fields(f.bytes!)) {
          switch (g.number) {
            case 2:
              charsmap = g.bytes!;
            case 3:
              addDummy = g.varint != 0;
            case 4:
              removeExtra = g.varint != 0;
            case 5:
              escape = g.varint != 0;
          }
        }
      }
    }

    Uint32List trie = Uint32List(0);
    Uint8List pool = Uint8List(0);
    if (charsmap.length >= 4) {
      final bd = ByteData.sublistView(charsmap);
      final trieBytes = bd.getUint32(0, Endian.little);
      // Copy: the proto bytes are not 4-aligned inside the file buffer.
      trie = Uint32List.fromList(
        Uint8List.fromList(charsmap.sublist(4, 4 + trieBytes)).buffer
            .asUint32List(),
      );
      pool = Uint8List.fromList(charsmap.sublist(4 + trieBytes));
    }
    return SentencePieceModel._(
      ids,
      Float32List.fromList(scoreList),
      maxLen,
      unkId,
      byteIds.contains(-1) ? const [] : byteIds,
      minScore,
      trie,
      pool,
      addDummy,
      removeExtra,
      escape,
    );
  }

  /// Equivalent of `SentencePieceProcessor.EncodeAsIds`.
  List<int> encodeAsIds(String text) {
    final norm = _normalize(text);
    if (norm.isEmpty) return const [];
    return _viterbi(norm.runes.toList());
  }

  // ---- normalization -----------------------------------------------------

  /// Longest charsmap rule matching the start of [input] at [pos]; returns
  /// the replacement bytes and consumed length, or the first UTF-8 char.
  (List<int>, int) _normalizePrefix(Uint8List input, int pos) {
    var bestLen = 0, bestValue = 0;
    if (_trie.isNotEmpty) {
      var node = 0;
      var unit = _trie[node];
      node ^= _offset(unit);
      for (var i = pos; i < input.length; i++) {
        final k = input[i];
        if (k == 0) break;
        node ^= k;
        unit = _trie[node];
        if (_label(unit) != k) break;
        node ^= _offset(unit);
        if ((unit >> 8) & 1 == 1) {
          final len = i - pos + 1;
          if (len > bestLen) {
            bestLen = len;
            bestValue = _trie[node] & 0x7fffffff;
          }
        }
      }
    }
    if (bestLen > 0) {
      var end = bestValue;
      while (_pool[end] != 0) {
        end++;
      }
      return (Uint8List.sublistView(_pool, bestValue, end), bestLen);
    }
    final n = _charLen(input, pos);
    return (Uint8List.sublistView(input, pos, pos + n), n);
  }

  static int _offset(int unit) => (unit >> 10) << ((unit & (1 << 9)) >> 6);
  static int _label(int unit) => unit & ((1 << 31) | 0xff);

  /// Length of the UTF-8 sequence at [pos] (input comes from Dart strings,
  /// so it is always well-formed).
  static int _charLen(Uint8List b, int pos) {
    final c = b[pos];
    final n = c < 0x80
        ? 1
        : c < 0xe0
        ? 2
        : c < 0xf0
        ? 3
        : 4;
    return pos + n > b.length ? b.length - pos : n;
  }

  String _normalize(String text) {
    final input = Uint8List.fromList(utf8.encode(text));
    var pos = 0;
    const sp = 0x20;
    if (_removeExtraWhitespaces) {
      while (pos < input.length) {
        final (rep, n) = _normalizePrefix(input, pos);
        if (!(rep.length == 1 && rep[0] == sp)) break;
        pos += n;
      }
    }
    if (pos >= input.length) return '';
    final out = BytesBuilder();
    void addSpace() {
      if (_escapeWhitespaces) {
        out.add(utf8.encode(_space));
      } else {
        out.addByte(sp);
      }
    }

    if (_addDummyPrefix) addSpace();
    var prevSpace = _removeExtraWhitespaces;
    while (pos < input.length) {
      final (rep, n) = _normalizePrefix(input, pos);
      var start = 0;
      while (prevSpace && start < rep.length && rep[start] == sp) {
        start++;
      }
      if (start < rep.length) {
        for (var i = start; i < rep.length; i++) {
          if (_escapeWhitespaces && rep[i] == sp) {
            out.add(utf8.encode(_space));
          } else {
            out.addByte(rep[i]);
          }
        }
        prevSpace = rep.last == sp;
      }
      pos += n;
    }
    var s = utf8.decode(out.toBytes(), allowMalformed: true);
    if (_removeExtraWhitespaces) {
      final trail = _escapeWhitespaces ? _space : ' ';
      while (s.endsWith(trail)) {
        s = s.substring(0, s.length - trail.length);
      }
    }
    return s;
  }

  // ---- unigram Viterbi ---------------------------------------------------

  static final _f32 = Float32List(1);
  static double _f(double v) => _f32[0] = v;

  List<int> _viterbi(List<int> runes) {
    final n = runes.length;
    // Nodes ending at each position in insertion order (begin ascending,
    // then length ascending): ties resolve to the first inserted like the
    // reference.
    final endNodes = List.generate(n + 1, (_) => <_Node>[]);
    final beginNodes = List.generate(n + 1, (_) => <_Node>[]);
    for (var b = 0; b < n; b++) {
      var hasSingle = false;
      final maxL = n - b < _maxLen ? n - b : _maxLen;
      final sb = StringBuffer();
      for (var l = 1; l <= maxL; l++) {
        sb.writeCharCode(runes[b + l - 1]);
        final id = _ids[sb.toString()];
        if (id == null) continue;
        if (l == 1) hasSingle = true;
        final node = _Node(b, l, id, _scores[id]);
        beginNodes[b].add(node);
        endNodes[b + l].add(node);
      }
      if (!hasSingle) {
        final node = _Node(b, 1, _unkId, _f(_minScore - _unkPenalty));
        beginNodes[b].add(node);
        endNodes[b + 1].add(node);
      }
    }
    for (var pos = 0; pos < n; pos++) {
      for (final r in beginNodes[pos]) {
        _relax(r, endNodes[pos]);
      }
    }
    // Final transition to the virtual end-of-sentence node.
    _Node? last;
    var best = double.negativeInfinity;
    for (final l in endNodes[n]) {
      if (l.backtrace > best) {
        best = l.backtrace;
        last = l;
      }
    }
    final path = <_Node>[];
    for (var node = last; node != null; node = node.prev) {
      path.add(node);
    }
    final ids = <int>[];
    for (final node in path.reversed) {
      if (node.id == _unkId && _byteIds.isNotEmpty) {
        final piece = String.fromCharCodes(
          runes.sublist(node.begin, node.begin + node.len),
        );
        for (final b in utf8.encode(piece)) {
          ids.add(_byteIds[b]);
        }
      } else {
        ids.add(node.id);
      }
    }
    return ids;
  }

  static void _relax(_Node r, List<_Node> leftNodes) {
    _Node? bestPrev;
    var bestScore = double.negativeInfinity;
    if (r.begin == 0) {
      r.backtrace = _f(r.score);
      return;
    }
    for (final l in leftNodes) {
      final cand = _f(r.score + l.backtrace);
      if (bestPrev == null || cand > bestScore) {
        bestScore = cand;
        bestPrev = l;
      }
    }
    r.prev = bestPrev;
    r.backtrace = bestScore;
  }
}

class _Node {
  _Node(this.begin, this.len, this.id, this.score);
  final int begin, len, id;
  final double score;
  double backtrace = 0;
  _Node? prev;
}

class _Field {
  _Field(this.number);
  final int number;
  Uint8List? bytes;
  int? varint;
  double? float;
}

/// Minimal protobuf wire-format reader.
Iterable<_Field> _fields(Uint8List b) sync* {
  var i = 0;
  int varint() {
    var v = 0, shift = 0;
    while (true) {
      final c = b[i++];
      v |= (c & 0x7f) << shift;
      if (c & 0x80 == 0) return v;
      shift += 7;
    }
  }

  while (i < b.length) {
    final key = varint();
    final f = _Field(key >> 3);
    switch (key & 7) {
      case 0:
        f.varint = varint();
      case 1:
        i += 8;
      case 2:
        final len = varint();
        f.bytes = Uint8List.sublistView(b, i, i + len);
        i += len;
      case 5:
        f.float = ByteData.sublistView(
          b,
          i,
          i + 4,
        ).getFloat32(0, Endian.little);
        i += 4;
      default:
        throw FormatException('Unsupported protobuf wire type ${key & 7}');
    }
    yield f;
  }
}
