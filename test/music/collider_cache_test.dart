import 'dart:io';
import 'dart:typed_data';

import 'package:ai_litert/features/music/musiccoca/text_embedding_cache.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;

Float32List vec(double seed) =>
    Float32List.fromList([for (var i = 0; i < 768; i++) seed + i / 1000]);

void main() {
  late Directory dir;
  late String path;
  setUp(() {
    dir = Directory.systemTemp.createTempSync('te_cache');
    path = p.join(dir.path, 'sub', 'c.bin');
  });
  tearDown(() => dir.deleteSync(recursive: true));

  test('entries survive a reopen, including non-ASCII keys', () {
    final a = TextEmbeddingCache(path, 'fp1');
    expect(a.open(), isEmpty);
    a
      ..add('jazz piano trio', vec(1))
      ..add('日本の琴', vec(2))
      ..close();
    final b = TextEmbeddingCache(path, 'fp1');
    final m = b.open();
    expect(m.keys, ['jazz piano trio', '日本の琴']);
    expect(m['日本の琴'], vec(2));
    b
      ..add('third', vec(3))
      ..close();
    final c = TextEmbeddingCache(path, 'fp1');
    expect(c.open(), hasLength(3));
    c.close();
  });

  test('a different fingerprint discards the file', () {
    final a = TextEmbeddingCache(path, 'fp1')..open();
    a
      ..add('x', vec(1))
      ..close();
    final b = TextEmbeddingCache(path, 'fp2');
    expect(b.open(), isEmpty);
    b
      ..add('y', vec(2))
      ..close();
    final c = TextEmbeddingCache(path, 'fp2');
    expect(c.open().keys, ['y']);
    c.close();
  });

  test('a torn last record is dropped and appending continues cleanly', () {
    final a = TextEmbeddingCache(path, 'fp')..open();
    a
      ..add('one', vec(1))
      ..add('two', vec(2))
      ..close();
    final bytes = File(path).readAsBytesSync();
    File(path).writeAsBytesSync(bytes.sublist(0, bytes.length - 100));
    final b = TextEmbeddingCache(path, 'fp');
    expect(b.open().keys, ['one']);
    b
      ..add('three', vec(3))
      ..close();
    final c = TextEmbeddingCache(path, 'fp');
    expect(c.open().keys, ['one', 'three']);
    c.close();
  });

  test('garbage files are replaced', () {
    Directory(p.dirname(path)).createSync(recursive: true);
    File(path).writeAsBytesSync([1, 2, 3, 4]);
    final a = TextEmbeddingCache(path, 'fp');
    expect(a.open(), isEmpty);
    a.close();
  });
}
