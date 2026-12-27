import 'dart:typed_data';

import 'package:ai_litert/features/tts/engines/codec_encoder.dart';
import 'package:ai_litert/features/tts/engines/qwen3_icl.dart';
import 'package:flutter_test/flutter_test.dart';

Float32List v(double x) => Float32List.fromList([x, x * 10]);

void main() {
  final pad = v(0.5);

  test('text longer than codec: leftover text trails the decode steps', () {
    final text = [for (var i = 1; i <= 5; i++) v(i.toDouble())];
    final codec = [v(100), v(200), v(300)];
    final (rows, trailing) = combineIcl(text, codec, pad);
    expect(rows.map((r) => r[0]), [101, 202, 303]);
    expect(rows.map((r) => r[1]), [1010, 2020, 3030]);
    expect(trailing.map((r) => r[0]), [4, 5]);
  });

  test('text shorter than codec: padded with tts_pad, trailing is one pad', () {
    final text = [v(1), v(2)];
    final codec = [v(100), v(200), v(300), v(400)];
    final (rows, trailing) = combineIcl(text, codec, pad);
    expect(rows.map((r) => r[0]), [101, 202, 300.5, 400.5]);
    expect(trailing, hasLength(1));
    expect(trailing.single[0], 0.5);
  });

  test('equal lengths leave only a tts_pad trailing row', () {
    final (rows, trailing) = combineIcl([v(1), v(2)], [v(10), v(20)], pad);
    expect(rows.map((r) => r[0]), [11, 22]);
    expect(trailing.single[0], 0.5);
  });

  test('IclReference frame count', () {
    final ref = IclReference('hi', Int32List(16 * 7));
    expect(ref.frames, 7);
  });

  test('CodecEncoder buckets and frame counts', () {
    const buckets = [96000, 192000];
    expect(CodecEncoder.pickBucket(buckets, 50000), 96000);
    expect(CodecEncoder.pickBucket(buckets, 96000), 96000);
    expect(CodecEncoder.pickBucket(buckets, 96001), 192000);
    expect(CodecEncoder.pickBucket(buckets, 192001), isNull);
    expect(CodecEncoder.frameCount(1920), 1);
    expect(CodecEncoder.frameCount(1921), 2);
    expect(CodecEncoder.frameCount(96000), 50);
  });

  test('IclReference sidecar round trip and rejection of bad data', () {
    final codes = Int32List.fromList(List.generate(32, (i) => i * 3));
    final back = IclReference.tryParse(
      IclReference(' hello ', codes).toJson(),
    )!;
    expect(back.text, 'hello');
    expect(back.codes, codes);
    expect(back.language, isNull);
    final ja = IclReference.tryParse(
      IclReference('こんにちは', codes, language: 'japanese').toJson(),
    )!;
    expect(ja.language, 'japanese');
    expect(IclReference.tryParse('not json'), isNull);
    expect(IclReference.tryParse('{"text":"a","codes":[1,2,3]}'), isNull);
    expect(IclReference.tryParse('{"text":" ","codes":[]}'), isNull);
  });
}
