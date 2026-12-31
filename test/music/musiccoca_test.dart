import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ai_litert/features/music/musiccoca/musiccoca.dart';
import 'package:ai_litert/features/music/musiccoca/numpy_random_state.dart';
import 'package:ai_litert/features/music/musiccoca/sentencepiece.dart';
import 'package:flutter_test/flutter_test.dart';

import '../tts/tts_test_utils.dart';

final _spmPath = modelFile('mrt2-small', 'musiccoca/spm.model');

void main() {
  group('NumpyRandomState', () {
    test('matches np.random.RandomState(0).randn', () {
      final r = NumpyRandomState(0).randn(768);
      const first = [
        1.764052345967664,
        0.4001572083672233,
        0.9787379841057392,
        2.240893199201458,
        1.8675579901499675,
        -0.977277879876411,
      ];
      for (var i = 0; i < first.length; i++) {
        expect(r[i], closeTo(first[i], 1e-6));
      }
      expect(r[767], closeTo(0.019279384513077216, 1e-7));
      expect(r.fold(0.0, (a, b) => a + b), closeTo(-52.07352856659912, 1e-3));
      expect(r[600], -1.550429344177246.toFloat32());
    });

    test('matches a second seed', () {
      final r = NumpyRandomState(12345).randn(5);
      const want = [
        -0.20470765948471295,
        0.47894333805754824,
        -0.5194387150567381,
        -0.55573030434749,
        1.9657805725027142,
      ];
      for (var i = 0; i < want.length; i++) {
        expect(r[i], closeTo(want[i], 1e-6));
      }
    });
  });

  group('SentencePiece', () {
    final skip = _spmPath == null ? 'spm.model not downloaded' : null;

    test('matches python sentencepiece on golden prompts', () {
      final spm = SentencePieceModel.fromFile(_spmPath!);
      final g = jsonDecode(
        File('test/goldens/music/musiccoca.json').readAsStringSync(),
      ) as Map<String, dynamic>;
      final prompts = (g['prompts'] as List).cast<String>();
      final ids = (g['ids'] as List).map((e) => (e as List).cast<int>());
      var i = 0;
      for (final want in ids) {
        final labels = spm.encodeAsIds(prompts[i].toLowerCase());
        final got = [
          1,
          ...labels.length > 127 ? labels.sublist(0, 127) : labels,
        ];
        expect(got, want, reason: 'prompt $i: ${prompts[i]}');
        i++;
      }
    }, skip: skip);

    test('normalization edge cases', () {
      final spm = SentencePieceModel.fromFile(_spmPath!);
      const cases = <String, List<int>>{
        '<0x41>': [288, 63, 771, 4126, 55, 52, 65],
        'a\u3000b': [260, 288, 638],
        'ﬁne ½ ① ｱｲｳ': [
          288, 5928, 288, 52, 229, 132, 135, 53, 288, 52, 288, //
          230, 133, 165, 230, 133, 167, 230, 133, 169,
        ],
        'tab\tx': [5538, 638, 7118],
        '\u00a0nbsp': [6534, 638, 8703],
        'x\u200by': [7118, 3332],
        '😀😀 emoji': [
          288, 243, 162, 155, 131, 243, 162, 155, 131, 1396, 14131, //
        ],
        'ａｂｃ  ': [260, 638, 1538],
      };
      cases.forEach((text, want) {
        expect(spm.encodeAsIds(text.toLowerCase()), want, reason: text);
      });
    }, skip: skip);

    test('empty and whitespace-only text yield no pieces', () {
      final spm = SentencePieceModel.fromFile(_spmPath!);
      expect(spm.encodeAsIds(''), isEmpty);
      expect(spm.encodeAsIds('   \t '), isEmpty);
    }, skip: skip);
  });

  group('blend math', () {
    test('l2Normalize leaves zero vectors unchanged', () {
      final z = Float32List(MusicCoca.embeddingDim);
      expect(MusicCoca.l2Normalize(z), z);
      final v = Float32List(MusicCoca.embeddingDim)..[0] = 3;
      v[1] = 4;
      final n = MusicCoca.l2Normalize(v);
      expect(n[0], closeTo(0.6, 1e-6));
      expect(n[1], closeTo(0.8, 1e-6));
    });

    test('blend normalizes weights by their sum', () {
      final a = Float32List(MusicCoca.embeddingDim)..[0] = 1;
      final b = Float32List(MusicCoca.embeddingDim)..[1] = 1;
      final m = MusicCoca.blend([a, b], [1, 3]);
      expect(m[0], closeTo(0.25, 1e-6));
      expect(m[1], closeTo(0.75, 1e-6));
      final scaled = MusicCoca.blend([a, b], [10, 30]);
      expect(scaled[0], closeTo(m[0], 1e-6));
      expect(
        math.sqrt(MusicCoca.l2Normalize(m).fold(0.0, (s, x) => s + x * x)),
        closeTo(1, 1e-6),
      );
    });
  });

  group('audio clips', () {
    test('short input loops to one 10 s clip', () {
      final pcm = Float32List.fromList([1, 2, 3]);
      final c = MusicCoca.clips(pcm);
      expect(c, hasLength(1));
      expect(c[0], hasLength(MusicCoca.clipSamples));
      expect(c[0].sublist(0, 7), [1, 2, 3, 1, 2, 3, 1]);
    });

    test('long input splits with a zero-padded tail', () {
      final pcm = Float32List(MusicCoca.clipSamples + 5)
        ..fillRange(0, MusicCoca.clipSamples + 5, 1);
      final c = MusicCoca.clips(pcm);
      expect(c, hasLength(2));
      expect(c[1].sublist(0, 6), [1, 1, 1, 1, 1, 0]);
    });

    test('exactly 10 s is one clip and empty is none', () {
      expect(MusicCoca.clips(Float32List(MusicCoca.clipSamples)), hasLength(1));
      expect(MusicCoca.clips(Float32List(0)), isEmpty);
    });
  });
}

extension on double {
  double toFloat32() => (Float32List(1)..[0] = this)[0];
}
