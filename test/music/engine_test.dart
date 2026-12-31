import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:ai_litert/features/music/engine/conditioning.dart';
import 'package:ai_litert/features/music/engine/sampler.dart';
import 'package:ai_litert/features/music/engine/wav_writer.dart';
import 'package:flutter_test/flutter_test.dart';

List<dynamic> _golden(String name) =>
    jsonDecode(File('test/goldens/music/$name').readAsStringSync())
        as List<dynamic>;

void main() {
  group('conditioning', () {
    for (final c in _golden('engine_cond.json')) {
      test(c['name'] as String, () {
        final tracker = NoteTracker();
        final settings = MrtSettings(
          onsetMode: OnsetMode.values[c['onset_mode'] as int],
          unmaskWidth: c['unmask_width'] as int,
          drumless: c['drumless'] as bool,
        );
        final mc = Int32List.fromList((c['musiccoca'] as List).cast<int>());
        final cond = Int32List(mrtCondLength);
        final script = c['script'] as List;
        final want = c['cond'] as List;
        for (var f = 0; f < script.length; f++) {
          for (final p in (script[f]['on'] as List).cast<int>()) {
            tracker.noteOn(p);
          }
          for (final p in (script[f]['off'] as List).cast<int>()) {
            tracker.noteOff(p);
          }
          populateCondition(
            cond,
            musicCoca: mc,
            evaluate: tracker.evaluateAndUpdate,
            settings: settings,
          );
          expect(cond.toList(), (want[f] as List).cast<int>(), reason: 'f$f');
        }
      });
    }

    test('musiccoca tail is masked, head offset by reserved ids', () {
      final cond = Int32List(mrtCondLength);
      populateCondition(
        cond,
        musicCoca: Int32List.fromList(List.generate(12, (i) => i)),
        evaluate: (_) => NoteState.idle,
        settings: const MrtSettings(),
      );
      expect(cond.sublist(0, 6), [7, 8, 9, 10, 11, 12]);
      expect(cond.sublist(6, 12), List.filled(6, mrtMaskId));
    });
  });

  group('sampler', () {
    final scratch = Float32List(mrtCodebook);
    for (final c in _golden('engine_sampler.json')) {
      final t = c['temperature'];
      final k = c['top_k'];
      test('matches numpy reference (T=$t, k=$k)', () {
        final logits = Float32List.fromList(
          (c['logits'] as List).cast<num>().map((e) => e.toDouble()).toList(),
        );
        final g = Float32List.fromList(
          (c['gumbel'] as List).cast<num>().map((e) => e.toDouble()).toList(),
        );
        expect(
          sampleLevel(logits, g, 0, (t as num).toDouble(), k as int, scratch),
          c['index'],
        );
        if (k == 1) expect(c['index'], c['argmax']);
      });
    }

    test('seeded noise is deterministic and Gumbel distributed', () {
      final a = Float32List(12288), b = Float32List(12288);
      SeededRng(42).fillGumbel(a);
      SeededRng(42).fillGumbel(b);
      expect(a, b);
      SeededRng(43).fillGumbel(b);
      expect(a, isNot(b));
      final mean = a.fold(0.0, (s, v) => s + v) / a.length;
      expect(mean, closeTo(0.5772, 0.05)); // Euler-Mascheroni
      expect(a.every((v) => v.isFinite), isTrue);
    });

    test('top-k 1 is argmax regardless of noise', () {
      final rng = SeededRng(1);
      final logits = Float32List(1024), g = Float32List(1024);
      for (var trial = 0; trial < 20; trial++) {
        for (var i = 0; i < 1024; i++) {
          logits[i] = (rng.nextDouble() - 0.5) * 20;
        }
        rng.fillGumbel(g);
        var best = 0;
        for (var i = 1; i < 1024; i++) {
          if (logits[i] > logits[best]) best = i;
        }
        expect(sampleLevel(logits, g, 0, 3.0, 1, scratch), best);
      }
    });
  });

  test('WAV writer produces a valid 16-bit stereo header', () {
    final path = '${Directory.systemTemp.path}/engine_test.wav';
    final w = StereoWavWriter(path)..add(Float32List.fromList([0, 1, -1, 0.5]));
    w.close();
    final b = File(path).readAsBytesSync();
    final bd = ByteData.sublistView(b);
    expect(String.fromCharCodes(b.sublist(0, 4)), 'RIFF');
    expect(bd.getUint32(24, Endian.little), 48000);
    expect(bd.getUint16(22, Endian.little), 2);
    expect(bd.getUint32(40, Endian.little), 8);
    expect(bd.getInt16(46, Endian.little), 32767);
    File(path).deleteSync();
  });
}
