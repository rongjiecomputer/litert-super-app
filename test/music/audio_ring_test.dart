import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ai_litert/features/music/audio/music_audio.dart';
import 'package:flutter_test/flutter_test.dart';

/// Planar 2 x [n] test frame: left counts up from [start], right is its
/// negative, so wrap-around and channel mix-ups are visible.
Float32List planar(int n, int start) {
  final f = Float32List(2 * n);
  for (var i = 0; i < n; i++) {
    f[i] = (start + i) / 100000;
    f[n + i] = -(start + i) / 100000;
  }
  return f;
}

void main() {
  late MusicAudio a;
  setUp(() {
    a = MusicAudio.create();
    // A single unity-gain, fully faded-in path for exact comparisons.
    a.paused = false;
    a.seti(MrtCtl.state, PlaybackPhase.playing.index);
  });
  tearDown(() => a.dispose());

  /// Runs enough silent blocks for the 10 ms gain smoothing to settle.
  void settle() {
    a.render(48000);
  }

  test('control layout matches the native one', () {
    expect(MrtCtl.used, 39);
  });

  test('write/read keeps order across wrap-around', () {
    a.virtualCapacity = 8192;
    settle();
    final base = a.geti(MrtCtl.underrunEvents);
    var written = 0, read = 0;
    final got = <double>[];
    // 20 x 1000 frames through an 8192-frame ring wraps it twice.
    for (var i = 0; i < 20; i++) {
      expect(a.write(planar(1000, written), frames: 1000), isTrue);
      written += 1000;
      final out = a.render(1000);
      for (var k = 0; k < 1000; k++) {
        got.add(out[2 * k]);
        expect(out[2 * k + 1], closeTo(-out[2 * k], 1e-9));
      }
      read += 1000;
    }
    expect(read, written);
    // Skip the first block (gain ramp-up from the envelope start).
    for (var i = 2000; i < got.length; i++) {
      expect(got[i], closeTo(i / 100000, 1e-5), reason: 'frame $i');
    }
    expect(a.geti(MrtCtl.underrunEvents), base);
  });

  test('virtual capacity limits writes; physical cap ignores it', () {
    a.virtualCapacity = 2048;
    expect(a.virtualCapacity, 2048);
    expect(a.write(planar(1920, 0)), isTrue);
    expect(a.free(), 128);
    expect(a.write(planar(1920, 1920)), isFalse, reason: 'all or nothing');
    expect(a.available, 1920);
    expect(a.write(planar(1920, 1920), physical: true), isTrue);
    expect(a.available, 3840);
    a.virtualCapacity = 100000;
    expect(a.virtualCapacity, MusicAudio.physicalCapacity);
  });

  test('underrun zero-fills and counts frames and events', () {
    a.virtualCapacity = 4096;
    settle();
    final before = a.geti(MrtCtl.underrunFrames);
    expect(a.write(planar(300, 0), frames: 300), isTrue);
    final out = a.render(1000);
    for (var i = 600; i < 2000; i++) {
      expect(out[i], 0, reason: 'sample $i');
    }
    expect(a.geti(MrtCtl.underrunEvents), greaterThanOrEqualTo(1));
    expect(a.geti(MrtCtl.underrunFrames) - before, 700);
    expect(a.available, 0);
  });

  test('silence before the session is playing is not a dropout', () {
    a.seti(MrtCtl.state, PlaybackPhase.priming.index);
    a.render(4800);
    expect(a.geti(MrtCtl.underrunEvents), 0);
    expect(a.geti(MrtCtl.underrunFrames), 0);
  });

  test('paused is silent, keeps the ring and counts no underrun', () {
    a.virtualCapacity = 8192;
    settle();
    final base = a.geti(MrtCtl.underrunEvents);
    for (var i = 0; i < 4; i++) {
      a.write(planar(1920, 0));
    }
    a.paused = true;
    a.render(5000); // the fade-out consumes what the 10 ms ramp needs
    final left = a.available;
    expect(left, greaterThan(0));
    expect(left, lessThan(4 * 1920));
    final out = a.render(480);
    expect(out.every((v) => v == 0), isTrue);
    expect(a.available, left, reason: 'faded-out pause leaves the ring');
    expect(a.geti(MrtCtl.underrunEvents), base);
    a.paused = false;
    final back = a.render(480);
    expect(back.any((v) => v != 0), isTrue);
  });

  test('volume is smoothed over about 10 ms', () {
    a.virtualCapacity = 8192;
    settle();
    final ones = Float32List(2 * 1000)..fillRange(0, 2000, 1);
    // Full-scale constant signal; planar layout so left == right == 1.
    expect(a.write(ones, frames: 1000), isTrue);
    a.volumeDb = -20;
    final out = a.render(1000);
    expect(out[0], greaterThan(0.9), reason: 'starts from the old gain');
    // After 10 time constants (100 ms) it is at the target; here 20 ms.
    expect(out[2 * 960], closeTo(0.1 + 0.9 * math.exp(-2), 0.02));
    a.volumeDb = -60;
    a.write(ones, frames: 1000);
    a.render(4800);
    a.write(ones, frames: 1000);
    expect(a.render(1000).every((v) => v.abs() < 1e-3), isTrue);
  });

  test('reset envelope fades in over ~one frame', () {
    a.virtualCapacity = 8192;
    settle();
    a.restartFadeIn();
    final ones = Float32List(2 * 1920)..fillRange(0, 3840, 1);
    a.write(ones);
    final out = a.render(1920);
    expect(out[0], lessThan(0.01));
    expect(out[2 * 480], inInclusiveRange(0.5, 0.8));
    expect(out[2 * 1919], greaterThan(0.97));
  });

  test('flush discards queued frames but keeps later writes', () {
    a.virtualCapacity = 8192;
    settle();
    a.write(planar(1920, 0));
    a.flush();
    a.write(planar(500, 7000), frames: 500, physical: true);
    final out = a.render(500);
    expect(out[0], closeTo(7000 / 100000, 1e-4));
    expect(a.available, 0);
  });

  test('priming mutes without draining or counting underruns', () {
    a.virtualCapacity = 8192;
    settle();
    a.seti(MrtCtl.priming, 1);
    a.render(4800);
    final base = a.geti(MrtCtl.underrunEvents);
    a.write(planar(1920, 0));
    final out = a.render(480);
    expect(out.every((v) => v == 0), isTrue);
    expect(a.available, 1920);
    expect(a.geti(MrtCtl.underrunEvents), base);
  });

  test('peak meters follow the output', () {
    a.virtualCapacity = 8192;
    settle();
    final half = Float32List(2 * 480)..fillRange(0, 960, 0.5);
    a.write(half, frames: 480);
    a.render(480);
    expect(a.getf(MrtCtl.peakL), closeTo(0.5, 0.01));
    expect(a.getf(MrtCtl.peakR), closeTo(0.5, 0.01));
  });

  test('note queue is FIFO and bounded', () {
    expect(a.popNote(), isNull);
    for (var i = 0; i < 512; i++) {
      expect(a.pushNote(NoteEvent.on | (i & 127)), isTrue);
    }
    expect(a.pushNote(NoteEvent.off), isFalse);
    for (var i = 0; i < 512; i++) {
      expect(a.popNote(), NoteEvent.on | (i & 127));
    }
    expect(a.popNote(), isNull);
  });

  test('settings and floats round-trip through the cells', () {
    a.setWeights([0.25, 0.5]);
    expect(a.weight(1), 0.5);
    expect(a.weight(5), 0);
    a.setSeed(0xFFFFFFFF);
    expect(a.seed, 0xFFFFFFFF);
    final s = a.readSettings();
    expect(s.topK, 100);
    expect(s.cfgNotes, 5.0);
  });

  test('another view of the same address shares the state', () {
    final b = MusicAudio.attach(a.address);
    addTearDown(b.dispose);
    a.volumeDb = -12;
    expect(b.volumeDb, -12);
    b.write(planar(100, 0), frames: 100);
    expect(a.available, 100);
  });
}
