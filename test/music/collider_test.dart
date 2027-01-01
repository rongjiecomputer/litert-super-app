import 'dart:async';
import 'dart:math' as math;
import 'dart:ui';

import 'package:ai_litert/features/music/collider/collider_controller.dart';
import 'package:ai_litert/features/music/collider/collider_math.dart';
import 'package:ai_litert/features/music/collider/collider_storage.dart';
import 'package:ai_litert/features/music/collider/timing_indicator.dart';
import 'package:ai_litert/features/music/audio/play_music_task.dart';
import 'package:ai_litert/features/music/engine/conditioning.dart';
import 'package:ai_litert/features/music/music_playback_controller.dart';
import 'package:ai_litert/features/music/musiccoca/musiccoca.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

/// Records what the Collider sends; everything else is unused by it.
class FakeMusic implements MusicPlaybackController {
  final sent = <List<PromptSlot>>[];
  var generation = 0;
  var loaded = false;
  var _sig = '';
  MrtSettings? lastSettings;
  int? seed, buffer;
  double? volume;
  final events = StreamController<Object>.broadcast();
  @override
  final state = ValueNotifier(MusicSessionState.unloaded);
  @override
  final metrics = ValueNotifier(MusicMetrics.idle);

  @override
  Stream<Object> get promptEvents => events.stream;
  @override
  int get promptGeneration => generation;
  @override
  bool get isLoaded => loaded;

  @override
  void setPrompts(List<PromptSlot> slots, {bool resetAfter = false}) {
    sent.add(slots);
    final sig = [for (final s in slots) s.audioKey ?? s.text].join('|');
    if (sig != _sig) generation++;
    _sig = sig;
  }

  @override
  void setSettings(MrtSettings s) => lastSettings = s;
  @override
  void setSeed(int s) => seed = s;
  @override
  void setBufferSize(int s) => buffer = s;
  @override
  void setVolumeDb(double v) => volume = v;

  @override
  dynamic noSuchMethod(Invocation i) => super.noSuchMethod(i);
}

ColliderController make(
  FakeMusic m, {
  ColliderStorage? storage,
  AudioPromptDecoder? decoder,
  Duration interval = const Duration(milliseconds: 100),
}) => ColliderController(
  music: m,
  storage: storage ?? MemoryColliderStorage(),
  decodeAudio: decoder ?? (_) async => Float32List(16000),
  random: math.Random(1),
  sendInterval: interval,
);

void main() {
  group('weights', () {
    test('equal distances share equally', () {
      final w = calculateWeights(Offset.zero, const [
        Offset(10, 0),
        Offset(0, 10),
        Offset(-10, 0),
      ]);
      expect(w.reduce((a, b) => a + b), closeTo(1, 1e-12));
      for (final x in w) {
        expect(x, closeTo(1 / 3, 1e-12));
      }
    });

    test('inverse square: twice as far is four times less', () {
      final w = calculateWeights(Offset.zero, const [
        Offset(100, 0),
        Offset(0, 200),
      ]);
      expect(w[0] / w[1], closeTo(4, 1e-9));
      expect(w[0] + w[1], closeTo(1, 1e-12));
    });

    test('a prompt within 1 px takes everything', () {
      final w = calculateWeights(const Offset(5, 5), const [
        Offset(5.5, 5),
        Offset(50, 50),
      ]);
      expect(w, [1.0, 0.0]);
    });

    test('no prompts', () {
      expect(calculateWeights(Offset.zero, const []), isEmpty);
    });
  });

  group('slots', () {
    test('audio prompts keep their slot, text fills the rest', () {
      final s = assignEngineSlots([
        (isAudio: false, audioSlot: null),
        (isAudio: true, audioSlot: 0),
        (isAudio: false, audioSlot: null),
        (isAudio: true, audioSlot: 2),
        (isAudio: false, audioSlot: null),
      ]);
      expect(s, [1, 0, 3, 2, 4]);
    });

    test('free audio slot skips used ones', () {
      expect(findFreeAudioSlot([0, 1, null, 3]), 2);
      expect(findFreeAudioSlot([0, 1, 2, 3, 4, 5]), -1);
    });

    test('text prompts never exceed six slots', () {
      final s = assignEngineSlots([
        for (var i = 0; i < 8; i++) (isAudio: false, audioSlot: null),
      ]);
      expect(s.where((x) => x == -1), hasLength(2));
    });
  });

  group('throttle', () {
    test('leading and trailing, at most one call per interval', () async {
      var calls = 0;
      final t = Throttle(const Duration(milliseconds: 80), () => calls++);
      t.request();
      expect(calls, 1);
      t.request();
      t.request();
      expect(calls, 1);
      expect(t.pending, isTrue);
      await Future<void>.delayed(const Duration(milliseconds: 200));
      expect(calls, 2);
      expect(t.pending, isFalse);
      t.request();
      expect(calls, 3);
      t.cancel();
    });
  });

  group('physics', () {
    const bounds = Rect.fromLTWH(0, 0, 400, 300);

    test('bounces off the right wall', () {
      final b = Ball(370, 150, promptRadius)..launch(500, 0);
      advanceBall(b, 0.05, 1, bounds);
      expect(b.vx, lessThan(0));
      expect(b.x, lessThanOrEqualTo(bounds.right - promptRadius));
    });

    test('bounces off the top wall', () {
      final b = Ball(200, 25, promptRadius)..launch(0, -600);
      advanceBall(b, 0.05, 1, bounds);
      expect(b.vy, greaterThan(0));
      expect(b.y, greaterThanOrEqualTo(promptRadius));
    });

    test('launch boost decays to the global speed', () {
      final b = Ball(200, 150, promptRadius)..launch(100, 0);
      for (var i = 0; i < 100; i++) {
        advanceBall(b, 0.016, 0.2, bounds);
        b.x = 200;
      }
      expect(b.boost, closeTo(0.2, 0.01));
    });

    test('speed is capped', () {
      final b = Ball(200, 150, promptRadius)..launch(9000, 0);
      advanceBall(b, 0.001, 1, bounds);
      expect(b.vx, closeTo(maxThrowSpeed, 1e-6));
    });

    test('elastic collision conserves momentum and energy', () {
      final a = Ball(100, 100, promptRadius)..launch(300, 40);
      final b = Ball(130, 100, promptRadius)..launch(-100, -20);
      final px = a.vx + b.vx, py = a.vy + b.vy;
      final e = a.vx * a.vx + a.vy * a.vy + b.vx * b.vx + b.vy * b.vy;
      resolveCollisions([a, b], null, 1);
      expect(a.vx + b.vx, closeTo(px, 1e-9));
      expect(a.vy + b.vy, closeTo(py, 1e-9));
      expect(
        a.vx * a.vx + a.vy * a.vy + b.vx * b.vx + b.vy * b.vy,
        closeTo(e, 1e-6),
      );
      expect(
        (a.pos - b.pos).distance,
        greaterThanOrEqualTo(2 * promptRadius - 1e-9),
      );
    });

    test('a hit stationary ball starts moving', () {
      final a = Ball(100, 100, promptRadius)..launch(300, 0);
      final b = Ball(130, 100, promptRadius);
      resolveCollisions([a, b], null, 0.3);
      expect(b.moving, isTrue);
      expect(b.vx, greaterThan(0));
      expect(b.boost, 0.3);
    });

    test('a dragged ball is not moved', () {
      final a = Ball(100, 100, promptRadius)..launch(300, 0);
      final d = Ball(130, 100, promptRadius);
      resolveCollisions([a, d], d, 1);
      expect(d.x, 130);
      expect(d.moving, isFalse);
      expect(a.vx, lessThanOrEqualTo(0));
    });

    test('throw velocity from fresh samples only', () {
      const ms = Duration(milliseconds: 1);
      final s = [
        const DragSample(Offset(0, 0), Duration.zero),
        DragSample(const Offset(10, 0), ms * 10),
        DragSample(const Offset(20, 0), ms * 20),
      ];
      final v = throwVelocity(s, ms * 30)!;
      expect(v.dx, closeTo(1000, 1e-6));
      expect(throwVelocity(s, ms * 100), isNull);
      expect(
        throwVelocity([
          const DragSample(Offset(0, 0), Duration.zero),
          DragSample(const Offset(1, 0), ms * 10),
          DragSample(const Offset(2, 0), ms * 20),
        ], ms * 25),
        isNull,
      );
    });

    test('slider curve is quadratic', () {
      expect(sliderToSpeed(0), 0);
      expect(sliderToSpeed(1), defaultPhysicsSpeed);
      expect(sliderToSpeed(0.5), closeTo(defaultPhysicsSpeed / 4, 1e-12));
    });
  });

  group('controller', () {
    const size = Size(800, 600);

    test('starts with three prompts around a centered listener', () {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      expect(c.prompts, hasLength(3));
      expect(c.listener.pos.dx, closeTo(400, 1e-9));
      final w = c.weights;
      for (final x in w) {
        expect(x, closeTo(1 / 3, 1e-9));
      }
      expect(m.sent.last.where((s) => !s.isEmpty), hasLength(3));
      expect(m.seed, 0);
      expect(m.buffer, 8192);
      expect(m.lastSettings!.cfgStyle, 5.0);
      expect(m.lastSettings!.cfgNotes, 0.0);
      expect(m.lastSettings!.temperature, 1.1);
      expect(m.lastSettings!.topK, 50);
      c.dispose();
    });

    test('moving the listener re-weights without changing content', () async {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      final gen = m.generation;
      final first = m.sent.last;
      c.moveBall(c.listener, c.prompts[0].ball.pos + const Offset(5, 5));
      await Future<void>.delayed(const Duration(milliseconds: 250));
      expect(m.generation, gen);
      final last = m.sent.last;
      expect(last.length, first.length);
      final s0 = last.firstWhere((s) => s.text == c.prompts[0].text);
      expect(s0.weight, greaterThan(0.9));
      c.dispose();
    });

    test('weight sends are throttled', () async {
      final m = FakeMusic();
      final c = make(m, interval: const Duration(milliseconds: 100))
        ..attach(size);
      final before = m.sent.length;
      for (var i = 0; i < 50; i++) {
        c.moveBall(c.listener, Offset(300 + i.toDouble(), 300));
      }
      expect(m.sent.length - before, lessThanOrEqualTo(1));
      await Future<void>.delayed(const Duration(milliseconds: 250));
      expect(m.sent.length - before, lessThanOrEqualTo(2));
      c.dispose();
    });

    test('editing text is a content change', () {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      final gen = m.generation;
      c.setText(c.prompts[1].id, '  Tuba Solo ');
      expect(c.prompts[1].text, 'Tuba Solo');
      expect(m.generation, gen + 1);
      c.setText(c.prompts[1].id, '   ');
      expect(c.prompts[1].text, 'Tuba Solo');
      c.dispose();
    });

    test('adds up to six prompts, then shows the limit hint', () {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      for (var i = 0; i < 3; i++) {
        final p = c.addPrompt(Offset(100.0 * (i + 1), 100))!;
        expect(c.editingId, p.id);
        expect(c.selectAllOnEdit, isTrue);
      }
      expect(c.prompts, hasLength(6));
      expect(c.addPrompt(const Offset(50, 50)), isNull);
      expect(c.showLimitHint, isTrue);
      expect({for (final p in c.prompts) p.text}, hasLength(6));
      c.dispose();
    });

    test('deleting a prompt removes its slot', () {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      final id = c.prompts[0].id;
      c.deletePrompt(id);
      expect(c.prompts, hasLength(2));
      expect(m.sent.last.where((s) => !s.isEmpty), hasLength(2));
      c.dispose();
    });

    test('audio prompts keep their slot when text prompts go', () async {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      await c.addAudioPrompt(r'C:\a\loop.wav');
      final audio = c.prompts.last;
      expect(audio.isAudio, isTrue);
      expect(audio.audioSlot, 0);
      expect(m.sent.last[0].audioKey, audio.audioKey);
      c.deletePrompt(c.prompts.first.id);
      expect(m.sent.last[0].audioKey, audio.audioKey);
      expect(m.sent.last[0].audio, isNotNull);
      c.dispose();
    });

    test('a failed audio decode adds nothing and notifies', () async {
      final m = FakeMusic();
      final c = make(m, decoder: (_) async => throw 'bad file')..attach(size);
      final notice = c.notices.first;
      await c.addAudioPrompt('x.mp3');
      expect(c.prompts, hasLength(3));
      expect(await notice, contains('bad file'));
      c.dispose();
    });

    test('throwing starts the physics and reveals the speed slider', () {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      final b = c.prompts[0].ball;
      final x0 = b.x;
      c.releaseBall(b, const Offset(800, 0));
      expect(c.hasThrown, isTrue);
      c.step(0.016);
      expect(b.x, isNot(x0));
      c.dispose();
    });

    test('prompt status events drive the loading ring', () async {
      final m = FakeMusic();
      final c = make(m)..attach(size);
      final id = c.prompts[0].id;
      final slot = m.sent.last.indexWhere((s) => s.text == c.prompts[0].text);
      m.events.add(PromptStatusEvent(1, slot, PromptStatus.encoding));
      await Future<void>.delayed(Duration.zero);
      expect(c.promptById(id)!.loading, isTrue);
      m.events.add(PromptStatusEvent(1, slot, PromptStatus.ok));
      await Future<void>.delayed(Duration.zero);
      expect(c.promptById(id)!.loading, isFalse);
      c.dispose();
    });
  });

  group('persistence', () {
    const size = Size(800, 600);

    test('layout and settings round-trip', () async {
      final store = MemoryColliderStorage();
      final m1 = FakeMusic();
      final c1 = make(m1, storage: store)..attach(size);
      c1.moveBall(c1.prompts[0].ball, const Offset(123, 456));
      c1.moveBall(c1.listener, const Offset(300, 200));
      c1.setText(c1.prompts[2].id, 'Ocarina');
      c1.updateSettings(
        c1.settings.copyWith(
          temperature: 0.7,
          topK: 200,
          drumless: true,
          seed: 4000000000,
          bufferSize: 2048,
          volumeDb: -12,
          collisions: false,
        ),
      );
      final texts = [for (final p in c1.prompts) p.text];
      c1.dispose();

      final m2 = FakeMusic();
      final c2 = make(m2, storage: store)..attach(size);
      expect([for (final p in c2.prompts) p.text], texts);
      expect(c2.prompts[0].ball.pos.dx, closeTo(123, 1e-6));
      expect(c2.prompts[0].ball.pos.dy, closeTo(456, 1e-6));
      expect(c2.listener.pos.dx, closeTo(300, 1e-6));
      expect(c2.settings.temperature, 0.7);
      expect(c2.settings.topK, 200);
      expect(c2.settings.drumless, isTrue);
      expect(c2.settings.seed, 4000000000);
      expect(c2.settings.collisions, isFalse);
      expect(m2.buffer, 2048);
      expect(m2.volume, -12);
      expect(m2.seed, 4000000000);
      expect(m2.lastSettings!.drumless, isTrue);
      c2.dispose();
    });

    test('a saved layout scales with the window', () {
      final store = MemoryColliderStorage();
      final c1 = make(FakeMusic(), storage: store)..attach(size);
      final rel = c1.prompts[0].ball.x / size.width;
      c1.dispose();
      final c2 = make(FakeMusic(), storage: store)
        ..attach(const Size(1600, 600));
      expect(c2.prompts[0].ball.x / 1600, closeTo(rel, 1e-9));
      c2.dispose();
    });

    test('audio prompts are restored from their file', () async {
      final store = MemoryColliderStorage();
      final c1 = make(FakeMusic(), storage: store)..attach(size);
      await c1.addAudioPrompt(r'C:\a\loop.wav');
      c1.dispose();
      final decoded = <String>[];
      final m2 = FakeMusic();
      final c2 = make(
        m2,
        storage: store,
        decoder: (p) async {
          decoded.add(p);
          return Float32List(10);
        },
      )..attach(size);
      await Future<void>.delayed(Duration.zero);
      expect(decoded, [r'C:\a\loop.wav']);
      final a = c2.prompts.firstWhere((p) => p.isAudio);
      expect(a.label, '♪ loop.wav');
      expect(a.audio, isNotNull);
      expect(m2.sent.last.any((s) => s.audioKey == a.audioKey), isTrue);
      c2.dispose();
    });

    test('an unreadable audio file is dropped on restore', () async {
      final store = MemoryColliderStorage();
      final c1 = make(FakeMusic(), storage: store)..attach(size);
      await c1.addAudioPrompt('gone.wav');
      c1.dispose();
      final c2 = make(
        FakeMusic(),
        storage: store,
        decoder: (_) async => throw 'missing',
      )..attach(size);
      await Future<void>.delayed(Duration.zero);
      expect(c2.prompts.where((p) => p.isAudio), isEmpty);
      c2.dispose();
    });

    test('garbage in storage falls back to the defaults', () {
      final store = MemoryColliderStorage()
        ..data = {
          'layout': 'x',
          'settings': [1],
        };
      final c = make(FakeMusic(), storage: store)..attach(size);
      expect(c.prompts, hasLength(3));
      expect(c.settings.topK, 50);
      c.dispose();
    });
  });

  group('dropout warning', () {
    test('needs sustained dropouts, then holds', () {
      final d = DropoutDetector();
      var t = Duration.zero;
      var frames = 0;
      bool tick(int ms, {bool drop = true}) {
        t += Duration(milliseconds: ms);
        if (drop) frames += 100;
        return d.update(t, frames, playing: true);
      }

      // A drop every 200 ms for 2 s is not enough.
      for (var i = 0; i < 10; i++) {
        expect(tick(200), isFalse);
      }
      var warned = false;
      for (var i = 0; i < 10; i++) {
        warned |= tick(200);
      }
      expect(warned, isTrue);
      // Still shown shortly after, gone after the hold time.
      expect(tick(1000, drop: false), isTrue);
      expect(tick(5000, drop: false), isFalse);
    });

    test('isolated dropouts never warn', () {
      final d = DropoutDetector();
      var t = Duration.zero;
      var frames = 0;
      for (var i = 0; i < 20; i++) {
        t += const Duration(seconds: 2);
        frames += 10;
        expect(d.update(t, frames, playing: true), isFalse);
      }
    });

    test('changing the buffer silences the warning for a while', () {
      final d = DropoutDetector();
      var t = Duration.zero;
      var frames = 0;
      for (var i = 0; i < 20; i++) {
        t += const Duration(milliseconds: 200);
        frames += 10;
        d.update(t, frames, playing: true);
      }
      d.bufferChanged(t);
      for (var i = 0; i < 20; i++) {
        t += const Duration(milliseconds: 200);
        frames += 10;
        expect(d.update(t, frames, playing: true), isFalse);
      }
    });
  });
}
