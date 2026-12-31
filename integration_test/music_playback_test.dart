// Real-time playback path of the music engine on the real audio device:
//
//   flutter test integration_test/music_playback_test.dart -d windows
//       [--dart-define=MRT_DIR=tools/mrt/.out]
//       [--dart-define=MRT_MC_DIR=<musiccoca dir>]
//       [--dart-define=MRT_SECONDS=5]
//
// The first groups use a fake sine generator (no models needed); the last one
// runs the real engine through PlayMusicTask and is skipped without models.
import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ai_litert/core/inference/inference_worker.dart';
import 'package:ai_litert/features/music/audio/music_audio.dart';
import 'package:ai_litert/features/music/audio/play_music_task.dart';
import 'package:ai_litert/features/music/engine/conditioning.dart';
import 'package:ai_litert/features/music/engine/mrt_engine.dart';
import 'package:ai_litert/features/music/music_playback_controller.dart';
import 'package:ai_litert/features/music/musiccoca/musiccoca.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path/path.dart' as p;

const dirDefine = String.fromEnvironment('MRT_DIR', defaultValue: '');
const mcDirDefine = String.fromEnvironment('MRT_MC_DIR', defaultValue: '');
const secondsDefine = int.fromEnvironment('MRT_SECONDS', defaultValue: 5);

// ignore: avoid_print
void log(Object? m) => print('$m');

/// 440 Hz sine, amplitude 0.5, in 1920-sample planar frames; the first
/// frame after a reset is the decoder's latency frame, as with the engine.
class SineSource implements MusicFrameSource {
  SineSource(this.frameDelayMs);
  final int frameDelayMs;
  final _notes = NoteTracker();
  var _phase = 0;
  var _first = true;
  final noteLog = <String>[];

  @override
  Float32List? generateFrame() {
    if (frameDelayMs > 0) {
      final sw = Stopwatch()..start();
      while (sw.elapsedMilliseconds < frameDelayMs) {}
    }
    final f = Float32List(2 * mrtFrameSamples);
    for (var i = 0; i < mrtFrameSamples; i++) {
      final v = 0.5 * math.sin(2 * math.pi * 440 * (_phase + i) / 48000);
      f[i] = v;
      f[mrtFrameSamples + i] = v;
    }
    _phase += mrtFrameSamples;
    if (_first) {
      _first = false;
      return null;
    }
    return f;
  }

  @override
  void reset() {
    _phase = 0;
    _first = true;
  }

  @override
  set settings(MrtSettings value) {}
  @override
  set seed(int value) {}
  @override
  NoteTracker get notes => _notes;
  @override
  MusicCocaResult? setPrompts(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  }) {
    for (var i = 0; i < slots.length; i++) {
      onStatus?.call(i, PromptStatus.ok);
    }
    return null;
  }
}

class SinePlayTask extends PlayMusicTask {
  const SinePlayTask({required super.audioAddress, this.frameDelayMs = 0});
  final int frameDelayMs;
  @override
  MusicFrameSource openSource(WorkerContext ctx) => SineSource(frameDelayMs);
}

/// A controller whose "engine" is the sine generator.
MusicPlaybackController fakeController({int frameDelayMs = 0}) =>
    MusicPlaybackController(
      loadTaskFactory: () => const UnloadModelTask(),
      playTaskFactory: (addr, slots) =>
          SinePlayTask(audioAddress: addr, frameDelayMs: frameDelayMs),
    );

Future<void> until(bool Function() test, {int ms = 5000, String? what}) async {
  final sw = Stopwatch()..start();
  while (!test()) {
    if (sw.elapsedMilliseconds > ms) {
      fail('Timed out waiting for ${what ?? ''}');
    }
    await Future<void>.delayed(const Duration(milliseconds: 10));
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test('plays a sine through the real device without dropouts', () async {
    final c = fakeController();
    addTearDown(c.dispose);
    await c.load();
    final a = c.audio!;
    expect(a.isStarted, isTrue);
    c.setBufferSize(2048);
    c.setVolumeDb(0);
    c.play();
    await until(
      () => c.metrics.value.phase == PlaybackPhase.playing,
      what: 'playing',
    );
    final played0 = a.geti(MrtCtl.framesPlayed);
    final events0 = a.geti(MrtCtl.underrunEvents);
    final sw = Stopwatch()..start();
    var peak = 0.0, maxRing = 0;
    while (sw.elapsedMilliseconds < 2000) {
      await Future<void>.delayed(const Duration(milliseconds: 40));
      final m = c.metrics.value;
      peak = math.max(peak, math.max(m.peakL, m.peakR));
      // The priming burst (3 frames) drains to the virtual cap first.
      if (sw.elapsedMilliseconds > 700) {
        maxRing = math.max(maxRing, m.ringFrames);
      }
    }
    final played = a.geti(MrtCtl.framesPlayed) - played0;
    final m = c.metrics.value;
    log(
      'sine: played $played frames in ${sw.elapsedMilliseconds} ms, '
      'underruns ${a.geti(MrtCtl.underrunEvents) - events0}, peak '
      '${peak.toStringAsFixed(3)}, ring ${m.ringFrames}/${m.ringCapacity}, '
      'latency ${m.latencyMs.toStringAsFixed(1)} ms, '
      'device buffer ${a.deviceLatencyFrames} frames',
    );
    expect(played, closeTo(2 * 48000, 48000 * 0.3));
    expect(a.geti(MrtCtl.underrunEvents) - events0, 0);
    expect(m.dropping, isFalse);
    expect(peak, closeTo(0.5, 0.05));
    expect(maxRing, lessThanOrEqualTo(2048));
    expect(maxRing, greaterThan(500), reason: 'ring is kept topped up');
    expect(m.frameMsAvg, lessThan(5));
  });

  test('pause idles the model, resume continues, reset fades in', () async {
    // Device-less: this test is the consumer, so it can see every sample.
    final audio = MusicAudio.create();
    addTearDown(audio.dispose);
    audio
      ..paused = true
      ..virtualCapacity = 4096;
    final worker = await InferenceWorker.spawn();
    addTearDown(worker.dispose);
    final done = worker.run(SinePlayTask(audioAddress: audio.address));
    addTearDown(() async {
      worker.cancel();
      await done;
    });

    final out = <double>[];
    final consumer = Timer.periodic(const Duration(milliseconds: 10), (_) {
      final b = audio.render(480);
      for (var i = 0; i < 480; i++) {
        out.add(b[2 * i]);
      }
    });
    addTearDown(consumer.cancel);

    await Future<void>.delayed(const Duration(milliseconds: 300));
    expect(audio.geti(MrtCtl.framesGenerated), 0, reason: 'paused at start');
    expect(audio.phase, PlaybackPhase.paused);

    audio.paused = false;
    await until(() => audio.phase == PlaybackPhase.playing, what: 'playing');
    await Future<void>.delayed(const Duration(milliseconds: 600));
    expect(audio.geti(MrtCtl.resetsDone), 1);

    audio.paused = true;
    await Future<void>.delayed(const Duration(milliseconds: 200));
    final frozen = audio.geti(MrtCtl.framesGenerated);
    await Future<void>.delayed(const Duration(milliseconds: 400));
    expect(audio.geti(MrtCtl.framesGenerated), frozen, reason: 'model idle');
    expect(audio.phase, PlaybackPhase.paused);
    expect(out.sublist(out.length - 4800).every((v) => v.abs() < 1e-3), isTrue);

    audio.paused = false;
    await until(() => audio.phase == PlaybackPhase.playing, what: 'resumed');
    await Future<void>.delayed(const Duration(milliseconds: 300));
    expect(audio.geti(MrtCtl.framesGenerated), greaterThan(frozen));
    expect(audio.geti(MrtCtl.resetsDone), 1, reason: 'resume is not a reset');

    // Reset: silence while priming, then a ramp from zero.
    final mark = out.length;
    audio.addi(MrtCtl.resetReq);
    await until(() => audio.geti(MrtCtl.resetsDone) == 2, what: 'reset');
    await Future<void>.delayed(const Duration(milliseconds: 300));
    double peakOf(int from, int n) =>
        out.sublist(from, from + n).map((v) => v.abs()).reduce(math.max);
    // Steady output peaks at 0.5 in every 96-sample window, so a quiet window
    // followed by full level marks the fade-in.
    var start = -1;
    for (var i = mark; i + 2900 < out.length; i++) {
      if (peakOf(i, 96) < 0.1 && peakOf(i + 2400, 480) > 0.4) {
        start = i;
        break;
      }
    }
    expect(start, greaterThan(0), reason: 'fade-in after reset');
    final early = peakOf(start, 96), late = peakOf(start + 2400, 480);
    log(
      'reset fade-in: first 2 ms peak ${early.toStringAsFixed(3)}, '
      'after 50 ms ${late.toStringAsFixed(3)}',
    );
    expect(early, lessThan(0.1));
    expect(late, greaterThan(0.4));
  });

  test('notes, seed, settings and weights reach the worker', () async {
    final audio = MusicAudio.create();
    addTearDown(audio.dispose);
    audio
      ..paused = true
      ..virtualCapacity = 2048;
    final probe = <String>[];
    final worker = await InferenceWorker.spawn();
    addTearDown(worker.dispose);
    final done = worker.run(
      ProbePlayTask(audioAddress: audio.address),
      onProgress: (m) {
        if (m is String) probe.add(m);
      },
    );
    audio.writeSettings(const MrtSettings(temperature: 1.5, topK: 7));
    audio.setSeed(42);
    audio.pushNote(NoteEvent.on | 60);
    audio.pushNote(NoteEvent.off | 60);
    audio.setWeights([0.3]);
    audio.paused = false;
    await until(() => audio.geti(MrtCtl.framesGenerated) > 3);
    worker.cancel();
    await done;
    log('probe: $probe');
    expect(probe, contains('seed 42'));
    expect(probe, contains('temp 1.5 topK 7'));
    expect(probe, containsAllInOrder(['on 60', 'off 60']));
    expect(probe, contains('weights (0.30)'));
  });

  test('play/stop cycles do not leak memory', () async {
    final rss = <int>[];
    for (var i = 0; i < 8; i++) {
      final c = fakeController();
      await c.load();
      c.play();
      await Future<void>.delayed(const Duration(milliseconds: 400));
      await c.dispose();
      rss.add(ProcessInfo.currentRss);
    }
    log(
      'RSS after each fake cycle (MB): '
      '${rss.map((b) => (b / 1048576).toStringAsFixed(1)).join(', ')}',
    );
    // Allow allocator noise; a leak per cycle (device + buffers) would show.
    expect(rss.last - rss[2], lessThan(20 * 1048576));
  });

  group('real engine', () {
    final modelDir = p.absolute(
      dirDefine.isEmpty ? p.join('tools', 'mrt', '.out') : dirDefine,
    );
    final home =
        Platform.environment['USERPROFILE'] ?? Platform.environment['HOME']!;
    final paths = MrtModelPaths(
      dir: modelDir,
      musicCocaDir: mcDirDefine.isEmpty
          ? p.join(home, '.litert-lm', 'models', 'mrt2-small', 'musiccoca')
          : mcDirDefine,
    );
    final ready = [
      for (final f in [paths.temporal, paths.depth, paths.decoder])
        File(p.join(paths.dir, f)).existsSync(),
    ].every((e) => e);

    test(
      'PlayMusicTask with the engine: metrics report dropouts',
      () async {
        final c = MusicPlaybackController(paths: paths);
        addTearDown(c.dispose);
        c.setPrompts([const PromptSlot.text('Jazz Piano Trio', 1)]);
        c.setSettings(
          const MrtSettings(cfgStyle: 1.6, cfgNotes: 2.4, cfgDrums: 4.0),
        );
        c.setSeed(1234);
        c.setBufferSize(2048);
        final events = <Object>[];
        c.promptEvents.listen(events.add);
        final rss = <int>[];
        for (var cycle = 0; cycle < 2; cycle++) {
          final info = await c.load();
          log('load: ${info?.optionsSummary}; ${info?.actual.join(', ')}');
          final a = c.audio!;
          expect(c.state.value, MusicSessionState.paused);
          await Future<void>.delayed(const Duration(milliseconds: 500));
          expect(a.geti(MrtCtl.framesGenerated), 0, reason: 'idle when paused');
          await until(
            () => events.any((e) => e is PromptsResolved),
            what: 'initial prompt',
          );

          c.play();
          final sw = Stopwatch()..start();
          var sawDropping = false, sawEncoding = false;
          var maxPeak = 0.0;
          while (sw.elapsed.inSeconds < secondsDefine) {
            await Future<void>.delayed(const Duration(milliseconds: 40));
            final m = c.metrics.value;
            sawDropping |= m.dropping;
            sawEncoding |= m.encoding;
            maxPeak = math.max(maxPeak, math.max(m.peakL, m.peakR));
          }
          // A prompt change while playing is applied between frames.
          c.setPrompts([const PromptSlot.text('Acoustic Guitar', 1)]);
          await until(
            () => events.whereType<PromptsResolved>().length >= 2,
            ms: 30000,
            what: 'prompt change',
          );
          final m = c.metrics.value;
          log(
            'engine: phase ${m.phase.name}, frame ${m.frameMs.toStringAsFixed(1)} '
            'ms (avg ${m.frameMsAvg.toStringAsFixed(1)}, max '
            '${m.frameMsMax.toStringAsFixed(1)}, ${m.budgetPercent.round()}% of '
            'budget), generated ${m.framesGenerated} frames, underruns '
            '${m.underrunEvents} callbacks / ${m.underrunFrames} frames '
            '(${(m.underrunFrames / 48000).toStringAsFixed(2)} s silent), '
            'dropping seen $sawDropping, encoding seen $sawEncoding, peak '
            '${maxPeak.toStringAsFixed(3)}, ring ${m.ringFrames}/${m.ringCapacity},'
            ' latency ${m.latencyMs.toStringAsFixed(0)} ms',
          );
          expect(m.framesGenerated, greaterThan(10));
          expect(m.frameMsAvg, greaterThan(0));
          // Dropouts are reported exactly when generation misses the budget.
          if (m.frameMsAvg > 50) {
            expect(m.underrunFrames, greaterThan(0));
            expect(sawDropping, isTrue);
          }
          if (m.frameMsAvg < 30) expect(m.underrunFrames, 0);
          expect(maxPeak, greaterThan(0.001), reason: 'audible output');

          c.reset();
          await until(
            () => c.audio!.geti(MrtCtl.resetsDone) >= 2,
            ms: 20000,
            what: 'reset',
          );
          c.pause();
          await Future<void>.delayed(const Duration(milliseconds: 600));
          final frozen = c.audio!.geti(MrtCtl.framesGenerated);
          await Future<void>.delayed(const Duration(milliseconds: 500));
          expect(c.audio!.geti(MrtCtl.framesGenerated), frozen);

          await c.unload();
          expect(c.state.value, MusicSessionState.unloaded);
          rss.add(ProcessInfo.currentRss);
          events.clear();
          c.setPrompts([const PromptSlot.text('Jazz Piano Trio', 1)]);
        }
        log(
          'RSS after each real cycle (MB): '
          '${rss.map((b) => (b / 1048576).toStringAsFixed(0)).join(', ')}',
        );
      },
      skip: ready ? false : 'model files missing',
      timeout: const Timeout(Duration(minutes: 10)),
    );
  });
}

/// Reports what the worker sees of the control block.
class ProbePlayTask extends PlayMusicTask {
  const ProbePlayTask({required super.audioAddress})
    : super(initialSlots: const [PromptSlot.text('probe', 1)]);

  @override
  MusicFrameSource openSource(WorkerContext ctx) => ProbeSource(ctx);
}

class _LoggingNotes extends NoteTracker {
  _LoggingNotes(this.ctx);
  final WorkerContext ctx;
  @override
  void noteOn(int pitch) {
    ctx.progress('on $pitch');
    super.noteOn(pitch);
  }

  @override
  void noteOff(int pitch) {
    ctx.progress('off $pitch');
    super.noteOff(pitch);
  }
}

class ProbeSource extends SineSource {
  ProbeSource(this.ctx) : probeNotes = _LoggingNotes(ctx), super(0);
  final WorkerContext ctx;
  final NoteTracker probeNotes;
  String? _last;

  @override
  NoteTracker get notes => probeNotes;

  @override
  set settings(MrtSettings v) {
    final t = 'temp ${v.temperature} topK ${v.topK}';
    if (t != _last) ctx.progress(_last = t);
  }

  @override
  set seed(int value) => ctx.progress('seed $value');

  @override
  MusicCocaResult? setPrompts(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  }) {
    ctx.progress('weights ${slots.map((s) => s.weight.toStringAsFixed(2))}');
    return null;
  }
}
