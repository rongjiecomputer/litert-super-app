// Timeline probe for playback silence with the real engine (diagnostic).
//   flutter test integration_test/music_silence_probe_test.dart -d windows
//       [--dart-define=MRT_BUFS=2048,8192] [--dart-define=MRT_SECONDS=6]
import 'dart:async';
import 'dart:io';
import 'dart:isolate';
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
const bufsDefine = String.fromEnvironment(
  'MRT_BUFS',
  defaultValue: '2048,8192',
);
const secondsDefine = int.fromEnvironment('MRT_SECONDS', defaultValue: 6);
const primeDefine = int.fromEnvironment('MRT_PRIME', defaultValue: 3);

// ignore: avoid_print
void log(Object? m) => print('$m');

class FrameLog {
  const FrameLog(this.epochUs, this.ms, this.latency);
  final int epochUs;
  final double ms;
  final bool latency;
}

class TimedSource implements MusicFrameSource {
  TimedSource(this.inner, this.port);
  final MrtFrameSource inner;
  final SendPort port;
  var _n = 0;

  @override
  Float32List? generateFrame() {
    final sw = Stopwatch()..start();
    final f = inner.generateFrame();
    if (_n++ < 400) {
      port.send([
        DateTime.now().microsecondsSinceEpoch,
        sw.elapsedMicroseconds / 1000,
        f == null,
      ]);
    }
    return f;
  }

  @override
  void reset() => inner.reset();
  @override
  set settings(MrtSettings v) => inner.settings = v;
  @override
  set seed(int v) => inner.seed = v;
  @override
  get notes => inner.notes;
  @override
  MusicCocaResult? setPrompts(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  }) => inner.setPrompts(slots, onStatus: onStatus);
}

class TimedPlayTask extends PlayMusicTask {
  const TimedPlayTask({
    required super.audioAddress,
    required this.logPort,
    super.initialSlots,
    super.primeFrames,
  });
  final SendPort logPort;
  @override
  MusicFrameSource openSource(WorkerContext ctx) =>
      TimedSource(MrtFrameSource(ctx.requireEngine<MrtEngine>()), logPort);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  final home =
      Platform.environment['USERPROFILE'] ?? Platform.environment['HOME']!;
  final paths = MrtModelPaths(
    dir: p.absolute(
      dirDefine.isEmpty ? p.join('tools', 'mrt', '.out') : dirDefine,
    ),
    musicCocaDir: p.join(
      home,
      '.litert-lm',
      'models',
      'mrt2-small',
      'musiccoca',
    ),
  );

  test('silence timeline', () async {
    final logs = <FrameLog>[];
    final rp = ReceivePort();
    addTearDown(rp.close);
    rp.listen((m) {
      final l = m as List;
      logs.add(FrameLog(l[0] as int, l[1] as double, l[2] as bool));
    });
    final c = MusicPlaybackController(
      paths: paths,
      playTaskFactory: (addr, slots) => TimedPlayTask(
        audioAddress: addr,
        logPort: rp.sendPort,
        initialSlots: slots,
        primeFrames: primeDefine,
      ),
    );
    addTearDown(c.dispose);
    c.setPrompts([const PromptSlot.text('Jazz Piano Trio', 1)]);
    c.setSettings(
      const MrtSettings(cfgStyle: 1.6, cfgNotes: 2.4, cfgDrums: 4.0),
    );
    c.setSeed(1234);
    for (final buf in bufsDefine.split(',').map(int.parse)) {
      c.setBufferSize(buf);
      logs.clear();
      // The controller forwards only PlayMusicTask progress it knows; tap it
      // through a second listener on the worker-independent frame log.
      await c.load();
      final a = c.audio!;
      await Future<void>.delayed(const Duration(milliseconds: 1500));
      final ev = <String>[];
      var lastUf = 0, lastPrim = 0;
      var lastPhase = a.phase;
      late int t0;
      final sw = Stopwatch();
      final poll = Timer.periodic(const Duration(milliseconds: 3), (_) {
        if (!sw.isRunning) return;
        final t = sw.elapsedMilliseconds;
        final uf = a.geti(MrtCtl.underrunFrames);
        final prim = a.geti(MrtCtl.priming);
        final ph = a.phase;
        if (ph != lastPhase) {
          ev.add('$t ms: phase ${lastPhase.name} -> ${ph.name}');
        }
        if (prim != lastPrim) {
          ev.add('$t ms: priming=$prim ring ${a.available}');
        }
        if (uf != lastUf) {
          ev.add(
            '$t ms: underrun +${uf - lastUf} frames (ring ${a.available}, '
            'generated ${a.geti(MrtCtl.framesGenerated)}, phase ${ph.name})',
          );
        }
        lastUf = uf;
        lastPrim = prim;
        lastPhase = ph;
      });
      t0 = DateTime.now().microsecondsSinceEpoch;
      sw.start();
      c.play();
      await Future<void>.delayed(Duration(seconds: secondsDefine));
      poll.cancel();
      final m = c.metrics.value;
      log(
        '=== buffer $buf, prime $primeDefine: generated ${m.framesGenerated}, '
        'underrun ${m.underrunEvents} callbacks / ${m.underrunFrames} frames '
        '(${(m.underrunFrames / 48).round()} ms), avg ${m.frameMsAvg.toStringAsFixed(1)} '
        'max ${m.frameMsMax.toStringAsFixed(1)}',
      );
      ev.forEach(log);
      log('frame log (t since play, ms):');
      log(
        logs
            .take(45)
            .map(
              (f) =>
                  '${((f.epochUs - t0) / 1000).round()}:${f.ms.toStringAsFixed(0)}${f.latency ? 'L' : ''}',
            )
            .join(' '),
      );
      await c.unload();
    }
  }, timeout: const Timeout(Duration(minutes: 10)));
}
