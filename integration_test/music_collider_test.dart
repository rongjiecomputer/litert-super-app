// Collider page logic against the real audio device and engine:
//
//   flutter test integration_test/music_collider_test.dart -d windows
//       [--dart-define=MRT_DIR=tools/mrt/.out]
//       [--dart-define=MRT_MC_DIR=<musiccoca dir>]
//       [--dart-define=MRT_SECONDS=5]
//
// Pumps the surface with the real controller for a few seconds, adds and
// moves prompts, records to WAV, and checks that generation advances. Uses a
// sine generator instead of the model when the model files are missing.
//
// Environment COLLIDER_VARIANT selects what is measured (default c):
//   a  playing only, no widget, no prompt changes
//   b  surface animating (balls thrown), no text changes
//   c  text edits/additions from the suggestion deck, record to WAV
//   d  like b plus typed prompts that were never encoded before
// COLLIDER_FRESH_CACHE=1 deletes the text-embedding cache first.
// COLLIDER_UNCAP=1 animates at full frame rate while playing.
// COLLIDER_COCA=gpu runs the MusicCoCa graphs on the GPU.
import 'dart:io';

import 'package:ai_litert/core/inference/inference_options.dart';
import 'package:ai_litert/features/music/audio/music_audio.dart';
import 'package:ai_litert/features/music/collider/collider_controller.dart';
import 'package:ai_litert/features/music/collider/collider_load_task.dart';
import 'package:ai_litert/features/music/collider/collider_storage.dart';
import 'package:ai_litert/features/music/collider/collider_surface.dart';
import 'package:ai_litert/features/music/collider/prompt_suggestions.dart';
import 'package:ai_litert/features/music/engine/mrt_engine.dart';
import 'package:ai_litert/features/music/music_playback_controller.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path/path.dart' as p;

import 'music_playback_test.dart' show fakeController, until;

const dirDefine = String.fromEnvironment('MRT_DIR', defaultValue: '');
const mcDirDefine = String.fromEnvironment('MRT_MC_DIR', defaultValue: '');
const secondsDefine = int.fromEnvironment('MRT_SECONDS', defaultValue: 5);

// ignore: avoid_print
void log(Object? m) => print('$m');

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('collider drives playback, prompts and recording', (
    tester,
  ) async {
    final variant = Platform.environment['COLLIDER_VARIANT'] ?? 'c';
    if (Platform.environment['COLLIDER_UNCAP'] == '1') {
      colliderPlayingFrameSeconds = 0;
    }
    log('COLLIDER variant $variant');
    final installed = MrtModelPaths.installed();
    final paths = dirDefine.isEmpty
        ? installed
        : MrtModelPaths(
            dir: dirDefine,
            musicCocaDir: mcDirDefine.isEmpty
                ? installed.musicCocaDir
                : mcDirDefine,
          );
    final real =
        File(
          p.join(paths.dir, const MrtOptions().precision.file(paths.temporal)),
        ).existsSync() &&
        File(p.join(paths.dir, paths.decoder)).existsSync() &&
        File(p.join(paths.musicCocaDir, 'spm.model')).existsSync();
    log(
      real ? 'using the real model from ${paths.dir}' : 'using a sine source',
    );

    final cache = p.join(
      Directory.systemTemp.path,
      'collider_test_cache',
      'musiccoca_text.bin',
    );
    if (Platform.environment['COLLIDER_FRESH_CACHE'] == '1') {
      try {
        File(cache).deleteSync();
      } catch (_) {}
    }
    final opts = Platform.environment['COLLIDER_COCA'] == 'gpu'
        ? const MrtOptions(
            musicCoca: InferenceOptions(accelerator: AcceleratorKind.gpu),
          )
        : const MrtOptions();
    final music = real
        ? MusicPlaybackController(
            paths: paths,
            options: opts,
            label: 'Collider test',
            loadTaskFactory: () =>
                ColliderLoadTask(paths, opts, cache, allSuggestions),
          )
        : fakeController();
    final c = ColliderController(
      music: music,
      storage: MemoryColliderStorage(),
      decodeAudio: (_) async => throw UnsupportedError('no audio prompts'),
    );
    addTearDown(() async {
      c.dispose();
      await music.dispose();
    });

    final animate = variant != 'a';
    if (animate) {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: ColliderSurface(controller: c)),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));
    } else {
      c.attach(const Size(800, 600));
    }
    expect(c.prompts, hasLength(3));

    final loadSw = Stopwatch()..start();
    await tester.runAsync(() => c.load());
    log('load ${loadSw.elapsedMilliseconds} ms');
    music.play();
    await tester.runAsync(
      () => until(
        () => music.metrics.value.phase == PlaybackPhase.playing,
        ms: 60000,
        what: 'playing',
      ),
    );

    final tmp = await Directory.systemTemp.createTemp('collider_test');
    addTearDown(() => tmp.delete(recursive: true));
    final wav = p.join(tmp.path, 'rec.wav');
    final record = variant == 'c';
    if (record) await tester.runAsync(() => c.startRecording(wav));

    if (variant == 'b' || variant == 'd') {
      var k = 0;
      for (final pr in c.prompts) {
        c.releaseBall(pr.ball, Offset(500.0 + 150 * k, 300.0 - 200 * k));
        k++;
      }
    }

    final frames0 = music.metrics.value.framesGenerated;
    var maxFrame = 0.0, pumps = 0;
    final sw = Stopwatch()..start();
    var step = 0;
    const typed = [
      'Bagpipe drone over distant thunder',
      'Glass harmonica lullaby',
    ];
    final total = Duration(seconds: secondsDefine);
    while (sw.elapsed < total) {
      if (animate) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 14)),
        );
        await tester.pump(const Duration(milliseconds: 16));
        pumps++;
      } else {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 40)),
        );
      }
      final m = music.metrics.value;
      if (m.frameMsMax > maxFrame) maxFrame = m.frameMsMax;
      final t = sw.elapsedMilliseconds / 1000;
      if (variant == 'c') {
        if (step == 0 && t > 1.5) {
          step = 1;
          c.setText(c.prompts[0].id, 'Lo-fi Hip Hop Beat');
          c.addPrompt(const Offset(200, 150));
          expect(c.prompts, hasLength(4));
        }
        c.moveBall(c.listener, Offset(200 + 60 * t, 200 + 20 * t));
      }
      if (variant == 'd') {
        final due = (t / (secondsDefine / 3)).floor() - 1;
        if (step <= due && step < typed.length) {
          c.setText(c.prompts[step].id, typed[step]);
          step++;
        }
      }
    }

    final m = music.metrics.value;
    if (record) {
      final status = await tester.runAsync(c.stopRecording);
      expect(status, isNotNull);
      expect(status!.error, isNull);
      expect(File(wav).lengthSync(), status.frames * 4 + 44);
    }
    await tester.runAsync(music.unload);
    final st = music.lastPlayStats;
    String f(double? v) => (v ?? 0).toStringAsFixed(1);
    final pr = st?.profile ?? const <String, double>{};
    log(
      'RESULT variant=$variant frames=${m.framesGenerated - frames0} '
      'underrun_s=${(m.underrunFrames / 48000).toStringAsFixed(2)} '
      'frame_avg=${f(m.frameMsAvg)} frame_max=${f(maxFrame)} pumps=$pumps '
      'gen_ms=${f(pr['gen_ms'])}/${f(pr['gen_n'])} '
      'apply_ms=${f(pr['apply_ms'])}/${f(pr['apply_n'])}/max${f(pr['apply_max'])} '
      'text=${f(pr['text_ms'])}/${f(pr['text_n'])} '
      'mapper=${f(pr['mapper_ms'])}/${f(pr['mapper_n'])} '
      'quant=${f(pr['quant_ms'])}/${f(pr['quant_n'])}/max${f(pr['quant_max'])} '
      'sleep_ms=${f(pr['sleep_ms'])} prime_ms=${f(pr['prime_ms'])}/${f(pr['prime_n'])} '
      'wall_ms=${f(st?.wallMs)}',
    );
    expect(m.framesGenerated, greaterThan(frames0 + 10));
  }, timeout: const Timeout(Duration(minutes: 5)));
}
