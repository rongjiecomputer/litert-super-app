// Jam against the real engine and audio device:
//
//   flutter test integration_test/music_jam_test.dart -d windows
//       [--dart-define=MRT_DIR=tools/mrt/.out]
//
// Solo must be audible while a key is held (also across a preset change, which
// resets the model) and fade to exact silence within about two seconds after
// the last key is released. Jam mode plays on its own. Needs the installed
// (or MRT_DIR) model files.
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ai_litert/features/music/collider/collider_storage.dart';
import 'package:ai_litert/features/music/engine/mrt_engine.dart';
import 'package:ai_litert/features/music/jam/jam_controller.dart';
import 'package:ai_litert/features/music/jam/midi_input.dart';
import 'package:ai_litert/features/music/music_playback_controller.dart';
import 'package:ai_litert/features/tts/dsp/audio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path/path.dart' as p;

import 'music_playback_test.dart' show until;

const dirDefine = String.fromEnvironment('MRT_DIR', defaultValue: '');

// ignore: avoid_print
void log(Object? m) => print('$m');

/// RMS of consecutive 100 ms windows.
List<double> windows(Float32List s, int rate) {
  final n = rate ~/ 10;
  return [
    for (var i = 0; i + n <= s.length; i += n)
      math.sqrt(
        [for (var j = i; j < i + n; j++) s[j] * s[j]].reduce((a, b) => a + b) /
            n,
      ),
  ];
}

String fmt(List<double> w) => w.map((v) => v.toStringAsFixed(3)).join(' ');

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  final installed = MrtModelPaths.installed();
  final paths = dirDefine.isEmpty
      ? installed
      : MrtModelPaths(
          dir: p.absolute(dirDefine),
          musicCocaDir: installed.musicCocaDir,
        );
  final real =
      File(p.join(paths.dir, const MrtOptions().precision.file(paths.fused)))
          .existsSync() &&
      File(p.join(paths.dir, paths.decoder)).existsSync() &&
      File(p.join(paths.musicCocaDir, 'spm.model')).existsSync();

  test(
    'Solo sounds while a key is held and is gated after release',
    () async {
      final music = MusicPlaybackController(paths: paths, label: 'Jam test');
      final c = JamController(
        music: music,
        storage: MemoryColliderStorage(),
        decodeAudio: (_) async => throw UnsupportedError('no audio prompts'),
        midi: const NoMidiInput(),
        midiPoll: Duration.zero,
      );
      addTearDown(() async {
        c.dispose();
        await music.dispose();
      });
      final tmp = await Directory.systemTemp.createTemp('jam_test');
      addTearDown(() => tmp.delete(recursive: true));

      c
        ..setSolo(true)
        ..setText('Church Organ')
        ..submitText();
      final loadSw = Stopwatch()..start();
      await c.load();
      log('load ${loadSw.elapsedMilliseconds} ms');

      Future<void> startRecording(String path) async {
        final sw = Stopwatch()..start();
        while (true) {
          try {
            await music.startRecording(path);
            return;
          } on StateError {
            if (sw.elapsedMilliseconds > 5000) rethrow;
            await Future<void>.delayed(const Duration(milliseconds: 50));
          }
        }
      }

      Future<(List<double>, Float32List)> stopAndRead(String path) async {
        final r = await music.stopRecording();
        expect(r?.error, isNull);
        final a = decodeWav(await File(path).readAsBytes());
        return (windows(a.samples, a.sampleRate), a.samples);
      }

      // --- key held, preset change while held, release ---
      final soloWav = p.join(tmp.path, 'solo.wav');
      await startRecording(soloWav);
      c.noteOn(60); // starts playback
      await until(() => music.state.value == MusicSessionState.playing);
      await Future<void>.delayed(const Duration(seconds: 3));
      c.rock(1); // resets the model with the key still down
      await until(() => !c.busy, ms: 20000, what: 'prompt applied');
      await Future<void>.delayed(const Duration(seconds: 3));
      final heldUntil = DateTime.now();
      c.noteOff(60);
      final releasedAt = heldUntil;
      await Future<void>.delayed(const Duration(seconds: 4));
      final (w, _) = await stopAndRead(soloWav);
      log('solo rms per 100 ms:\n${fmt(w)}');
      final loud = w.where((v) => v > 0.01).length;
      expect(loud, greaterThan(20), reason: 'audible while a key is held');
      // The last 0.5 s of the hold (after the reset) is still audible: the
      // held key survived the reset.
      final lastAudible = w.lastIndexWhere((v) => v > 0.001);
      final total = w.length;
      log(
        'windows $total, last audible $lastAudible '
        '(${DateTime.now().difference(releasedAt).inMilliseconds} ms since release)',
      );
      // Generation runs ahead of the clock by the ring's fill, so count back
      // from the end of the recording: 4 s after release, the gate (2 s) has
      // long closed.
      expect(
        w.sublist(total - 15).every((v) => v == 0),
        isTrue,
        reason: 'the last 1.5 s are silent',
      );
      // The key went down again after the reset at the preset change: the
      // second before the release must be loud (a gate that had started to
      // close would already be fading there).
      expect(
        w.sublist(total - 55, total - 45).reduce(math.max),
        greaterThan(0.05),
        reason: 'the held key survived the reset',
      );
      expect(
        lastAudible,
        greaterThan(total - 40),
        reason: 'the fade lasts into the release, not before it',
      );

      // --- Jam mode: the model plays without any key ---
      c.setSolo(false);
      await until(() => !c.busy, ms: 20000, what: 'prompt applied');
      final jamWav = p.join(tmp.path, 'jam.wav');
      await startRecording(jamWav);
      await Future<void>.delayed(const Duration(seconds: 4));
      final (jw, _) = await stopAndRead(jamWav);
      log('jam rms per 100 ms:\n${fmt(jw)}');
      expect(
        jw.where((v) => v > 0.005).length,
        greaterThan(10),
        reason: 'Jam is not gated',
      );
    },
    skip: !real,
    timeout: const Timeout(Duration(minutes: 5)),
  );
}
