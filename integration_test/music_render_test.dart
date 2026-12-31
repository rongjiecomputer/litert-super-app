// Offline Magenta RT 2 render on the real LiteRT runtime:
//
//   flutter test integration_test/music_render_test.dart -d windows
//       [--dart-define=MRT_DIR=tools/mrt/.out]      (generator + decoder files)
//       [--dart-define=MRT_MC_DIR=<musiccoca dir>]  (default ~/.litert-lm/...)
//       [--dart-define=MRT_SECONDS=4]
//       [--dart-define=MRT_TEMPORAL=gpu --dart-define=MRT_DEPTH=cpu
//        --dart-define=MRT_DECODER=gpu]             (default split accelerators)
//       [--dart-define=MRT_FUSED=gpu]               (accelerator for the fused
//        parity pass; default cpu because fused on a 3 GB GPU needs +3.5 GB)
//
//   --plain-name matrix   (MRT_MATRIX=1) generator-mode/precision matrix: ms per
//        stage, RSS, load time, exactness and dyn8 token agreement
//   --plain-name 'A/B'   (MRT_AB=1) writes ab_<fp32|dyn8>_<mode>_<prompt>.wav
//
// Writes tools/mrt/.out/render_jazz_piano_trio.wav (48 kHz stereo, 16-bit).
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ai_litert/core/inference/inference_options.dart';
import 'package:ai_litert/core/inference/inference_worker.dart';
import 'package:ai_litert/core/metrics/run_metrics.dart';
import 'package:ai_litert/features/music/engine/conditioning.dart';
import 'package:ai_litert/features/music/engine/mrt_engine.dart';
import 'package:ai_litert/features/music/engine/mrt_tasks.dart';
import 'package:ai_litert/features/music/engine/wav_writer.dart';
import 'package:ai_litert/features/music/musiccoca/musiccoca.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path/path.dart' as p;

const dirDefine = String.fromEnvironment('MRT_DIR', defaultValue: '');
const mcDirDefine = String.fromEnvironment('MRT_MC_DIR', defaultValue: '');
const secondsDefine = int.fromEnvironment('MRT_SECONDS', defaultValue: 4);
const temporalDefine = String.fromEnvironment(
  'MRT_TEMPORAL',
  defaultValue: 'gpu',
);
const depthDefine = String.fromEnvironment('MRT_DEPTH', defaultValue: 'cpu');
const decoderDefine = String.fromEnvironment(
  'MRT_DECODER',
  defaultValue: 'gpu',
);

/// Comma-separated seeds: renders each (4 s) to blip_dart_seedN.wav with a
/// JSON dump of tokens/settings/codes for tools/mrt/engine_frames.py.
const seedsDefine = String.fromEnvironment('MRT_SEEDS', defaultValue: '');
const tagDefine = String.fromEnvironment('MRT_TAG', defaultValue: 'dart');
const fadeDefine = int.fromEnvironment('MRT_FADE', defaultValue: 1920);

// Environment variables, not dart-defines: the Windows build directory is shared,
// so a stale binary built with other defines can be what actually runs.
final matrixDefine = Platform.environment['MRT_MATRIX'] ?? '0';
final abDefine = Platform.environment['MRT_AB'] ?? '0';
const fusedDefine = String.fromEnvironment('MRT_FUSED', defaultValue: 'cpu');

AcceleratorKind accel(String s) =>
    s == 'gpu' ? AcceleratorKind.gpu : AcceleratorKind.cpu;

final home =
    Platform.environment['USERPROFILE'] ?? Platform.environment['HOME']!;

// ignore: avoid_print
void log(Object? m) => print('$m');

class Render {
  Render(this.stats, this.pcm, this.seconds);
  final RenderStats stats;
  final Float32List pcm; // interleaved
  final double seconds;
}

Future<Render> render(
  InferenceWorker worker,
  RenderMusicTask task, {
  String? wavPath,
}) async {
  final chunks = <Float32List>[];
  final writer = wavPath == null ? null : StereoWavWriter(wavPath);
  final stats = await worker.run(
    task,
    onProgress: (m) {
      if (m is MusicAudioChunk) {
        final c = m.materialize();
        chunks.add(c);
        writer?.add(c);
      }
    },
  );
  writer?.close();
  final n = chunks.fold<int>(0, (a, c) => a + c.length);
  final pcm = Float32List(n);
  var o = 0;
  for (final c in chunks) {
    pcm.setAll(o, c);
    o += c.length;
  }
  return Render(stats, pcm, n / 2 / mrtSampleRate);
}

void report(String label, LoadInfo info, RenderStats s) {
  log(
    '[$label] ${info.optionsSummary}; ${info.actual.join(', ')}\n'
    '  load ${info.loadMs.round()} ms, warmup ${info.warmupMs.round()} ms, '
    'RSS +${formatBytes(info.rssDeltaBytes)} at load\n'
    '  per frame (median ms): temporal ${s.temporalMs.toStringAsFixed(1)}, '
    'depth x12 ${s.depthMs.toStringAsFixed(1)}, '
    'sampling ${s.sampleMs.toStringAsFixed(2)}, '
    'decoder ${s.decoderMs.toStringAsFixed(1)}, '
    'total ${s.frameMs.toStringAsFixed(1)} (budget 40)\n'
    '  ${s.frames} frames in ${(s.wallMs / 1000).toStringAsFixed(1)} s '
    '= ${s.realtimeFactor.toStringAsFixed(2)}x realtime; '
    'RSS peak during render ${formatBytes(s.rssPeakBytes)} '
    '(+${formatBytes(s.rssGrowthBytes)} over load)',
  );
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  final modelDir = p.absolute(
    dirDefine.isEmpty ? p.join('tools', 'mrt', '.out') : dirDefine,
  );
  final paths = MrtModelPaths(
    dir: modelDir,
    musicCocaDir: mcDirDefine.isEmpty
        ? p.join(home, '.litert-lm', 'models', 'mrt2-small', 'musiccoca')
        : mcDirDefine,
  );
  final ready = [
    for (final f in [paths.temporal, paths.depth, paths.fused, paths.decoder])
      File(p.join(paths.dir, f)).existsSync(),
  ].every((e) => e);

  test(
    'renders Jazz Piano Trio; split is deterministic and equals fused',
    () async {
      final worker = await InferenceWorker.spawn();
      addTearDown(worker.dispose);
      final slots = [const PromptSlot.text('Jazz Piano Trio', 1)];
      const settings = MrtSettings(
        temperature: 1.0,
        topK: 100,
        cfgStyle: 1.6,
        cfgNotes: 2.4,
        cfgDrums: 4.0,
      );

      final split = MrtOptions(
        mode: MrtGeneratorMode.split,
        precision: MrtPrecision.fp32,
        temporal: accel(temporalDefine),
        depth: accel(depthDefine),
        decoder: accel(decoderDefine),
      );
      final load = await worker.run(LoadMrtTask(paths, split));
      final out = p.join(modelDir, 'render_jazz_piano_trio.wav');
      final task = RenderMusicTask(
        slots: slots,
        seconds: secondsDefine.toDouble(),
        settings: settings,
        seed: 1234,
        collectCodes: true,
      );
      final a = await render(worker, task, wavPath: out);
      report('split', load, a.stats);
      log('  wrote $out');

      // Audio sanity.
      expect(a.seconds, closeTo(secondsDefine, 0.05));
      var peak = 0.0, sq = 0.0;
      for (final v in a.pcm) {
        expect(v.isFinite, isTrue);
        peak = math.max(peak, v.abs());
        sq += v * v;
      }
      final rms = math.sqrt(sq / a.pcm.length);
      log(
        '  peak ${peak.toStringAsFixed(3)}, rms ${rms.toStringAsFixed(4)} '
        '(${(20 * math.log(rms) / math.ln10).toStringAsFixed(1)} dBFS)',
      );
      expect(rms, greaterThan(1e-3), reason: 'silent output');

      // A reset replays the same music for the same seed.
      final b = await render(worker, task);
      expect(b.stats.codes, a.stats.codes, reason: 'not deterministic');
      expect(b.pcm, a.pcm);

      // Split vs fused with identical Gumbel noise. Both on the CPU by
      // default so only the graph arrangement differs.
      final cpuSplit = MrtOptions(
        mode: MrtGeneratorMode.split,
        precision: MrtPrecision.fp32,
        temporal: AcceleratorKind.cpu,
        depth: AcceleratorKind.cpu,
        decoder: AcceleratorKind.cpu,
      );
      final parityTask = RenderMusicTask(
        slots: slots,
        seconds: 2,
        settings: settings,
        seed: 99,
        collectCodes: true,
      );
      await worker.run(LoadMrtTask(paths, cpuSplit));
      final s = await render(worker, parityTask);
      await worker.run(
        LoadMrtTask(
          paths,
          cpuSplit.copyWith(
            mode: MrtGeneratorMode.depthFrame,
            depthFrame: AcceleratorKind.cpu,
          ),
        ),
      );
      final df = await render(worker, parityTask);
      log(
        'split vs depth_frame codes: '
        '${df.stats.codes.indexed.where((e) => e.$2 == s.stats.codes[e.$1]).length}'
        '/${s.stats.codes.length} identical',
      );
      expect(df.stats.codes, s.stats.codes, reason: 'depth_frame differs');
      final fusedLoad = await worker.run(
        LoadMrtTask(
          paths,
          MrtOptions(
            mode: MrtGeneratorMode.fused,
            precision: MrtPrecision.fp32,
            fused: accel(fusedDefine),
            decoder: AcceleratorKind.cpu,
          ),
        ),
      );
      final f = await render(worker, parityTask);
      report('fused', fusedLoad, f.stats);
      final n = s.stats.codes.length;
      expect(f.stats.codes.length, n);
      var same = 0, firstDiff = -1;
      for (var i = 0; i < n; i++) {
        if (s.stats.codes[i] == f.stats.codes[i]) {
          same++;
        } else if (firstDiff < 0) {
          firstDiff = i;
        }
      }
      log(
        'split vs fused codes: $same/$n identical'
        '${firstDiff < 0 ? '' : ' (first difference at frame ${firstDiff ~/ 12} level ${firstDiff % 12})'}',
      );
      expect(same, n, reason: 'fused and split codes differ');

      await worker.run(const UnloadModelTask());
      final unloaded = ProcessInfo.currentRss;
      log('RSS after unload ${formatBytes(unloaded)}');
    },
    skip: ready
        ? null
        : 'model files missing in $modelDir: ${[paths.temporal, paths.depth, paths.fused, paths.decoder].where((f) => !File(p.join(paths.dir, f)).existsSync())}',
    timeout: const Timeout(Duration(minutes: 30)),
  );

  test(
    'dump seeds for cross-checks',
    () async {
      final worker = await InferenceWorker.spawn();
      addTearDown(worker.dispose);
      final load = await worker.run(
        LoadMrtTask(
          paths,
          MrtOptions(
            mode: MrtGeneratorMode.split,
            precision: MrtPrecision.fp32,
            temporal: accel(temporalDefine),
            depth: accel(depthDefine),
            decoder: accel(decoderDefine),
          ),
        ),
      );
      log('loaded: ${load.actual.join(', ')}');
      const settings = MrtSettings(
        temperature: 1.0,
        topK: 100,
        cfgStyle: 1.6,
        cfgNotes: 2.4,
        cfgDrums: 4.0,
      );
      for (final seed in seedsDefine.split(',').map(int.parse)) {
        final r = await render(
          worker,
          RenderMusicTask(
            slots: [const PromptSlot.text('Jazz Piano Trio', 1)],
            seconds: 4,
            settings: settings,
            seed: seed,
            collectCodes: true,
            fadeInSamples: fadeDefine,
          ),
          wavPath: p.join(modelDir, 'blip_${tagDefine}_seed$seed.wav'),
        );
        File(
          p.join(modelDir, 'engine_dump_${tagDefine}_seed$seed.json'),
        ).writeAsStringSync(
          jsonEncode({
            'seed': seed,
            'style': r.stats.style.toList(),
            'temperature': settings.temperature,
            'top_k': settings.topK,
            'cfg': [settings.cfgStyle, settings.cfgNotes, settings.cfgDrums],
            'fade_in_samples': fadeDefine,
            'codes': r.stats.codes.toList(),
          }),
        );
        log(
          'seed $seed: ${r.stats.frames} frames, ${r.stats.frameMs} ms/frame',
        );
      }
    },
    skip: seedsDefine.isEmpty ? 'set --dart-define=MRT_SEEDS=1,2,3' : null,
    timeout: const Timeout(Duration(minutes: 30)),
  );

  test(
    'matrix',
    () async {
      final worker = await InferenceWorker.spawn();
      addTearDown(worker.dispose);
      final slots = [const PromptSlot.text('Jazz Piano Trio', 1)];
      const settings = MrtSettings(cfgStyle: 1.6, cfgNotes: 2.4, cfgDrums: 4.0);
      MrtOptions o(MrtGeneratorMode m, MrtPrecision pr, {bool decGpu = true}) =>
          MrtOptions(
            mode: m,
            precision: pr,
            decoder: decGpu ? AcceleratorKind.gpu : AcceleratorKind.cpu,
          );
      final configs = <(String, MrtOptions)>[
        ('split fp32', o(MrtGeneratorMode.split, MrtPrecision.fp32)),
        ('depth_frame fp32', o(MrtGeneratorMode.depthFrame, MrtPrecision.fp32)),
        ('fused fp32', o(MrtGeneratorMode.fused, MrtPrecision.fp32)),
        ('split dyn8', o(MrtGeneratorMode.split, MrtPrecision.dyn8)),
        ('depth_frame dyn8', o(MrtGeneratorMode.depthFrame, MrtPrecision.dyn8)),
        ('fused dyn8', o(MrtGeneratorMode.fused, MrtPrecision.dyn8)),
      ];
      final free = <String, Int32List>{};
      for (final (name, opt) in configs) {
        try {
          var load = await worker.run(LoadMrtTask(paths, opt));
          final r = await render(
            worker,
            RenderMusicTask(
              slots: slots,
              seconds: 4,
              settings: settings,
              seed: 1,
              collectCodes: true,
            ),
          );
          report(name, load, r.stats);
          free[name] = r.stats.codes;
        } catch (e) {
          log('[$name] FAILED: ${'$e'.split('\n').first}');
        }
      }

      double agree(Int32List a, Int32List b) {
        var same = 0;
        final n = math.min(a.length, b.length);
        for (var i = 0; i < n; i++) {
          if (a[i] == b[i]) same++;
        }
        return same / n;
      }

      log(
        '\nfree-running code agreement vs "split fp32" (same seed and noise):',
      );
      final ref = free['split fp32'];
      for (final e in free.entries) {
        if (ref == null || e.key == 'split fp32') continue;
        final a = e.value;
        var first = -1;
        for (var i = 0; i < math.min(a.length, ref.length); i++) {
          if (a[i] != ref[i]) {
            first = i;
            break;
          }
        }
        log(
          '  ${e.key}: ${(100 * agree(a, ref)).toStringAsFixed(2)}% of codes'
          '${first < 0 ? ' (identical)' : ', first difference at frame ${first ~/ 12} level ${first % 12}'}',
        );
      }

      // Teacher forced: every variant sees the fp32 reference's previous
      // frame, so one disagreement cannot snowball.
      if (ref != null) {
        log(
          '\nteacher-forced token agreement vs "split fp32" (${ref.length ~/ 12} frames):',
        );
        for (final (name, opt) in configs) {
          if (name == 'split fp32') continue;
          try {
            await worker.run(LoadMrtTask(paths, opt));
            final r = await render(
              worker,
              RenderMusicTask(
                slots: slots,
                seconds: 2,
                settings: settings,
                seed: 1,
                collectCodes: true,
                teacherCodes: ref,
              ),
            );
            log(
              '  $name: ${(100 * agree(r.stats.codes, ref)).toStringAsFixed(2)}%',
            );
          } catch (e) {
            log('  $name: FAILED ${'$e'.split('\n').first}');
          }
        }
      }
    },
    skip: matrixDefine == '1' && ready ? null : 'set MRT_MATRIX=1',
    timeout: const Timeout(Duration(minutes: 60)),
  );

  test(
    'A/B',
    () async {
      final worker = await InferenceWorker.spawn();
      addTearDown(worker.dispose);
      const settings = MrtSettings(cfgStyle: 1.6, cfgNotes: 2.4, cfgDrums: 4.0);
      for (final mode in [
        MrtGeneratorMode.depthFrame,
        MrtGeneratorMode.fused,
      ]) {
        for (final pr in MrtPrecision.values) {
          try {
            await worker.run(
              LoadMrtTask(paths, MrtOptions(mode: mode, precision: pr)),
            );
          } catch (e) {
            log(
              '${mode.name} ${pr.name}: load FAILED ${'$e'.split('\n').first}',
            );
            continue;
          }
          for (final (tag, text) in [
            ('jazz', 'Jazz Piano Trio'),
            ('ambient', 'Dreamy Ambient Pads'),
          ]) {
            final path = p.join(
              modelDir,
              'ab_${pr.name}_${mode.name}_$tag.wav',
            );
            final r = await render(
              worker,
              RenderMusicTask(
                slots: [PromptSlot.text(text, 1)],
                seconds: 8,
                settings: settings,
                seed: 7,
              ),
              wavPath: path,
            );
            log('wrote $path (${r.stats.frameMs.toStringAsFixed(1)} ms/frame)');
          }
        }
      }
    },
    skip: abDefine == '1' && ready ? null : 'set MRT_AB=1',
    timeout: const Timeout(Duration(minutes: 60)),
  );

  test(
    'logit divergence',
    () async {
      final worker = await InferenceWorker.spawn();
      addTearDown(worker.dispose);
      const settings = MrtSettings(cfgStyle: 1.6, cfgNotes: 2.4, cfgDrums: 4.0);
      const frames = 101;
      MrtOptions o(MrtPrecision pr, AcceleratorKind temporal) => MrtOptions(
        mode: MrtGeneratorMode.split,
        precision: pr,
        temporal: temporal,
        decoder: AcceleratorKind.cpu,
      );
      for (final text in ['Jazz Piano Trio', 'Dreamy Ambient Pads']) {
        final slots = [PromptSlot.text(text, 1)];
        Future<ProbeResult> probe(MrtOptions opt, Int32List? teacher) async {
          await worker.run(LoadMrtTask(paths, opt));
          return worker.run(
            ProbeLogitsTask(
              slots: slots,
              frames: frames,
              settings: settings,
              seed: 1,
              teacherCodes: teacher,
            ),
          );
        }

        final ref = await probe(
          o(MrtPrecision.fp32, AcceleratorKind.gpu),
          null,
        );
        final cpu = await probe(
          o(MrtPrecision.fp32, AcceleratorKind.cpu),
          ref.codes,
        );
        final dyn = await probe(
          o(MrtPrecision.dyn8, AcceleratorKind.gpu),
          ref.codes,
        );
        log(
          '\n=== $text: split depth_step, teacher-forced with fp32-GPU codes',
        );
        logDivergence('fp32 GPU vs fp32 CPU (noise floor)', ref, cpu, settings);
        logDivergence('fp32 GPU vs dyn8', ref, dyn, settings);
      }
    },
    skip: Platform.environment['MRT_KL'] == '1' && ready
        ? null
        : 'set MRT_KL=1',
    timeout: const Timeout(Duration(minutes: 60)),
  );
}

/// Post-top-k, temperature-scaled sampling distribution of one level.
Float64List sampling(Float32List all, int offset, double temp, int topK) {
  const n = 1024;
  final sorted = Float32List.fromList(all.sublist(offset, offset + n))..sort();
  final kth = sorted[n - topK];
  final p = Float64List(n);
  var max = double.negativeInfinity;
  for (var i = 0; i < n; i++) {
    if (all[offset + i] >= kth) max = math.max(max, all[offset + i]);
  }
  var sum = 0.0;
  for (var i = 0; i < n; i++) {
    final c = all[offset + i];
    if (c < kth) continue;
    p[i] = math.exp((c - max) / temp);
    sum += p[i];
  }
  for (var i = 0; i < n; i++) {
    p[i] /= sum;
  }
  return p;
}

void logDivergence(String name, ProbeResult a, ProbeResult b, MrtSettings s) {
  const eps = 1e-9;
  final frames = a.logits.length ~/ (12 * 1024);
  final klSum = Float64List(12),
      tvSum = Float64List(12),
      hSum = Float64List(12),
      lpOwn = Float64List(12),
      lpOther = Float64List(12),
      outside = Float64List(12),
      top1 = Float64List(12),
      maxAbs = Float64List(12);
  for (var f = 0; f < frames; f++) {
    for (var l = 0; l < 12; l++) {
      final off = (f * 12 + l) * 1024;
      final p = sampling(a.logits, off, s.temperature, s.topK);
      final q = sampling(b.logits, off, s.temperature, s.topK);
      var kl = 0.0, tv = 0.0, h = 0.0, ia = 0, ib = 0;
      for (var i = 0; i < 1024; i++) {
        if (p[i] > 0) {
          kl += p[i] * (math.log(p[i]) - math.log(math.max(q[i], eps)));
          h -= p[i] * math.log(p[i]);
        }
        tv += (p[i] - q[i]).abs() / 2;
        if (p[i] > p[ia]) ia = i;
        if (q[i] > q[ib]) ib = i;
        maxAbs[l] = math.max(
          maxAbs[l],
          (a.logits[off + i] - b.logits[off + i]).abs(),
        );
      }
      klSum[l] += kl;
      tvSum[l] += tv;
      hSum[l] += h;
      top1[l] += ia == ib ? 1 : 0;
      lpOwn[l] += math.log(p[ia]);
      if (p[ib] > 0) {
        lpOther[l] += math.log(p[ib]);
      } else {
        lpOther[l] += math.log(eps);
        outside[l]++;
      }
    }
  }
  String f3(double v) => v.toStringAsFixed(3);
  log('\n$name ($frames frames)');
  log(
    'lvl  H(fp32)  KL     TV     top1%   logp(argmax fp32)  logp(argmax other)  outside-topk  max|dlogit|',
  );
  var tk = 0.0, tt = 0.0, th = 0.0, t1 = 0.0, to = 0.0, tp = 0.0;
  for (var l = 0; l < 12; l++) {
    log(
      '${'$l'.padLeft(3)}  ${f3(hSum[l] / frames)}   ${f3(klSum[l] / frames)}  '
      '${f3(tvSum[l] / frames)}  ${(100 * top1[l] / frames).toStringAsFixed(1).padLeft(5)}   '
      '${f3(lpOwn[l] / frames)}             ${f3(lpOther[l] / frames)}              '
      '${outside[l].toInt()}            ${f3(maxAbs[l])}',
    );
    tk += klSum[l];
    tt += tvSum[l];
    th += hSum[l];
    t1 += top1[l];
    to += lpOther[l] - lpOwn[l];
    tp += outside[l];
  }
  final n = frames * 12;
  log(
    'all  H ${f3(th / n)}  KL ${f3(tk / n)}  TV ${f3(tt / n)}  top1 ${(100 * t1 / n).toStringAsFixed(1)}%  '
    'mean logp loss of other argmax ${f3(to / n)}  outside-topk ${tp.toInt()}/$n',
  );
}
