// MusicCoCa on the real LiteRT runtime:
//
//   flutter test integration_test/music_musiccoca_test.dart -d windows
//       [--dart-define=MC_GPU=text_encoder,mapper,...]   (graphs on the GPU
//        in the parity pass; default none)
//       [--dart-define=MC_BENCH=1]       (per-graph CPU vs GPU timings)
//
// Needs ~/.litert-lm/models/mrt2-small/musiccoca/* (Google's MusicCoCa
// files) and test/goldens/music/ (tools/mrt/musiccoca_ref.py).
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ai_litert/core/inference/inference_options.dart';
import 'package:ai_litert/core/inference/inference_worker.dart';
import 'package:ai_litert/core/litert/compiled_graph.dart';
import 'package:ai_litert/core/metrics/run_metrics.dart';
import 'package:ai_litert/features/music/musiccoca/musiccoca.dart';
import 'package:ai_litert/features/music/musiccoca/musiccoca_tasks.dart';
import 'package:ai_litert/features/music/musiccoca/numpy_random_state.dart';
import 'package:ai_litert/features/tts/engines/graph.dart';
import 'package:ai_litert/features/tts/text/npy.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path/path.dart' as p;

const gpuDefine = String.fromEnvironment('MC_GPU');
const benchDefine = String.fromEnvironment('MC_BENCH');

final home =
    Platform.environment['USERPROFILE'] ?? Platform.environment['HOME']!;
final dir = p.join(home, '.litert-lm', 'models', 'mrt2-small', 'musiccoca');
const goldens = 'test/goldens/music';

double cosine(List<double> a, List<double> b) {
  var d = 0.0, na = 0.0, nb = 0.0;
  for (var i = 0; i < a.length; i++) {
    d += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return d / math.sqrt(na * nb);
}

/// Mirrors `test_signal` in tools/mrt/musiccoca_ref.py.
Float32List testSignal(int n) => Float32List.fromList([
  for (var i = 0; i < n; i++)
    0.1 *
        (0.5 * ((((i * 2654435761) >> 7) & 0xffff) / 32768.0 - 1.0) +
            0.5 * ((i * 440 % 16000) / 8000.0 - 1.0)),
]);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  final meta = jsonDecode(
    File('$goldens/musiccoca.json').readAsStringSync(),
  ) as Map<String, dynamic>;
  final prompts = (meta['prompts'] as List).cast<String>();
  final raw = NpyArray.readFile('$goldens/text_raw.npy');
  final mapped = NpyArray.readFile('$goldens/text_mapped.npy');
  final audioGold = NpyArray.readFile('$goldens/audio_embeddings.npy');
  final blendGold = NpyArray.readFile('$goldens/blend_embeddings.npy');
  final caps = PlatformCaps.current();
  final cpu = InferenceOptions(
    accelerator: AcceleratorKind.cpu,
    cpuThreads: math.min(8, caps.maxThreads),
  );
  final gpuGraphs = {
    for (final n in gpuDefine.split(',').where((s) => s.isNotEmpty))
      MusicCocaGraph.values.byName(n),
  };
  final options = gpuGraphs.isEmpty
      ? cpu
      : cpu.copyWith(accelerator: AcceleratorKind.gpu);

  test('text, audio and blend parity with the Python reference', () {
    final rss = RssSampler()..start();
    final mc = MusicCoca.load(dir, options, gpu: gpuGraphs);
    try {
      mc.warmUp();
      // ignore: avoid_print
      print('resident graphs: ${mc.accelerators}');

      for (var i = 0; i < prompts.length; i++) {
        final label = 'prompt $i "${prompts[i].replaceAll('\n', ' ')}"';
        expect(
          mc.textIds(prompts[i]),
          (meta['ids'][i] as List).cast<int>(),
          reason: label,
        );
        final r = mc.embedTextRaw(prompts[i]);
        expect(
          cosine(r, raw.row(i)),
          greaterThanOrEqualTo(0.999),
          reason: 'raw $label',
        );
        final e = mc.embedText(prompts[i]);
        expect(
          cosine(e, mapped.row(i)),
          greaterThanOrEqualTo(0.999),
          reason: 'mapped $label',
        );
        expect(
          mc.tokenize(Float32List.fromList(mapped.row(i))),
          (meta['text_tokens'][i] as List).cast<int>(),
          reason: 'quantizer on golden embedding, $label',
        );
        expect(
          mc.tokenize(e),
          (meta['text_tokens'][i] as List).cast<int>(),
          reason: 'tokens $label',
        );
      }

      final short = mc.embedAudio(testSignal(24000), key: 'short');
      expect(cosine(short, audioGold.row(0)), greaterThanOrEqualTo(0.999));
      expect(mc.tokenize(short), (meta['audio_tokens'][0] as List).cast<int>());
      final long = mc.embedAudio(testSignal(192000), key: 'long');
      expect(cosine(long, audioGold.row(1)), greaterThanOrEqualTo(0.999));
      expect(mc.tokenize(long), (meta['audio_tokens'][1] as List).cast<int>());

      final blends = meta['blends'] as Map<String, dynamic>;
      final text013 = mc.resolve([
        PromptSlot.text(prompts[0], 0.5),
        PromptSlot.text(prompts[1], 0.3),
        PromptSlot.text(prompts[3], 0.2),
        const PromptSlot.empty(),
      ]);
      expect(
        text013.tokens,
        (blends['text0+text1+text3']['tokens'] as List).cast<int>(),
      );
      expect(
        cosine(text013.blended, blendGold.row(0)),
        greaterThanOrEqualTo(0.999),
      );
      expect(text013.statuses.last, PromptStatus.idle);

      // Weights change; embeddings come from the cache (no encoder runs).
      mc.lastMs.clear();
      final audioBlend = mc.resolve([
        PromptSlot.text(prompts[0], 1),
        const PromptSlot.audio('short', 3),
      ]);
      expect(mc.lastMs.keys, ['quantizer']);
      expect(
        audioBlend.tokens,
        (blends['text0+audio_short']['tokens'] as List).cast<int>(),
      );
      expect(
        cosine(audioBlend.blended, blendGold.row(1)),
        greaterThanOrEqualTo(0.999),
      );

      final bad = mc.resolve([
        const PromptSlot.audio('missing', 1),
        PromptSlot.text(prompts[0], 1),
      ]);
      expect(bad.statuses, [PromptStatus.error, PromptStatus.ok]);
      expect(bad.tokens, (meta['text_tokens'][0] as List).cast<int>());
    } finally {
      mc.close();
      final (before, peak, after) = rss.stop();
      // ignore: avoid_print
      print(
        'RSS before ${formatBytes(before)} peak ${formatBytes(peak)} '
        'after ${formatBytes(after)}',
      );
    }
  });

  test('worker tasks load, resolve and free', () async {
    final worker = await InferenceWorker.spawn();
    try {
      final info = await worker.run(LoadMusicCocaTask(dir, options));
      // ignore: avoid_print
      print(
        'load ${info.loadMs.round()} ms, warm-up ${info.warmupMs.round()} ms, '
        'RSS +${formatBytes(info.rssDeltaBytes)}',
      );
      final seen = <(int, PromptStatus)>[];
      final r = await worker.run(
        ResolvePromptsTask([
          PromptSlot.text(prompts[1], 1),
          PromptSlot.audio('a', 1, audio: testSignal(24000)),
        ]),
        onProgress: (m) => seen.add(m as (int, PromptStatus)),
      );
      expect(r.tokens, hasLength(12));
      expect(r.statuses, [PromptStatus.ok, PromptStatus.ok]);
      expect(seen, contains((1, PromptStatus.encoding)));
      await worker.run(const UnloadModelTask());
    } finally {
      await worker.dispose();
    }
  });

  test(
    'per-graph CPU vs GPU timing',
    () {
      final mc = MusicCoca.load(dir, cpu, gpu: {});
      final ids = mc.textIds(prompts[0]);
      final mapperIn = <TypedData>[
        Float32List.fromList(raw.row(0)),
        NumpyRandomState(0).randn(768),
      ];
      mc.close();
      final signal = Float32List.fromList(
        MusicCoca.clips(testSignal(24000))[0],
      );
      final textIds = Int32List(128)..setAll(0, ids);
      final pads = Float32List(128)..fillRange(0, 128, 1.0);
      pads.fillRange(0, ids.length, 0.0);
      Float32List? features;

      // ignore: avoid_print
      print(
        'graph | accel | open ms | 1st ms | avg ms | RSS after open | peak | match vs CPU',
      );
      for (final g in MusicCocaGraph.values) {
        final inputs = switch (g) {
          MusicCocaGraph.textEncoder => <TypedData>[textIds, pads],
          MusicCocaGraph.mapper => mapperIn,
          MusicCocaGraph.quantizer => <TypedData>[
            Float32List.fromList(mapped.row(0)),
          ],
          MusicCocaGraph.audioPreprocessor => <TypedData>[signal],
          MusicCocaGraph.musicEncoder => <TypedData>[features!],
        };
        List<TypedData>? cpuOut;
        for (final gpu in [false, true]) {
          final opts = gpu
              ? cpu.copyWith(accelerator: AcceleratorKind.gpu)
              : cpu;
          final sampler = RssSampler(interval: const Duration(milliseconds: 20))
            ..start();
          LiteRtGraph? graph;
          try {
            var sw = Stopwatch()..start();
            graph = LiteRtGraph.open(
              p.join(dir, g.file),
              opts,
              accelerate: gpu,
            );
            final openMs = sw.elapsedMicroseconds / 1000;
            final afterOpen = RssSampler.current - sampler.before;
            final sig = graph.sig();
            for (var i = 0; i < inputs.length; i++) {
              sig.inputAt(i).setTo(inputs[i]);
            }
            sw = Stopwatch()..start();
            sig.invoke();
            final firstMs = sw.elapsedMicroseconds / 1000;
            const runs = 5;
            sw = Stopwatch()..start();
            for (var k = 0; k < runs; k++) {
              sig.invoke();
            }
            final avgMs = sw.elapsedMicroseconds / 1000 / runs;
            final out = [
              for (var i = 0; i < sig.outputNames.length; i++)
                sig.outputAt(i).dtype == GraphDType.int32
                    ? Int32List.fromList(sig.outputAt(i).asInt32View())
                    : Float32List.fromList(sig.outputAt(i).asFloat32View()),
            ];
            String match = 'n/a';
            if (!gpu) {
              cpuOut = out;
              if (g == MusicCocaGraph.audioPreprocessor) {
                features = out[0] as Float32List;
              }
            } else if (out[0] is Int32List) {
              match =
                  'tokens equal: ${_listEq(out[0] as Int32List, cpuOut![0] as Int32List)}';
            } else {
              match =
                  'cos ${cosine(out[0] as Float32List, cpuOut![0] as Float32List).toStringAsFixed(6)}';
            }
            final (_, peak, _) = sampler.stop();
            // ignore: avoid_print
            print(
              '${g.name} | ${graph.accelerator} | ${openMs.round()} | '
              '${firstMs.toStringAsFixed(1)} | ${avgMs.toStringAsFixed(1)} | '
              '${formatBytes(afterOpen)} | ${formatBytes(peak - sampler.before)} | $match',
            );
          } catch (e) {
            sampler.stop();
            // ignore: avoid_print
            print('${g.name} | ${gpu ? 'GPU' : 'CPU'} | FAILED: $e');
            if (!gpu) rethrow;
          } finally {
            graph?.close();
            CompiledGraph.releaseEnvironment();
          }
        }
      }
    },
    skip: benchDefine.isEmpty ? 'set --dart-define=MC_BENCH=1' : null,
    timeout: const Timeout(Duration(minutes: 15)),
  );
}

bool _listEq(List<int> a, List<int> b) {
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return a.length == b.length;
}
