// WebGPU placement and numerics of many small graphs in one run:
//
//   flutter test integration_test/music_op_probe_test.dart -d windows
//       --dart-define=PROBE_DIR=C:/path/to/tflite/dir [--dart-define=PROBE_ONLY=a,b]
//
// Prints `PROBE name -> <label> cos=<GPU vs CPU> maxabs=<..> ms=<GPU median>`.
import 'dart:io';
import 'dart:math' as math;

import 'package:ai_litert/core/litert/compiled_graph.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const probeDir = String.fromEnvironment('PROBE_DIR');
const probeOnly = String.fromEnvironment('PROBE_ONLY');

List<List<double>> run(CompiledGraph g, int runs, List<double> times) {
  final sig = g.signature(null);
  for (var i = 0; i < sig.inputNames.length; i++) {
    final t = sig.inputAt(i);
    final rng = math.Random(i);
    final n = t.spec.elements;
    switch (t.dtype) {
      case GraphDType.float32:
        final v = t.asFloat32View();
        for (var k = 0; k < n; k++) {
          v[k] = (rng.nextDouble() - 0.5);
        }
      case GraphDType.int32:
        final v = t.asInt32View();
        for (var k = 0; k < n; k++) {
          v[k] = rng.nextInt(12);
        }
      case GraphDType.int64:
        final v = t.asInt64View();
        for (var k = 0; k < n; k++) {
          v[k] = rng.nextInt(12);
        }
      default:
        break;
    }
  }
  sig.invoke();
  for (var r = 0; r < runs; r++) {
    final s = Stopwatch()..start();
    sig.invoke();
    times.add(s.elapsedMicroseconds / 1000);
  }
  return [
    for (var i = 0; i < sig.outputNames.length; i++)
      switch (sig.outputAt(i).dtype) {
        GraphDType.float32 => List<double>.of(sig.outputAt(i).asFloat32View()),
        GraphDType.int32 => [
          for (final v in sig.outputAt(i).asInt32View()) v.toDouble(),
        ],
        _ => <double>[],
      },
  ];
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  test('op probes', () {
    final only = probeOnly.isEmpty ? null : probeOnly.split(',');
    final files =
        Directory(probeDir)
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.tflite'))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path));
    for (final f in files) {
      final name = f.uri.pathSegments.last.replaceAll('.tflite', '');
      if (only != null && !only.contains(name)) continue;
      // ignore: avoid_print
      print('PROBE $name: start');
      try {
        final cpu = CompiledGraph.open(
          f.path,
          const GraphConfig(gpu: false, fp16: false, cpuFallback: true),
        );
        final ref = run(cpu, 1, []);
        cpu.close();
        // ignore: avoid_print
        print('PROBE $name: cpu done, opening gpu');
        final g = CompiledGraph.open(
          f.path,
          const GraphConfig(gpu: true, fp16: false, cpuFallback: true),
        );
        final label = g.acceleratorLabel;
        final times = <double>[];
        final out = run(g, 10, times);
        g.close();
        var dot = 0.0, nr = 0.0, ng = 0.0, maxAbs = 0.0;
        for (var o = 0; o < ref.length; o++) {
          for (var i = 0; i < ref[o].length; i++) {
            final a = ref[o][i], b = out[o][i];
            dot += a * b;
            nr += a * a;
            ng += b * b;
            maxAbs = b.isNaN ? double.nan : math.max(maxAbs, (a - b).abs());
          }
        }
        times.sort();
        final cos = nr == 0 || ng == 0
            ? (nr == ng ? 1.0 : 0.0)
            : dot / math.sqrt(nr * ng);
        // ignore: avoid_print
        print(
          'PROBE $name -> $label cos=${cos.toStringAsFixed(6)} '
          'maxabs=${maxAbs.toStringAsExponential(2)} ms=${times[times.length ~/ 2].toStringAsFixed(2)}',
        );
      } catch (e) {
        // ignore: avoid_print
        print('PROBE $name -> ERROR ${e.toString().split('\n').first}');
      }
    }
    CompiledGraph.releaseEnvironment();
  }, timeout: const Timeout(Duration(minutes: 20)));
}
