// Generic graph benchmark on the real LiteRT runtime (CPU vs WebGPU):
//
//   flutter test integration_test/music_graph_bench_test.dart -d windows
//       --dart-define=BENCH_MODEL=C:/path/graph.tflite
//       [--dart-define=BENCH_SIG=serving_default]
//       [--dart-define=BENCH_CONFIGS=cpu,gpu32,gpu16]  (default all three)
//       [--dart-define=BENCH_RUNS=30]        (timed single-shot invokes)
//       [--dart-define=BENCH_LOOP=60]        (recurrent steps, 5 more warm-up)
//       [--dart-define=BENCH_INT_MAX=1024]   (int inputs drawn from 0..max-1)
//       [--dart-define=BENCH_CONST=valid=1,x=0.5]  (fixed values by input name or #index)
//       [--dart-define=BENCH_STATE_IN=2]     (index of first state input;
//        default: first input whose name contains "state")
//       [--dart-define=BENCH_STATE_COUNT=18] (default: all inputs from there)
//       [--dart-define=BENCH_STATE_OUT=1]    (index of first state output;
//        default: the last BENCH_STATE_COUNT outputs)
//       [--dart-define=BENCH_FALLBACK=0]     (fail GPU if any op is on the CPU)
//       [--dart-define=BENCH_THREADS=8]
//
// State inputs are zero; state outputs feed the same-position state inputs
// on each recurrent step, either through the host or kept on the device.
import 'dart:ffi';
import 'dart:io';
import 'dart:math' as math;

import 'package:ai_litert/core/litert/compiled_graph.dart';
import 'package:ai_litert/core/metrics/run_metrics.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const modelDefine = String.fromEnvironment('BENCH_MODEL');
const sigDefine = String.fromEnvironment('BENCH_SIG');
const configsDefine = String.fromEnvironment(
  'BENCH_CONFIGS',
  defaultValue: 'cpu,gpu32,gpu16',
);
const runsDefine = int.fromEnvironment('BENCH_RUNS', defaultValue: 30);
const loopDefine = int.fromEnvironment('BENCH_LOOP', defaultValue: 60);
const intMaxDefine = int.fromEnvironment('BENCH_INT_MAX', defaultValue: 1024);
const constDefine = String.fromEnvironment('BENCH_CONST');
const stateInDefine = int.fromEnvironment('BENCH_STATE_IN', defaultValue: -1);
const stateCountDefine = int.fromEnvironment(
  'BENCH_STATE_COUNT',
  defaultValue: -1,
);
const stateOutDefine = int.fromEnvironment('BENCH_STATE_OUT', defaultValue: -1);
const fallbackDefine = String.fromEnvironment(
  'BENCH_FALLBACK',
  defaultValue: '1',
);
const threadsDefine = int.fromEnvironment('BENCH_THREADS', defaultValue: 8);

const warmup = 5;

class Cmp {
  Cmp(this.maxAbs, this.cosine, this.snrDb);
  final double maxAbs, cosine, snrDb;
}

class Row {
  Row(this.name);
  final String name;
  String error = '';
  String accel = '';
  String note = '';
  int hostPairs = 0;
  double loadMs = 0;
  int rssOpen = 0, rssPeak = 0;
  List<double> single = [], staged = [], device = [];
  Cmp? singleCmp, stagedCmp, deviceCmp;
  Cmp? singleStateCmp;
}

Map<String, double> parseConsts() => {
  for (final kv in constDefine.split(',').where((s) => s.contains('=')))
    kv.split('=')[0]: double.parse(kv.split('=')[1]),
};

/// Values of one tensor as doubles, whatever its dtype.
List<double> read(GraphTensor t) {
  switch (t.dtype) {
    case GraphDType.float32:
      return List<double>.of(t.asFloat32View());
    case GraphDType.int32:
      return [for (final v in t.asInt32View()) v.toDouble()];
    case GraphDType.int64:
      return [for (final v in t.asInt64View()) v.toDouble()];
    default:
      throw UnsupportedError('dtype ${t.dtype}');
  }
}

Cmp compare(List<double> ref, List<double> got) {
  var maxAbs = 0.0, d = 0.0, nr = 0.0, ng = 0.0, ne = 0.0;
  for (var i = 0; i < ref.length; i++) {
    final e = got[i] - ref[i];
    if (e.isNaN || got[i].isNaN) return Cmp(double.nan, double.nan, double.nan);
    maxAbs = math.max(maxAbs, e.abs());
    d += ref[i] * got[i];
    nr += ref[i] * ref[i];
    ng += got[i] * got[i];
    ne += e * e;
  }
  final cos = nr == 0 || ng == 0
      ? (nr == ng ? 1.0 : 0.0)
      : d / math.sqrt(nr * ng);
  final snr = ne == 0 ? double.infinity : 10 * math.log(nr / ne) / math.ln10;
  return Cmp(maxAbs, cos, snr);
}

Cmp worst(Cmp? a, Cmp b) {
  if (a == null) return b;
  return Cmp(
    math.max(a.maxAbs, b.maxAbs),
    math.min(a.cosine, b.cosine),
    math.min(a.snrDb, b.snrDb),
  );
}

double pct(List<double> v, double q) {
  if (v.isEmpty) return double.nan;
  final s = [...v]..sort();
  return s[math.min(s.length - 1, (q * s.length).floor())];
}

String ms(List<double> v) => v.isEmpty
    ? '-'
    : '${pct(v, 0.5).toStringAsFixed(1)}/${pct(v, 0.9).toStringAsFixed(1)}';

String cmpStr(Cmp? c) => c == null
    ? '-'
    : 'abs ${c.maxAbs.toStringAsExponential(2)} cos ${c.cosine.toStringAsFixed(6)} '
          'snr ${c.snrDb.toStringAsFixed(1)}dB';

/// Deterministic inputs for step [seed]; state inputs are left untouched.
void fillInputs(GraphSignature sig, Set<int> stateIn, int seed) {
  final consts = parseConsts();
  for (var i = 0; i < sig.inputNames.length; i++) {
    if (stateIn.contains(i)) continue;
    final t = sig.inputAt(i);
    final name = t.spec.name;
    final rng = math.Random(seed * 1009 + i);
    final c = consts.entries
        .where((e) => e.key == '#$i' || name.contains(e.key))
        .firstOrNull;
    final n = t.spec.elements;
    switch (t.dtype) {
      case GraphDType.float32:
        final v = t.asFloat32View();
        for (var k = 0; k < n; k++) {
          v[k] = c != null
              ? c.value
              : name.contains('state')
              ? 0.0
              : (rng.nextDouble() - 0.5) * 0.2;
        }
      case GraphDType.int32:
        final v = t.asInt32View();
        for (var k = 0; k < n; k++) {
          v[k] = c != null ? c.value.toInt() : rng.nextInt(intMaxDefine);
        }
      case GraphDType.int64:
        final v = t.asInt64View();
        for (var k = 0; k < n; k++) {
          v[k] = c != null ? c.value.toInt() : rng.nextInt(intMaxDefine);
        }
      default:
        throw UnsupportedError('input dtype ${t.dtype}');
    }
  }
}

void zeroState(GraphSignature sig, Set<int> stateIn) {
  for (final i in stateIn) {
    final t = sig.inputAt(i);
    t.data.asTypedList(t.spec.bytes).fillRange(0, t.spec.bytes, 0);
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test(
    'graph benchmark',
    () {
      expect(modelDefine, isNotEmpty, reason: 'set --dart-define=BENCH_MODEL');
      expect(File(modelDefine).existsSync(), isTrue, reason: modelDefine);
      final rows = <Row>[];
      // CPU outputs per config kind, as the reference.
      List<List<double>>? refSingle;
      List<double>? refStaged;

      for (final cfgName in configsDefine.split(',')) {
        final gpu = cfgName.startsWith('gpu');
        final fp16 = cfgName == 'gpu16';
        final config = GraphConfig(
          gpu: gpu,
          fp16: fp16,
          cpuFallback: !gpu || fallbackDefine != '0',
          cpuThreads: threadsDefine,
        );
        final row = Row(cfgName);
        rows.add(row);
        final sampler = RssSampler(interval: const Duration(milliseconds: 20))
          ..start();
        CompiledGraph? graph;
        try {
          final sw = Stopwatch()..start();
          graph = CompiledGraph.open(modelDefine, config);
          var sig = graph.signature(sigDefine.isEmpty ? null : sigDefine);
          row.loadMs = sw.elapsedMicroseconds / 1000;
          row.rssOpen = RssSampler.current - sampler.before;
          row.accel = graph.acceleratorLabel;
          row.note = graph.note ?? '';

          final names = sig.inputNames;
          final first = stateInDefine >= 0
              ? stateInDefine
              : names.indexWhere((n) => n.contains('state'));
          final count = first < 0
              ? 0
              : stateCountDefine >= 0
              ? stateCountDefine
              : names.length - first;
          final stateIn = {for (var i = 0; i < count; i++) first + i};
          final outFirst = stateOutDefine >= 0
              ? stateOutDefine
              : sig.outputNames.length - count;
          final pairs = [
            for (var i = 0; i < count; i++)
              (sig.outputNames[outFirst + i], names[first + i]),
          ];
          if (cfgName == configsDefine.split(',').first) {
            // ignore: avoid_print
            print(
              'inputs: ${[for (var i = 0; i < names.length; i++) sig.inputAt(i).spec]}\n'
              'outputs: ${[for (var i = 0; i < sig.outputNames.length; i++) sig.outputAt(i).spec]}\n'
              'state pairs: $count (inputs from $first, outputs from $outFirst)',
            );
          }

          // Single shot, state = zeros.
          fillInputs(sig, stateIn, 0);
          sig.invoke();
          for (var k = 0; k < runsDefine; k++) {
            final s = Stopwatch()..start();
            sig.invoke();
            row.single.add(s.elapsedMicroseconds / 1000);
          }
          final outs = [
            for (var i = 0; i < sig.outputNames.length; i++)
              read(sig.outputAt(i)),
          ];
          if (cfgName == 'cpu') {
            refSingle = outs;
          } else if (refSingle != null) {
            row.singleCmp = compare(refSingle[0], outs[0]);
            Cmp? w;
            for (var i = 1; i < outs.length; i++) {
              w = worst(w, compare(refSingle[i], outs[i]));
            }
            row.singleStateCmp = w;
          }

          // Recurrent loop, state through the host.
          final steps = warmup + loopDefine;
          List<double> loop(
            GraphSignature s,
            List<double> times,
            List<(String, String)> manual,
          ) {
            final firstOut = <double>[];
            for (var k = 0; k < steps; k++) {
              fillInputs(s, stateIn, k + 1);
              final sw2 = Stopwatch()..start();
              s.invoke();
              {
                for (final (o, i) in manual) {
                  s.input(i).setTo(s.output(o).asFloat32View());
                }
              }
              if (k >= warmup) times.add(sw2.elapsedMicroseconds / 1000);
              firstOut.addAll(read(s.outputAt(0)));
            }
            return firstOut;
          }

          zeroState(sig, stateIn);
          final stagedOut = loop(sig, row.staged, pairs);
          if (cfgName == 'cpu') {
            refStaged = stagedOut;
          } else if (refStaged != null) {
            row.stagedCmp = compare(refStaged, stagedOut);
          }
          graph.close();
          graph = null;
          CompiledGraph.releaseEnvironment();

          // Recurrent loop, state kept on the device (bindState).
          graph = CompiledGraph.open(modelDefine, config);
          sig = graph.signature(sigDefine.isEmpty ? null : sigDefine);
          // Small tensors can land in host memory on one side only; those
          // pairs cannot swap buffers and go through the host.
          final linked = [
            for (final (o, i) in pairs)
              if (sig.output(o).isStaged == sig.input(i).isStaged) (o, i),
          ];
          final manual = [
            for (final p in pairs)
              if (!linked.contains(p)) p,
          ];
          if (linked.isNotEmpty) sig.bindState(linked);
          row.hostPairs = manual.length;
          final devOut = loop(sig, row.device, manual);
          if (refStaged != null && cfgName != 'cpu') {
            row.deviceCmp = compare(refStaged, devOut);
          }
        } catch (e) {
          row.error = '$e'.split('\n').first;
        } finally {
          sampler.stop();
          row.rssPeak = sampler.peak - sampler.before;
          graph?.close();
          CompiledGraph.releaseEnvironment();
        }
      }

      // ignore: avoid_print
      print('\nmodel $modelDefine, $runsDefine runs, $loopDefine loop steps');
      for (final r in rows) {
        // ignore: avoid_print
        print(
          '\n[${r.name}] ${r.error.isNotEmpty ? 'FAILED: ${r.error}' : r.accel}'
          '${r.note.isEmpty ? '' : '  note: ${r.note}'}\n'
          '  load ${r.loadMs.round()} ms, RSS +${formatBytes(r.rssOpen)} after open, '
          'peak +${formatBytes(r.rssPeak)}\n'
          '  single invoke ms median/p90: ${ms(r.single)}\n'
          '  loop via host ms median/p90: ${ms(r.staged)}\n'
          '  loop on device ms median/p90: ${ms(r.device)} (${r.hostPairs} state pairs via host)\n'
          '  vs CPU: single audio ${cmpStr(r.singleCmp)}; states ${cmpStr(r.singleStateCmp)}\n'
          '          loop host ${cmpStr(r.stagedCmp)}; loop device ${cmpStr(r.deviceCmp)}',
        );
      }
    },
    skip: modelDefine.isEmpty ? 'set --dart-define=BENCH_MODEL=...' : null,
    timeout: const Timeout(Duration(minutes: 40)),
  );
}
