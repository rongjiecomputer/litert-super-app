// TEMP-EXPERIMENT: one model, compiled off / cold cache / warm cache.
import 'dart:io';

import 'package:ai_litert/core/litert/compiled_graph.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const model = String.fromEnvironment('MODEL');
const cacheDir = String.fromEnvironment('CACHE_DIR');
const skipOff = bool.fromEnvironment('SKIP_OFF');

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  test('bench', () {
    for (final (label, mode) in [
      if (!skipOff) ('off', GpuCacheMode.off),
      ('cold', GpuCacheMode.program),
      ('warm', GpuCacheMode.program),
    ]) {
      final sw = Stopwatch()..start();
      try {
        final g = CompiledGraph.open(
          model,
          GraphConfig(gpu: true, cacheMode: mode, cacheDir: cacheDir),
        );
        // ignore: avoid_print
        print('RESULT $label open=${sw.elapsedMilliseconds}ms '
            'rss=${ProcessInfo.currentRss ~/ (1 << 20)}MB accel=${g.acceleratorLabel}');
        g.close();
      } catch (e) {
        // ignore: avoid_print
        print('RESULT $label FAILED $e');
      }
    }
    for (final f in Directory(cacheDir).listSync()) {
      // ignore: avoid_print
      print('CACHEFILE ${f.path.split(RegExp(r'[\\/]')).last} ${f.statSync().size ~/ (1 << 20)}MB');
    }
  }, timeout: const Timeout(Duration(minutes: 15)));
}
