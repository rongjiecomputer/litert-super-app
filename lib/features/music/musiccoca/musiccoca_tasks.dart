import 'dart:io';

import '../../../core/inference/inference_options.dart';
import '../../../core/inference/inference_worker.dart';
import '../../../core/metrics/run_metrics.dart';
import 'musiccoca.dart';

/// Loads the resident MusicCoCa graphs from [dir] into the worker (closing
/// whatever was resident).
class LoadMusicCocaTask extends WorkerTask<LoadInfo> {
  const LoadMusicCocaTask(this.dir, this.options, {this.gpuGraphs});

  final String dir;
  final InferenceOptions options;

  /// Null: [MusicCoca.defaultGpuGraphs].
  final List<MusicCocaGraph>? gpuGraphs;

  @override
  Future<LoadInfo> run(WorkerContext ctx) async {
    ctx.unloadAll();
    final rssBefore = ProcessInfo.currentRss;
    final sw = Stopwatch()..start();
    final mc = MusicCoca.load(
      dir,
      options,
      gpu: gpuGraphs?.toSet() ?? MusicCoca.defaultGpuGraphs,
    );
    final loadMs = sw.elapsedMicroseconds / 1000;
    ctx.engine = mc;
    sw
      ..reset()
      ..start();
    try {
      mc.warmUp();
    } catch (_) {
      ctx.unloadAll();
      rethrow;
    }
    final where = mc.accelerators.values.toSet().toList();
    return LoadInfo(
      optionsSummary: options.summary,
      runtimeLabel: 'MusicCoCa · LiteRT CompiledModel',
      requested: [options.accelerator.label],
      actual: where,
      didFallback: false,
      fullyAccelerated: null,
      loadMs: loadMs,
      warmupMs: sw.elapsedMicroseconds / 1000,
      rssDeltaBytes: ProcessInfo.currentRss - rssBefore,
    );
  }
}

/// Resolves [slots] to RVQ tokens with the resident [MusicCoca].
class ResolvePromptsTask extends WorkerTask<MusicCocaResult> {
  const ResolvePromptsTask(this.slots);

  final List<PromptSlot> slots;

  @override
  Future<MusicCocaResult> run(WorkerContext ctx) async => ctx
      .requireEngine<MusicCoca>()
      .resolve(slots, onStatus: (i, s) => ctx.progress((i, s)));
}
