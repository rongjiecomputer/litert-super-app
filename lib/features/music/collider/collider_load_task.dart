import '../../../core/inference/inference_worker.dart';
import '../../../core/metrics/run_metrics.dart';
import '../engine/mrt_engine.dart';
import '../engine/mrt_tasks.dart';

/// [LoadMrtTask], then attaches the persistent text-embedding cache and
/// encodes the suggestion deck into it. The first load pays for the deck
/// (about one text-encoder run per string); afterwards it is read from disk,
/// so dealing a card during playback never stalls generation.
class ColliderLoadTask extends WorkerTask<LoadInfo> {
  const ColliderLoadTask(
    this.paths,
    this.options,
    this.cachePath,
    this.deckTexts,
  );

  final MrtModelPaths paths;
  final MrtOptions options;
  final String cachePath;
  final List<String> deckTexts;

  @override
  Future<LoadInfo> run(WorkerContext ctx) async {
    final info = await LoadMrtTask(paths, options).run(ctx);
    try {
      final coca = ctx.requireEngine<MrtEngine>().musicCoca;
      coca.attachTextCache(cachePath);
      // A CPU text encoder needs ~0.7 s per string: fill the cache over a few
      // launches instead of holding the first load for a minute.
      final fast = (coca.accelerators['textEncoder'] ?? '').startsWith('GPU');
      coca.precomputeTexts(deckTexts, budget: Duration(seconds: fast ? 30 : 6));
    } catch (_) {
      // The cache is an optimisation; prompts are encoded on demand without it.
    }
    return info;
  }
}
