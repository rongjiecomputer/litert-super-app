import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import '../../../core/inference/inference_worker.dart';
import '../../../core/metrics/run_metrics.dart';
import '../musiccoca/musiccoca.dart';
import 'conditioning.dart';
import 'mrt_engine.dart';
import 'sampler.dart';

/// Loads the generator, decoder and MusicCoCa (closing whatever was
/// resident) and warms them up.
class LoadMrtTask extends WorkerTask<LoadInfo> {
  const LoadMrtTask(this.paths, this.options);

  final MrtModelPaths paths;
  final MrtOptions options;

  @override
  Future<LoadInfo> run(WorkerContext ctx) async {
    ctx.unloadAll();
    final rssBefore = ProcessInfo.currentRss;
    final sw = Stopwatch()..start();
    final engine = MrtEngine.load(paths, options);
    final loadMs = sw.elapsedMicroseconds / 1000;
    ctx.engine = engine;
    sw
      ..reset()
      ..start();
    try {
      engine.musicCoca.warmUp();
      engine.warmUp();
    } catch (_) {
      ctx.unloadAll();
      rethrow;
    }
    return LoadInfo(
      optionsSummary: options.summary,
      runtimeLabel: 'Magenta RT 2 · LiteRT CompiledModel',
      requested: [options.summary],
      actual: engine.accelerators.entries
          .map((e) => '${e.key}: ${e.value}')
          .toList(),
      didFallback: false,
      fullyAccelerated: null,
      loadMs: loadMs,
      warmupMs: sw.elapsedMicroseconds / 1000,
      rssDeltaBytes: ProcessInfo.currentRss - rssBefore,
    );
  }
}

/// A note to hold during an offline render, in seconds from the start.
class RenderNote {
  const RenderNote(this.pitch, this.startSec, this.endSec);
  final int pitch;
  final double startSec, endSec;
}

/// Stereo audio of one render chunk, interleaved (L R L R ...) and ready
/// for a WAV writer; sent through progress messages.
class MusicAudioChunk {
  MusicAudioChunk(Float32List interleaved)
    : _data = TransferableTypedData.fromList([interleaved]),
      frames = interleaved.length ~/ 2;

  final TransferableTypedData _data;
  final int frames;

  Float32List materialize() => _data.materialize().asFloat32List();
}

/// Progress of a render: [done] of [total] frames generated.
class RenderProgress {
  const RenderProgress(this.done, this.total);
  final int done, total;
}

class RenderStats {
  const RenderStats({
    required this.frames,
    required this.wallMs,
    required this.temporalMs,
    required this.depthMs,
    required this.sampleMs,
    required this.decoderMs,
    required this.frameMs,
    required this.rssPeakBytes,
    required this.rssGrowthBytes,
    required this.codes,
    required this.style,
  });

  final int frames;
  final double wallMs;

  /// Median per-frame times by stage.
  final double temporalMs, depthMs, sampleMs, decoderMs, frameMs;
  final int rssPeakBytes, rssGrowthBytes;

  /// Raw codes of every generated frame, 12 per frame (for parity checks);
  /// only filled when requested.
  final Int32List codes;

  /// The 12 MusicCoCa tokens the render used.
  final Int32List style;

  double get realtimeFactor => frames * 40.0 / wallMs;
}

/// Renders [seconds] of audio from [slots] with the resident [MrtEngine]
/// (reset first, so the result is a function of the inputs and [seed]),
/// streaming [MusicAudioChunk]s and [RenderProgress] as it goes.
class RenderMusicTask extends WorkerTask<RenderStats> {
  const RenderMusicTask({
    required this.slots,
    required this.seconds,
    this.settings = const MrtSettings(),
    this.seed = 0,
    this.notes = const [],
    this.chunkFrames = 25,
    this.fadeInSamples = mrtFrameSamples,
    this.collectCodes = false,
    this.teacherCodes,
  });

  final List<PromptSlot> slots;
  final double seconds;
  final MrtSettings settings;
  final int seed;
  final List<RenderNote> notes;

  /// Frames per audio message (25 = 1 s).
  final int chunkFrames;
  final int fadeInSamples;
  final bool collectCodes;

  /// Codes (12 per generated frame, as returned in [RenderStats.codes]) to
  /// feed back instead of the sampled ones.
  final Int32List? teacherCodes;

  @override
  Future<RenderStats> run(WorkerContext ctx) async {
    final e = ctx.requireEngine<MrtEngine>();
    final target = (seconds * mrtSampleRate / mrtFrameSamples).round();
    e.setPrompts(slots);
    e.settings = settings;
    e.seed = seed;
    e.reset();

    final rss0 = ProcessInfo.currentRss;
    var rssPeak = rss0;
    final temporal = <double>[],
        depth = <double>[],
        sample = <double>[],
        decoder = <double>[],
        frame = <double>[];
    final codes = <int>[];
    final chunk = Float32List(chunkFrames * mrtFrameSamples * 2);
    var inChunk = 0, emitted = 0;
    final wall = Stopwatch()..start();

    void flush() {
      if (inChunk == 0) return;
      ctx.progress(
        MusicAudioChunk(
          Float32List.sublistView(chunk, 0, inChunk * mrtFrameSamples * 2),
        ),
      );
      inChunk = 0;
    }

    // One extra frame: the decoder's first output is its latency frame.
    var played = 0;
    for (var f = 0; played < target; f++) {
      for (final n in notes) {
        final onFrame = (n.startSec * mrtSampleRate / mrtFrameSamples).round();
        final offFrame = (n.endSec * mrtSampleRate / mrtFrameSamples).round();
        if (f == onFrame) e.notes.noteOn(n.pitch);
        if (f == offFrame) e.notes.noteOff(n.pitch);
      }
      final audio = e.generateFrame();
      temporal.add(e.timing.temporalMs);
      depth.add(e.timing.depthMs);
      sample.add(e.timing.sampleMs);
      decoder.add(e.timing.decoderMs);
      frame.add(e.timing.totalMs);
      if (collectCodes) codes.addAll(e.lastCodes);
      final teacher = teacherCodes;
      if (teacher != null && (f + 1) * mrtLevels <= teacher.length) {
        e.forceCodes(
          Int32List.sublistView(teacher, f * mrtLevels, (f + 1) * mrtLevels),
        );
      }
      final rss = ProcessInfo.currentRss;
      if (rss > rssPeak) rssPeak = rss;
      if (audio != null) {
        final base = inChunk * mrtFrameSamples * 2;
        for (var i = 0; i < mrtFrameSamples; i++) {
          final g = emitted + i < fadeInSamples
              ? (emitted + i) / fadeInSamples
              : 1.0;
          chunk[base + 2 * i] = audio[i] * g;
          chunk[base + 2 * i + 1] = audio[mrtFrameSamples + i] * g;
        }
        emitted += mrtFrameSamples;
        played++;
        if (++inChunk == chunkFrames) flush();
      }
      ctx.progress(RenderProgress(played, target));
      await ctx.checkpoint();
    }
    flush();
    e.notes.clear();
    return RenderStats(
      frames: frame.length,
      wallMs: wall.elapsedMicroseconds / 1000,
      temporalMs: temporal.median(),
      depthMs: depth.median(),
      sampleMs: sample.median(),
      decoderMs: decoder.median(),
      frameMs: frame.median(),
      rssPeakBytes: rssPeak,
      rssGrowthBytes: rssPeak - rss0,
      codes: Int32List.fromList(codes),
      style: Int32List.fromList(e.styleTokens),
    );
  }
}

/// Per-level depth logits of a split-mode engine over a fixed prompt, one
/// frame at a time. With [teacherCodes] the history and the in-frame prefix
/// are forced, so two engines can be compared on identical inputs.
class ProbeLogitsTask extends WorkerTask<ProbeResult> {
  const ProbeLogitsTask({
    required this.slots,
    required this.frames,
    this.settings = const MrtSettings(),
    this.seed = 0,
    this.teacherCodes,
  });

  final List<PromptSlot> slots;
  final int frames;
  final MrtSettings settings;
  final int seed;
  final Int32List? teacherCodes;

  @override
  Future<ProbeResult> run(WorkerContext ctx) async {
    final e = ctx.requireEngine<MrtEngine>();
    e.setPrompts(slots);
    e.settings = settings;
    e.seed = seed;
    e.reset();
    final logits = Float32List(frames * mrtLevels * mrtCodebook);
    final codes = Int32List(frames * mrtLevels);
    final teacher = teacherCodes;
    var f = 0;
    try {
      for (; f < frames; f++) {
        final frameCodes = teacher == null
            ? null
            : Int32List.sublistView(
                teacher,
                f * mrtLevels,
                (f + 1) * mrtLevels,
              );
        e.probeLogits(
          frame: frameCodes,
          onLogits: (l, v) =>
              logits.setAll((f * mrtLevels + l) * mrtCodebook, v),
        );
        e.generateFrame();
        codes.setAll(f * mrtLevels, e.lastCodes);
        if (frameCodes != null) e.forceCodes(frameCodes);
        await ctx.checkpoint();
      }
    } finally {
      e.probeLogits();
    }
    return ProbeResult(logits, codes);
  }
}

class ProbeResult {
  ProbeResult(this.logits, this.codes);

  /// frames x 12 x 1024.
  final Float32List logits;
  final Int32List codes;
}
