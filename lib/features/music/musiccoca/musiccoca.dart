import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:path/path.dart' as p;

import '../../../core/inference/inference_options.dart';
import '../../../core/inference/inference_worker.dart';
import '../../../core/litert/compiled_graph.dart';
import '../../tts/engines/graph.dart';
import 'numpy_random_state.dart';
import 'sentencepiece.dart';
import 'text_embedding_cache.dart';

/// The five MusicCoCa graphs; used to choose which ones run on the GPU.
enum MusicCocaGraph {
  textEncoder('text_encoder.tflite'),
  mapper('mapper.tflite'),
  quantizer('pretrained_vector_quantizer.tflite'),
  audioPreprocessor('audio_preprocessor.tflite'),
  musicEncoder('music_encoder.tflite');

  const MusicCocaGraph(this.file);
  final String file;
}

/// State of one prompt slot, mirroring the original engine's
/// idle/processing/success/error codes.
enum PromptStatus { idle, encoding, ok, error }

/// One prompt slot: text, or audio (16 kHz mono) identified by [audioKey].
/// Sendable across isolates.
class PromptSlot {
  const PromptSlot.text(String this.text, this.weight)
    : audioKey = null,
      audio = null;

  /// [audio] may be null when an embedding for [audioKey] is already cached.
  const PromptSlot.audio(String this.audioKey, this.weight, {this.audio})
    : text = null;

  const PromptSlot.empty()
    : text = null,
      audioKey = null,
      audio = null,
      weight = 0;

  final String? text;
  final String? audioKey;
  final Float32List? audio;
  final double weight;

  bool get isEmpty =>
      audioKey == null && (text == null || text!.trim().isEmpty);
}

/// Outcome of [MusicCoca.resolve]. Sendable across isolates.
class MusicCocaResult {
  const MusicCocaResult(this.tokens, this.statuses, this.errors, this.blended);

  /// 12 RVQ token ids (0..1023).
  final Int32List tokens;
  final List<PromptStatus> statuses;
  final List<String?> errors;

  /// The blended, L2-normalized embedding the tokens were quantized from.
  final Float32List blended;
}

/// MusicCoCa style prompts: text/audio → 768-d embeddings → weighted blend →
/// 12 RVQ tokens, on the LiteRT `CompiledModel` runtime.
///
/// The text encoder, mapper and quantizer stay resident while open; the
/// audio preprocessor and music encoder (370 MB) are opened per audio prompt
/// and closed right after, because most sessions only use text. Lives in the
/// inference worker isolate.
class MusicCoca implements WorkerEngine {
  MusicCoca._(
    this._dir,
    this._options,
    this._gpu,
    this._spm,
    this._textEncoder,
    this._mapper,
    this._quantizer,
  );

  static const embeddingDim = 768;
  static const rvqDepth = 12;
  static const maxPrompts = 6;
  static const sampleRate = 16000;
  static const clipSamples = 160000;
  static const _maxTextLen = 128;
  static const _bosId = 1;

  final String _dir;
  final InferenceOptions _options;
  final Set<MusicCocaGraph> _gpu;
  final SentencePieceModel _spm;
  LiteRtGraph? _textEncoder, _mapper, _quantizer;

  /// Text embeddings keyed by lowercased text; they are a pure function of
  /// it (the mapper noise is a constant).
  final _textCache = <String, Float32List>{};
  final _audioCache = <String, Float32List>{};

  TextEmbeddingCache? _persist;

  /// Times the text encoder ran (cache misses), for diagnostics.
  int textEncodeCount = 0;

  /// Loads the persistent text-embedding cache at [path] into the in-memory
  /// one and appends every text encoded from now on. Entries are only valid
  /// for the same model files and accelerators, hence the fingerprint.
  void attachTextCache(String path) {
    _persist?.close();
    String stat(String f) {
      final file = File(p.join(_dir, f));
      return file.existsSync() ? '${file.lengthSync()}' : '-';
    }

    final fp =
        'text=${stat(MusicCocaGraph.textEncoder.file)}'
        ' mapper=${stat(MusicCocaGraph.mapper.file)}'
        ' ${_textEncoder?.accelerator}/${_mapper?.accelerator}';
    final cache = _persist = TextEmbeddingCache(path, fp);
    _textCache.addAll(cache.open());
  }

  /// Encodes the texts in [texts] that are not cached yet, stopping once
  /// [budget] is used up; returns how many were encoded.
  int precomputeTexts(Iterable<String> texts, {Duration? budget}) {
    var n = 0;
    final sw = Stopwatch()..start();
    for (final t in texts) {
      if (budget != null && sw.elapsed >= budget) break;
      if (!_textCache.containsKey(t.toLowerCase())) {
        embedText(t);
        n++;
      }
    }
    return n;
  }

  /// Wall time of the last call of each stage, for diagnostics.
  final lastMs = <String, double>{};

  late final Float32List _mapperNoise = NumpyRandomState(0).randn(embeddingDim);

  /// Measured on a GTX 1050 (WebGPU, FP32): the text encoder (35 vs 760 ms;
  /// on the CPU an edit stalls live playback for ~19 frames) and the music
  /// encoder (~9x) win on the GPU; the mapper, quantizer and preprocessor are
  /// slower or equal. The text encoder needs a LiteRT build with the ML Drift
  /// rank-2 + rank-3 constant broadcast fix, else it is wrong (cosine 0.38).
  static const defaultGpuGraphs = {
    MusicCocaGraph.textEncoder,
    MusicCocaGraph.musicEncoder,
  };

  /// Opens the resident graphs from [dir] (the folder with `spm.model` and
  /// the `.tflite` files). Graphs in [gpu] use the GPU accelerator when
  /// [options] select one; the rest run on the CPU.
  static MusicCoca load(
    String dir,
    InferenceOptions options, {
    Set<MusicCocaGraph> gpu = defaultGpuGraphs,
  }) {
    final spm = SentencePieceModel.fromFile(p.join(dir, 'spm.model'));
    LiteRtGraph? text, mapper, quant;
    try {
      LiteRtGraph open(MusicCocaGraph g) => LiteRtGraph.open(
        p.join(dir, g.file),
        options,
        accelerate: gpu.contains(g),
      );
      text = open(MusicCocaGraph.textEncoder);
      mapper = open(MusicCocaGraph.mapper);
      quant = open(MusicCocaGraph.quantizer);
      return MusicCoca._(dir, options, gpu, spm, text, mapper, quant);
    } catch (_) {
      text?.close();
      mapper?.close();
      quant?.close();
      CompiledGraph.releaseEnvironment();
      rethrow;
    }
  }

  /// Where each resident graph runs, e.g. `text_encoder: CPU`.
  Map<String, String> get accelerators => {
    for (final e in {
      MusicCocaGraph.textEncoder: _textEncoder,
      MusicCocaGraph.mapper: _mapper,
      MusicCocaGraph.quantizer: _quantizer,
    }.entries)
      if (e.value != null) e.key.name: e.value!.accelerator,
  };

  /// Runs each resident graph once so the first prompt doesn't pay for lazy
  /// allocation.
  void warmUp() {
    final e = embedTextRaw('');
    _mapEmbedding(e);
    _quantize(e);
  }

  // ---- text ----------------------------------------------------------------

  /// Token ids fed to the text encoder (BOS + up to 127 pieces), unpadded.
  List<int> textIds(String text) {
    final labels = _spm.encodeAsIds(text.toLowerCase());
    return [
      _bosId,
      ...labels.length > _maxTextLen - 1
          ? labels.sublist(0, _maxTextLen - 1)
          : labels,
    ];
  }

  /// Raw text-encoder output (before the mapper), for diagnostics.
  Float32List embedTextRaw(String text) {
    final sw = Stopwatch()..start();
    final ids = textIds(text);
    final sig = _textEncoder!.sig();
    for (var i = 0; i < sig.inputNames.length; i++) {
      final t = sig.inputAt(i);
      if (t.dtype == GraphDType.int32) {
        final v = t.asInt32View();
        v.fillRange(0, v.length, 0);
        v.setRange(0, ids.length, ids);
      } else {
        final v = t.asFloat32View();
        v.fillRange(0, v.length, 1.0);
        v.fillRange(0, ids.length, 0.0);
      }
    }
    sig.invoke();
    final out = Float32List.fromList(sig.outputAt(0).asFloat32View());
    lastMs['text_encoder'] = sw.elapsedMicroseconds / 1000;
    return out;
  }

  Float32List _mapEmbedding(Float32List raw) {
    final sw = Stopwatch()..start();
    final sig = _mapper!.sig();
    sig.inputAt(0).asFloat32View().setAll(0, raw);
    sig.inputAt(1).asFloat32View().setAll(0, _mapperNoise);
    sig.invoke();
    final out = Float32List.fromList(sig.outputAt(0).asFloat32View());
    lastMs['mapper'] = sw.elapsedMicroseconds / 1000;
    return out;
  }

  /// L2-normalized, mapped embedding of [text]; cached by lowercased text.
  Float32List embedText(String text) {
    final key = text.toLowerCase();
    final cached = _textCache[key];
    if (cached != null) return cached;
    textEncodeCount++;
    final v = l2Normalize(_mapEmbedding(embedTextRaw(text)));
    _textCache[key] = v;
    _persist?.add(key, v);
    return v;
  }

  // ---- audio ---------------------------------------------------------------

  /// Splits [pcm] (16 kHz mono) into the 10 s clips the encoder takes. A clip
  /// shorter than 10 s is looped to fill it (as the reference apps do, so a
  /// short loop reads as sustained audio); the partial tail of a longer
  /// input is zero-padded like `MusicCoCa.embed_batch_audio`.
  static List<Float32List> clips(Float32List pcm) {
    if (pcm.isEmpty) return const [];
    if (pcm.length <= clipSamples) {
      final c = Float32List(clipSamples);
      for (var i = 0; i < clipSamples; i++) {
        c[i] = pcm[i % pcm.length];
      }
      return [c];
    }
    return [
      for (var s = 0; s < pcm.length; s += clipSamples)
        Float32List(clipSamples)
          ..setRange(0, math.min(clipSamples, pcm.length - s), pcm, s),
    ];
  }

  /// L2-normalized embedding of 16 kHz mono [pcm]: per-clip embeddings are
  /// averaged raw, then normalized (as in training). Opens the audio graphs
  /// for the call only.
  Float32List embedAudio(Float32List pcm, {String? key}) {
    final cached = key == null ? null : _audioCache[key];
    if (cached != null) return cached;
    final list = clips(pcm);
    if (list.isEmpty) throw ArgumentError('Audio prompt is empty');
    LiteRtGraph? prep, enc;
    try {
      prep = LiteRtGraph.open(
        p.join(_dir, MusicCocaGraph.audioPreprocessor.file),
        _options,
        accelerate: _gpu.contains(MusicCocaGraph.audioPreprocessor),
      );
      enc = LiteRtGraph.open(
        p.join(_dir, MusicCocaGraph.musicEncoder.file),
        _options,
        accelerate: _gpu.contains(MusicCocaGraph.musicEncoder),
      );
      final ps = prep.sig(), es = enc.sig();
      final features = ps.outputAt(0);
      final acc = Float64List(embeddingDim);
      var prepMs = 0.0, encMs = 0.0;
      for (final clip in list) {
        var sw = Stopwatch()..start();
        ps.inputAt(0).asFloat32View().setAll(0, clip);
        ps.invoke();
        prepMs = sw.elapsedMicroseconds / 1000;
        sw = Stopwatch()..start();
        es.inputAt(0).asFloat32View().setAll(0, features.asFloat32View());
        es.invoke();
        encMs = sw.elapsedMicroseconds / 1000;
        final out = es.outputAt(0).asFloat32View();
        for (var i = 0; i < embeddingDim; i++) {
          acc[i] += out[i];
        }
      }
      lastMs['audio_preprocessor'] = prepMs;
      lastMs['music_encoder'] = encMs;
      final emb = l2Normalize(Float32List.fromList(acc));
      if (key != null) _audioCache[key] = emb;
      return emb;
    } finally {
      prep?.close();
      enc?.close();
      CompiledGraph.releaseEnvironment();
    }
  }

  void forgetAudio(String key) => _audioCache.remove(key);

  // ---- blend and quantize ----------------------------------------------------

  /// Weighted mean of [embeddings] (weights normalized by their sum).
  static Float32List blend(List<Float32List> embeddings, List<double> weights) {
    final sum = weights.fold(0.0, (a, b) => a + b);
    final acc = Float32List(embeddingDim);
    for (var k = 0; k < embeddings.length; k++) {
      final w = weights[k] / sum;
      final e = embeddings[k];
      for (var i = 0; i < embeddingDim; i++) {
        acc[i] += w * e[i];
      }
    }
    return acc;
  }

  /// Returns [v] scaled to unit length (zero vectors unchanged).
  static Float32List l2Normalize(Float32List v) {
    var s = 0.0;
    for (final x in v) {
      s += x * x;
    }
    final n = math.sqrt(s);
    if (n <= 0) return Float32List.fromList(v);
    return Float32List.fromList([for (final x in v) x / n]);
  }

  Int32List _quantize(Float32List embedding) {
    final sw = Stopwatch()..start();
    final sig = _quantizer!.sig();
    // Blends and offsets aren't unit-norm even when each prompt is.
    sig.inputAt(0).asFloat32View().setAll(0, l2Normalize(embedding));
    sig.invoke();
    final out = sig.outputAt(0).asInt32View();
    final tokens = Int32List.fromList(out.sublist(0, rvqDepth));
    lastMs['quantizer'] = sw.elapsedMicroseconds / 1000;
    return tokens;
  }

  /// 12 RVQ tokens for [embedding] (normalized first).
  Int32List tokenize(Float32List embedding) => _quantize(embedding);

  /// Encodes whatever [slots] still lack an embedding for (reporting each
  /// slot through [onStatus]), blends the active ones and quantizes.
  ///
  /// Changing only the weights re-uses every cached embedding. Active slots
  /// are the valid ones with weight > 0; with none, the first valid slot
  /// counts with weight 1, and with no valid slot an empty text is used.
  /// A slot that fails to encode is reported as an error and left out.
  MusicCocaResult resolve(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  }) {
    if (slots.length > maxPrompts) {
      throw ArgumentError('At most $maxPrompts prompts, got ${slots.length}');
    }
    final status = List.filled(slots.length, PromptStatus.idle);
    final errors = List<String?>.filled(slots.length, null);
    final embs = List<Float32List?>.filled(slots.length, null);
    void set(int i, PromptStatus s) {
      status[i] = s;
      onStatus?.call(i, s);
    }

    for (var i = 0; i < slots.length; i++) {
      final s = slots[i];
      if (s.isEmpty) continue;
      try {
        final cached = s.audioKey != null
            ? _audioCache[s.audioKey]
            : _textCache[s.text!.toLowerCase()];
        if (cached != null) {
          embs[i] = cached;
        } else {
          set(i, PromptStatus.encoding);
          embs[i] = s.audioKey != null
              ? embedAudio(
                  s.audio ?? (throw StateError('No audio for ${s.audioKey}')),
                  key: s.audioKey,
                )
              : embedText(s.text!);
        }
        set(i, PromptStatus.ok);
      } catch (e) {
        errors[i] = '$e';
        set(i, PromptStatus.error);
      }
    }

    var active = [
      for (var i = 0; i < slots.length; i++)
        if (embs[i] != null && slots[i].weight > 0) i,
    ];
    var weights = [for (final i in active) slots[i].weight];
    final vectors = [for (final i in active) embs[i]!];
    if (active.isEmpty) {
      final first = embs.indexWhere((e) => e != null);
      vectors.add(first >= 0 ? embs[first]! : embedText(''));
      weights = [1.0];
    }
    final mix = l2Normalize(blend(vectors, weights));
    return MusicCocaResult(_quantize(mix), status, errors, mix);
  }

  @override
  void close() {
    _textEncoder?.close();
    _mapper?.close();
    _quantizer?.close();
    _textEncoder = _mapper = _quantizer = null;
    _persist?.close();
    _persist = null;
    _textCache.clear();
    _audioCache.clear();
    CompiledGraph.releaseEnvironment();
  }
}
