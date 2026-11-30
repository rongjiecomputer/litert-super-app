import 'dart:typed_data';

import '../../../core/inference/inference_options.dart';
import '../dsp/audio.dart';
import 'graph.dart';
import 'qwen3_icl.dart';

/// Qwen3-TTS speech-tokenizer encoder exported by
/// `tools/tts/export_qwen3_codec_encoder.py`: 24 kHz audio → 16 codebook
/// codes per 80 ms frame (12.5 Hz), the reference half of in-context voice
/// cloning.
///
/// The graph has fixed-length signatures `samples_<N>` (litert-torch cannot
/// keep the time axis dynamic). The encoder is causal, so the clip is
/// zero-padded on the right to the smallest bucket that fits and only the
/// frames of the real audio are kept. Unlike the speaker encoder it never
/// crops or tiles: the codes must stay aligned with the transcript.
class CodecEncoder {
  CodecEncoder._(this._graph, this._buckets);

  final LiteRtGraph _graph;
  final List<int> _buckets; // ascending sample counts

  static const sampleRate = 24000;
  static const hop = 1920;

  /// Longest reference audio the buckets cover.
  double get maxSeconds => _buckets.last / sampleRate;

  static CodecEncoder load(String path, InferenceOptions o) {
    final g = LiteRtGraph.open(path, o);
    final buckets = <int>[
      for (final k in g.signatureKeys)
        if (k.startsWith('samples_')) int.parse(k.substring(8)),
    ]..sort();
    if (buckets.isEmpty) {
      g.close();
      throw StateError(
        'codec_encoder.tflite has no samples_<N> signatures; re-export it '
        'with tools/tts/export_qwen3_codec_encoder.py',
      );
    }
    return CodecEncoder._(g, buckets);
  }

  /// Smallest of [buckets] holding [samples], or null when it is too long.
  static int? pickBucket(List<int> buckets, int samples) {
    for (final b in buckets) {
      if (b >= samples) return b;
    }
    return null;
  }

  /// Codec frames covering [samples] (the encoder pads to a whole frame).
  static int frameCount(int samples) => (samples + hop - 1) ~/ hop;

  /// Encodes [audio] (any rate; resampled to 24 kHz) to frame-major codes
  /// `[frames][16]`, flattened.
  Int32List encode(PcmAudio audio) {
    final pcm = audio.sampleRate == sampleRate
        ? audio.samples
        : resample(audio.samples, audio.sampleRate, sampleRate);
    if (pcm.isEmpty) throw ArgumentError('Reference audio is empty');
    final bucket = pickBucket(_buckets, pcm.length);
    if (bucket == null) {
      throw ArgumentError(
        'Reference audio is ${(pcm.length / sampleRate).toStringAsFixed(1)} s; '
        'the codec encoder takes at most ${maxSeconds.toStringAsFixed(1)} s',
      );
    }
    final sig = _graph.sig('samples_$bucket');
    sig.inF(sig.inputNames.first)
      ..fillRange(0, bucket, 0)
      ..setAll(0, pcm);
    sig.invoke();
    final out = sig.output(sig.outputNames.first).asInt32View();
    const g = IclReference.groups;
    final total = out.length ~/ g; // frames in the padded bucket
    final frames = frameCount(pcm.length).clamp(1, total);
    final codes = Int32List(frames * g);
    for (var t = 0; t < frames; t++) {
      for (var k = 0; k < g; k++) {
        codes[t * g + k] = out[k * total + t];
      }
    }
    return codes;
  }

  void close() => _graph.close();
}
