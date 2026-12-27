import 'dart:convert';
import 'dart:typed_data';

/// Reference audio as Qwen3 codec codes plus its transcript: the in-context
/// part of voice cloning with `x_vector_only_mode=False` upstream.
class IclReference {
  const IclReference(this.text, this.codes, {this.language});

  /// Transcript of the reference audio.
  final String text;

  /// Qwen3 language name of the transcript (normalizes it); null for voices
  /// cloned before it was stored, whose transcript is used as typed.
  final String? language;

  /// Codec codes, frame-major `[frames][16]` flattened.
  final Int32List codes;

  static const groups = 16;

  int get frames => codes.length ~/ groups;

  /// Sidecar format stored next to a cloned voice's x-vector (a few KB).
  String toJson() =>
      jsonEncode({'text': text, 'language': ?language, 'codes': codes});

  /// Parses [toJson]; null for anything malformed (the voice then falls back
  /// to its x-vector alone).
  static IclReference? tryParse(String source) {
    try {
      final j = jsonDecode(source) as Map<String, dynamic>;
      final text = (j['text'] as String).trim();
      final codes = Int32List.fromList([
        for (final c in j['codes'] as List) c as int,
      ]);
      if (text.isEmpty || codes.isEmpty || codes.length % groups != 0)
        return null;
      return IclReference(text, codes, language: j['language'] as String?);
    } on Object {
      return null;
    }
  }
}

/// Combines the text stream and the codec stream of the ICL prefill block
/// (upstream `generate_icl_prompt`, streaming mode).
///
/// [text] is `embed(refText + targetText) + [tts_eos]`, [codec] is
/// `[codec_bos] + one embedding per reference frame`. Both are summed
/// position-wise; text beyond the codec length becomes the `trailing` stream
/// added to the decode steps, and a shorter text is padded with [ttsPad].
(List<Float32List>, List<Float32List>) combineIcl(
  List<Float32List> text,
  List<Float32List> codec,
  Float32List ttsPad,
) {
  Float32List add(Float32List a, Float32List b) {
    final out = Float32List(a.length);
    for (var i = 0; i < a.length; i++) {
      out[i] = a[i] + b[i];
    }
    return out;
  }

  final rows = <Float32List>[
    for (var i = 0; i < codec.length; i++)
      add(i < text.length ? text[i] : ttsPad, codec[i]),
  ];
  final trailing = text.length > codec.length
      ? text.sublist(codec.length)
      : [ttsPad];
  return (rows, trailing);
}
