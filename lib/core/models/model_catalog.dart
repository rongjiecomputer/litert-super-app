import 'litertlm.dart';
import 'model_spec.dart';

/// Kokoro voice ids the app downloads (raw `[510, 256]` style tables).
abstract final class KokoroVoices {
  static const english = [
    'af_heart', 'af_alloy', 'af_aoede', 'af_bella', 'af_jessica', 'af_kore', //
    'af_nicole', 'af_nova', 'af_river', 'af_sarah', 'af_sky', 'am_adam',
    'am_echo', 'am_eric', 'am_fenrir', 'am_liam', 'am_michael', 'am_onyx',
    'am_puck', 'am_santa', 'bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily',
    'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis',
  ];
}

/// All models known to the app. New use cases add their models here.
abstract final class ModelCatalog {
  static const realEsrganX4v3 = ModelSpec(
    id: 'real-esrgan-x4v3',
    name: 'Real-ESRGAN x4 v3 (general)',
    description:
        '4× super-resolution, FP16 weights, GPU-friendly graph. '
        'Input 128×128 RGB (NHWC, 0..1) → output 512×512 (NCHW, 0..1).',
    hfRepo: 'litert-community/real-esrgan-x4v3-litert',
    fileName: 'realesr_general_x4v3.tflite',
    approxBytes: 3550000,
    inputShape: [1, 128, 128, 3],
    outputShape: [1, 3, 512, 512],
    inputLayout: TensorLayout.nhwc,
    outputLayout: TensorLayout.nchw,
    license: 'BSD-3-Clause (Real-ESRGAN)',
  );

  static const _kokoroBundleUrl =
      'https://huggingface.co/litert-community/Kokoro-82M/resolve/main/kokoro_int8_fp16.litertlm';

  /// Kokoro-82M from the LiteRT-LM `.litertlm` bundle (INT8 weights, the
  /// CPU/GPU build). The bundle is unpacked into two plain graphs (acoustic +
  /// vocoder) and the English voice tables; `acoustic.tflite` needs the
  /// `bidirectional_lstm` custom op (native/bidirectional_lstm.c). The text
  /// front end (CMUdict + neural G2P) stays on the host.
  static final kokoro82m = ModelSpec(
    id: 'kokoro-82m',
    name: 'Kokoro-82M (TTS)',
    description:
        'StyleTTS2 + iSTFTNet text-to-speech, 24 kHz. INT8 acoustic and '
        'vocoder graphs unpacked from the LiteRT-LM bundle, with host-side '
        'G2P and iSTFT. English (US/GB), 28 voices.',
    hfRepo: 'litert-community/Kokoro-82M',
    fileName: 'acoustic.tflite',
    approxBytes: 294783298 + 50969672 + 2351 + 3329923,
    license: 'Apache-2.0 (weights) · MIT (G2P) · CMUdict',
    bundle: ModelBundle(_kokoroBundleUrl, 294783298, [
      const BundleEntry(
        'acoustic.tflite',
        63336064,
        dataType: LitertLmType.tfliteModel,
        key: 'model_type',
        value: 'tf_lite_acoustic',
      ),
      const BundleEntry(
        'vocoder.tflite',
        55627600,
        dataType: LitertLmType.tfliteModel,
        key: 'model_type',
        value: 'tf_lite_vocoder',
      ),
      for (final v in KokoroVoices.english)
        BundleEntry(
          'voices/$v.bin',
          522240,
          dataType: LitertLmType.genericBinaryData,
          key: 'name',
          value: v,
        ),
    ]),
    extraFiles: const [
      ModelFile(
        'dp_g2p_litert.tflite',
        'https://huggingface.co/litert-community/Kokoro-G2P-en-US/resolve/main/dp_g2p_litert.tflite',
        50969672,
      ),
      ModelFile(
        'config.json',
        'https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/config.json',
        2351,
      ),
      // CMU Pronouncing Dictionary, normalised by the LiteRT-Models Kokoro
      // sample (pinned commit).
      ModelFile(
        'cmudict.txt',
        'https://raw.githubusercontent.com/john-rocky/LiteRT-Models/'
            'ceae75d6254ff1370c1a55c1e0279e32dbad274d/kokoro/app/src/main/assets/cmudict.txt',
        3329923,
      ),
    ],
  );

  static const _qwenHf =
      'https://huggingface.co/litert-community/Qwen3-TTS-12Hz-0.6B-Base/resolve/main/legacy';
  // Voice-cloning encoders converted from Qwen/Qwen3-TTS-12Hz-0.6B-Base and
  // Qwen/Qwen3-TTS-Tokenizer-12Hz (Apache-2.0); the litert-community repo
  // does not ship them. Built by tools/tts/export_qwen3_*_encoder.py.
  static const _qwenEncodersUrl =
      'https://huggingface.co/rjxl/qwen3-tts-0.6b-encoders-litert/resolve/main';
  static const _qwenBundleUrl =
      'https://huggingface.co/litert-community/Qwen3-TTS-12Hz-0.6B-Base/resolve/main/qwen3_tts_int8_v2.litertlm';

  /// Qwen3-TTS 0.6B Base: the INT8 talker, MTP drafter and FP32 codec decoder
  /// are sections of the `.litertlm` bundle (fetched with range requests, the
  /// bundle is never stored), the host tables and tokenizer come from the
  /// repo's `legacy/` folder (half the size of the bundle's embedding
  /// graphs), driven by a Dart port of the reference host loop.
  /// `speaker_encoder.tflite` (voice cloning) and `codec_encoder.tflite`
  /// (cloning with a reference transcript) come from the
  /// rjxl/qwen3-tts-0.6b-encoders-litert repo; they can also be built with
  /// tools/tts/export_qwen3_*_encoder.py and imported in the app.
  static final qwen3Tts06b = ModelSpec(
    id: 'qwen3-tts-0.6b',
    name: 'Qwen3-TTS 12Hz 0.6B Base (TTS)',
    description:
        'Multilingual TTS (10 languages), 24 kHz. INT8 talker (runs on the '
        'GPU) and MTP, FP32 codec decoder, host-side tokenizer, sampling and '
        'embeddings. Voice cloning from audio, with or without a transcript.',
    hfRepo: 'litert-community/Qwen3-TTS-12Hz-0.6B-Base',
    fileName: 'talker.tflite',
    approxBytes:
        462299408 + 111390816 + 459643920 + 734435276 + 35877120 + 220361680,
    license: 'Apache-2.0',
    bundle: ModelBundle(_qwenBundleUrl, 2444070912, [
      const BundleEntry(
        'talker.tflite',
        462299408,
        dataType: LitertLmType.tfliteModel,
        key: 'model_type',
        value: 'tf_lite_talker',
      ),
      const BundleEntry(
        'mtp.tflite',
        111390816,
        dataType: LitertLmType.tfliteModel,
        key: 'model_type',
        value: 'tf_lite_mtp_drafter',
      ),
      const BundleEntry(
        'codec.tflite',
        459643920,
        dataType: LitertLmType.tfliteModel,
        key: 'model_type',
        value: 'tf_lite_codec_decoder',
      ),
    ], ranged: true),
    extraFiles: const [
      ModelFile('tokenizer.json', '$_qwenHf/tokenizer.json', 11424262),
      ModelFile(
        'tables/codec_embedding_fp32.npy',
        '$_qwenHf/tables/codec_embedding_fp32.npy',
        12583040,
      ),
      ModelFile(
        'tables/mtp_embeddings_fp16.npy',
        '$_qwenHf/tables/mtp_embeddings_fp16.npy',
        62914688,
      ),
      ModelFile(
        'tables/text_embedding_fp16.npy',
        '$_qwenHf/tables/text_embedding_fp16.npy',
        622329984,
      ),
      ModelFile(
        'tables/text_projection_fp32.npz',
        '$_qwenHf/tables/text_projection_fp32.npz',
        25179078,
      ),
      ModelFile(
        'voices/demo_speaker.npy',
        '$_qwenHf/voices/demo_speaker.npy',
        4224,
      ),
      ModelFile(
        'speaker_encoder.tflite',
        '$_qwenEncodersUrl/speaker_encoder.tflite',
        35877120,
      ),
      ModelFile(
        'codec_encoder.tflite',
        '$_qwenEncodersUrl/codec_encoder.tflite',
        220361680,
      ),
    ],
  );

  // Converted graphs: https://huggingface.co/rjxl/magenta-realtime-2-litert
  // (derived from google/magenta-realtime-2, CC-BY-4.0). MusicCoCa is fetched
  // unmodified from Google's repo, pinned to the revision the port was
  // validated against. For development, point MRT_MODEL_DIR at tools/mrt/.out.
  static const _mrtRepo = 'rjxl/magenta-realtime-2-litert';
  static const _mrtUrl = 'https://huggingface.co/$_mrtRepo/resolve/main';
  static const _musicCocaUrl =
      'https://huggingface.co/google/magenta-realtime-2/resolve/mrt2-2.1.0/'
      'musiccoca';

  /// Magenta RealTime 2 small: fused generator (int8 weights) + SpectroStream
  /// decoder, with the MusicCoCa prompt encoders. The audio-prompt graphs are
  /// optional: text-only sessions never open them. The fp32 generator is an
  /// optional ~930 MB add-on for GPUs with the memory bandwidth for it: the
  /// collider uses it when the file is present.
  static const mrt2Small = ModelSpec(
    id: 'mrt2-small',
    name: 'Magenta RealTime 2 small (music)',
    description:
        'Real-time music generation, 48 kHz stereo at 25 frames/s. Fused '
        'generator in dynamic-range int8, SpectroStream decoder, and the '
        'MusicCoCa text/audio prompt encoders.',
    hfRepo: _mrtRepo,
    fileName: 'mrt2_small_fused_b1_dyn8.tflite',
    approxBytes:
        238496912 + 159072384 + 418674324 + 86166664 + 72422108 + 517448,
    license: 'CC-BY-4.0 (Magenta RealTime 2, Google DeepMind)',
    extraFiles: [
      ModelFile(
        'spectrostream_decoder_step_v3.tflite',
        '$_mrtUrl/spectrostream_decoder_step_v3.tflite',
        159072384,
      ),
      ModelFile(
        'mrt2_small_fused_b1.tflite',
        '$_mrtUrl/mrt2_small_fused_b1.tflite',
        939446224,
        optional: true,
      ),
      ModelFile(
        'musiccoca/text_encoder.tflite',
        '$_musicCocaUrl/text_encoder.tflite',
        418674324,
      ),
      ModelFile(
        'musiccoca/mapper.tflite',
        '$_musicCocaUrl/mapper.tflite',
        86166664,
      ),
      ModelFile(
        'musiccoca/pretrained_vector_quantizer.tflite',
        '$_musicCocaUrl/pretrained_vector_quantizer.tflite',
        72422108,
      ),
      ModelFile('musiccoca/spm.model', '$_musicCocaUrl/spm.model', 517448),
      ModelFile(
        'musiccoca/audio_preprocessor.tflite',
        '$_musicCocaUrl/audio_preprocessor.tflite',
        8729640,
        optional: true,
      ),
      ModelFile(
        'musiccoca/music_encoder.tflite',
        '$_musicCocaUrl/music_encoder.tflite',
        370935584,
        optional: true,
      ),
    ],
  );

  static final all = <ModelSpec>[
    realEsrganX4v3,
    kokoro82m,
    qwen3Tts06b,
    mrt2Small,
  ];
}
