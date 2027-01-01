import 'dart:io';
import 'dart:typed_data';

import 'package:path/path.dart' as p;

import '../../../core/settings.dart';
import '../../tts/dsp/audio.dart';
import '../../upscale/ffmpeg.dart';
import '../engine/mrt_engine.dart';
import 'collider_math.dart';

/// Where the layout and settings are kept between launches.
abstract interface class ColliderStorage {
  Map<String, Object?> load();
  void save(Map<String, Object?> data);
}

class SettingsColliderStorage implements ColliderStorage {
  SettingsColliderStorage(this.settings);
  final AppSettings settings;

  @override
  Map<String, Object?> load() => settings.useCaseParams('collider');
  @override
  void save(Map<String, Object?> data) =>
      settings.setUseCaseParams('collider', data);
}

class MemoryColliderStorage implements ColliderStorage {
  Map<String, Object?> data = {};
  @override
  Map<String, Object?> load() => data;
  @override
  void save(Map<String, Object?> d) => data = Map.of(d);
}

/// A prompt as stored: positions are fractions of the canvas so a layout
/// survives a different window size.
class SavedPrompt {
  const SavedPrompt({
    required this.text,
    required this.u,
    required this.v,
    required this.colorIndex,
    this.audioPath,
  });

  final String text;
  final double u, v;
  final int colorIndex;
  final String? audioPath;

  Map<String, Object?> toJson() => {
    'text': text,
    'u': u,
    'v': v,
    'color': colorIndex,
    if (audioPath != null) 'audio': audioPath,
  };

  static SavedPrompt? fromJson(Object? j) {
    if (j is! Map) return null;
    final text = j['text'], u = j['u'], v = j['v'];
    if (text is! String || u is! num || v is! num) return null;
    return SavedPrompt(
      text: text,
      u: u.toDouble(),
      v: v.toDouble(),
      colorIndex: (j['color'] as num?)?.toInt() ?? 0,
      audioPath: j['audio'] as String?,
    );
  }
}

class SavedLayout {
  const SavedLayout(this.prompts, this.listenerU, this.listenerV);
  final List<SavedPrompt> prompts;
  final double listenerU, listenerV;

  Map<String, Object?> toJson() => {
    'prompts': [for (final p in prompts) p.toJson()],
    'listener': [listenerU, listenerV],
  };

  static SavedLayout? fromJson(Object? j) {
    if (j is! Map) return null;
    final list = j['prompts'], l = j['listener'];
    if (list is! List || l is! List || l.length != 2) return null;
    final prompts = [for (final e in list) ?SavedPrompt.fromJson(e)]
        .take(maxPrompts)
        .toList();
    if (prompts.isEmpty) return null;
    return SavedLayout(
      prompts,
      (l[0] as num).toDouble(),
      (l[1] as num).toDouble(),
    );
  }
}

/// User-adjustable values that persist with the layout.
class ColliderSettings {
  const ColliderSettings({
    this.temperature = 1.1,
    this.topK = 50,
    this.drumless = false,
    this.seed = 0,
    this.bufferSize = 8192,
    this.volumeDb = 0,
    this.collisions = true,
    this.sliderPos = 0.5,
  });

  final double temperature;
  final int topK;
  final bool drumless;
  final int seed, bufferSize;
  final double volumeDb;
  final bool collisions;
  final double sliderPos;

  ColliderSettings copyWith({
    double? temperature,
    int? topK,
    bool? drumless,
    int? seed,
    int? bufferSize,
    double? volumeDb,
    bool? collisions,
    double? sliderPos,
  }) => ColliderSettings(
    temperature: temperature ?? this.temperature,
    topK: topK ?? this.topK,
    drumless: drumless ?? this.drumless,
    seed: seed ?? this.seed,
    bufferSize: bufferSize ?? this.bufferSize,
    volumeDb: volumeDb ?? this.volumeDb,
    collisions: collisions ?? this.collisions,
    sliderPos: sliderPos ?? this.sliderPos,
  );

  Map<String, Object?> toJson() => {
    'temperature': temperature,
    'topK': topK,
    'drumless': drumless,
    'seed': seed,
    'bufferSize': bufferSize,
    'volumeDb': volumeDb,
    'collisions': collisions,
    'sliderPos': sliderPos,
  };

  static ColliderSettings fromJson(Object? j) {
    const d = ColliderSettings();
    if (j is! Map) return d;
    return ColliderSettings(
      temperature: ((j['temperature'] as num?) ?? d.temperature)
          .toDouble()
          .clamp(0.0, 3.0),
      topK: ((j['topK'] as num?) ?? d.topK).toInt().clamp(1, 1024),
      drumless: j['drumless'] as bool? ?? d.drumless,
      seed: ((j['seed'] as num?) ?? d.seed).toInt() & 0xFFFFFFFF,
      bufferSize: const [2048, 4096, 8192].contains(j['bufferSize'])
          ? j['bufferSize'] as int
          : d.bufferSize,
      volumeDb: ((j['volumeDb'] as num?) ?? d.volumeDb).toDouble().clamp(
        -60.0,
        0.0,
      ),
      collisions: j['collisions'] as bool? ?? d.collisions,
      sliderPos: ((j['sliderPos'] as num?) ?? d.sliderPos).toDouble().clamp(
        0.0,
        1.0,
      ),
    );
  }
}

/// Decodes a file to 16 kHz mono float for a MusicCoCa audio prompt, capped
/// at 10 s (one encoder clip).
typedef AudioPromptDecoder = Future<Float32List> Function(String path);

const audioPromptRate = 16000;
const audioPromptMaxSamples = audioPromptRate * 10;

AudioPromptDecoder ffmpegAudioPromptDecoder(String? ffmpegPath) =>
    (path) async {
      Float32List pcm;
      if (p.extension(path).toLowerCase() == '.wav') {
        try {
          final a = decodeWav(await File(path).readAsBytes());
          pcm = resample(a.samples, a.sampleRate, audioPromptRate);
        } on FormatException {
          pcm = await _ffmpeg(path, ffmpegPath);
        }
      } else {
        pcm = await _ffmpeg(path, ffmpegPath);
      }
      if (pcm.length > audioPromptMaxSamples) {
        pcm = Float32List.sublistView(pcm, 0, audioPromptMaxSamples);
      }
      if (pcm.isEmpty) throw const FormatException('The file has no audio');
      return pcm;
    };

Future<Float32List> _ffmpeg(String path, String? override) async {
  final ff = await FfmpegTools.locate(override: override);
  if (ff == null) {
    throw StateError(
      'Only WAV can be read without ffmpeg (set it in Settings)',
    );
  }
  return (await ff.decodeAudio(path, sampleRate: audioPromptRate)).$1;
}

/// Where the converted model files are: `MRT_MODEL_DIR` (development, e.g.
/// tools/mrt/.out) or the installed `~/.litert-lm/models/mrt2-small`.
/// MusicCoCa is taken from the override's `musiccoca/` folder when present,
/// else from the installed one.
class ColliderModelLocation {
  ColliderModelLocation._(this.paths, this.overridden);

  final MrtModelPaths paths;
  final bool overridden;

  factory ColliderModelLocation.resolve({Map<String, String>? environment}) {
    final env = environment ?? Platform.environment;
    final dir = env['MRT_MODEL_DIR'];
    final installed = MrtModelPaths.installed();
    if (dir == null || dir.trim().isEmpty) {
      return ColliderModelLocation._(installed, false);
    }
    final own = p.join(dir, 'musiccoca');
    final mc = Directory(own).existsSync() ? own : installed.musicCocaDir;
    return ColliderModelLocation._(
      MrtModelPaths(dir: dir, musicCocaDir: mc),
      true,
    );
  }

  /// Generator options: fp32 when `MRT_PRECISION=fp32`, or when the optional
  /// fp32 fused graph was downloaded and `MRT_PRECISION` does not say dyn8.
  MrtOptions options({Map<String, String>? environment}) {
    final want = (environment ?? Platform.environment)['MRT_PRECISION'];
    final fp32 = switch (want?.trim().toLowerCase()) {
      'fp32' => true,
      'dyn8' => false,
      _ => File(p.join(paths.dir, paths.fused)).existsSync(),
    };
    return MrtOptions(precision: fp32 ? MrtPrecision.fp32 : MrtPrecision.dyn8);
  }

  /// Required files that are not there (absolute paths), for the generator
  /// mode and precision of [options].
  List<String> missing(MrtOptions options) {
    final g = options.precision;
    final generator = switch (options.mode) {
      MrtGeneratorMode.split => [paths.temporal, paths.depth],
      MrtGeneratorMode.depthFrame => [paths.temporal, paths.depthFrame],
      MrtGeneratorMode.fused => [paths.fused],
    };
    return [
      for (final f in generator)
        if (!File(p.join(paths.dir, g.file(f))).existsSync())
          p.join(paths.dir, g.file(f)),
      if (!File(p.join(paths.dir, paths.decoder)).existsSync())
        p.join(paths.dir, paths.decoder),
      for (final f in const [
        'text_encoder.tflite',
        'mapper.tflite',
        'pretrained_vector_quantizer.tflite',
        'spm.model',
      ])
        if (!File(p.join(paths.musicCocaDir, f)).existsSync())
          p.join(paths.musicCocaDir, f),
    ];
  }
}
