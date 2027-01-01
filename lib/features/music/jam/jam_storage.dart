import '../../../core/settings.dart';
import '../collider/collider_storage.dart';

/// Jam keeps its state in the same kind of store as the Collider, under its
/// own key.
class SettingsJamStorage implements ColliderStorage {
  SettingsJamStorage(this.settings);
  final AppSettings settings;

  @override
  Map<String, Object?> load() => settings.useCaseParams('jam');
  @override
  void save(Map<String, Object?> data) =>
      settings.setUseCaseParams('jam', data);
}

/// Guidance of the drum track; Jam never shows it (Magenta RealTime's Jam
/// leaves the drums at this value).
const jamCfgDrums = 4.0;

const jamBufferSizes = [2048, 4096, 8192];

/// User-adjustable values that persist between launches.
class JamSettings {
  const JamSettings({
    this.temperature = 1.1,
    this.topK = 50,
    this.cfgNotes = 2.4,
    this.cfgStyle = 1.6,
    this.drumless = false,
    this.autoStrum = false,
    this.volumeDb = 0,
    this.bufferSize = 4096,
    this.seed = 0,
  });

  final double temperature;
  final int topK;

  /// "Notes" and "Style" strength, 0..5.
  final double cfgNotes, cfgStyle;
  final bool drumless;

  /// Signals note onsets to the model (the model plays a strum or a fresh
  /// note when a key goes down) instead of marking every held key "active".
  final bool autoStrum;
  final double volumeDb;
  final int bufferSize;
  final int seed;

  JamSettings copyWith({
    double? temperature,
    int? topK,
    double? cfgNotes,
    double? cfgStyle,
    bool? drumless,
    bool? autoStrum,
    double? volumeDb,
    int? bufferSize,
    int? seed,
  }) => JamSettings(
    temperature: temperature ?? this.temperature,
    topK: topK ?? this.topK,
    cfgNotes: cfgNotes ?? this.cfgNotes,
    cfgStyle: cfgStyle ?? this.cfgStyle,
    drumless: drumless ?? this.drumless,
    autoStrum: autoStrum ?? this.autoStrum,
    volumeDb: volumeDb ?? this.volumeDb,
    bufferSize: bufferSize ?? this.bufferSize,
    seed: seed ?? this.seed,
  );

  Map<String, Object?> toJson() => {
    'temperature': temperature,
    'topK': topK,
    'cfgNotes': cfgNotes,
    'cfgStyle': cfgStyle,
    'drumless': drumless,
    'autoStrum': autoStrum,
    'volumeDb': volumeDb,
    'bufferSize': bufferSize,
    'seed': seed,
  };

  static JamSettings fromJson(Object? j) {
    const d = JamSettings();
    if (j is! Map) return d;
    double readNum(String k, double fallback, double lo, double hi) =>
        ((j[k] as num?) ?? fallback).toDouble().clamp(lo, hi);
    return JamSettings(
      temperature: readNum('temperature', d.temperature, 0, 3),
      topK: ((j['topK'] as num?) ?? d.topK).toInt().clamp(1, 1024),
      cfgNotes: readNum('cfgNotes', d.cfgNotes, 0, 5),
      cfgStyle: readNum('cfgStyle', d.cfgStyle, 0, 5),
      drumless: j['drumless'] as bool? ?? d.drumless,
      autoStrum: j['autoStrum'] as bool? ?? d.autoStrum,
      volumeDb: readNum('volumeDb', d.volumeDb, -60, 0),
      bufferSize: jamBufferSizes.contains(j['bufferSize'])
          ? j['bufferSize'] as int
          : d.bufferSize,
      seed: ((j['seed'] as num?) ?? d.seed).toInt() & 0xFFFFFFFF,
    );
  }
}
