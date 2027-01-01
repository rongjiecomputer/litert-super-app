import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import '../engine/conditioning.dart';
import '../engine/mrt_engine.dart' show mrtFrameSamples, mrtSampleRate;
import 'mrt_audio_native.dart' as n;

/// Cell indices of the shared control block; keep in step with the `CTL_*`
/// enum in native/mrt_audio.c (checked by test/music/audio_ring_test.dart).
abstract final class MrtCtl {
  static const volumeDb = 0;
  static const paused = 1;
  static const priming = 2;
  static const envRestart = 3;
  static const resetReq = 4;
  static const temperature = 5;
  static const topK = 6;
  static const cfgStyle = 7;
  static const cfgNotes = 8;
  static const cfgDrums = 9;
  static const onsetMode = 10;
  static const unmaskWidth = 11;
  static const drumless = 12;
  static const seed = 13;
  static const seedGen = 14;
  static const weightsGen = 15;
  static const weight0 = 16;
  static const weightCount = 8;
  static const frameMs = 24;
  static const frameMsAvg = 25;
  static const frameMsMax = 26;
  static const framesGenerated = 27;
  static const state = 28;
  static const encoding = 29;
  static const resetsDone = 30;
  static const underrunEvents = 31;
  static const underrunFrames = 32;
  static const peakL = 33;
  static const peakR = 34;
  static const callbacks = 35;
  static const framesPlayed = 36;
  static const promptsApplied = 37;
  static const solo = 38;
  static const used = 39;
}

/// What the playback task is doing (`MrtCtl.state`).
enum PlaybackPhase { stopped, priming, playing, paused }

/// Note events in the UI -> worker queue.
abstract final class NoteEvent {
  static const on = 1 << 8;
  static const off = 2 << 8;
  static const allOff = 3 << 8;
}

/// One native audio object: the miniaudio device, the stereo ring and the
/// shared control block. The owning instance ([MusicAudio.create]) lives in
/// the UI isolate; the worker isolate [MusicAudio.attach]es to the same
/// memory by [address]. The owner must outlive every attached view.
///
/// Roles: the inference isolate is the only ring producer, the device
/// callback the only consumer, and each control cell has one writer (see the
/// comments in native/mrt_audio.c).
class MusicAudio {
  MusicAudio.create() : _owner = true, _a = n.mrt_audio_create() {
    if (_a == nullptr) throw StateError('Out of memory creating audio ring');
    _init();
  }

  MusicAudio.attach(int address)
    : _owner = false,
      _a = Pointer<Void>.fromAddress(address) {
    _init();
  }

  void _init() {
    final cells = n.mrt_ctl_cells();
    if (cells != MrtCtl.used) {
      throw StateError('mrt_audio control layout mismatch: $cells cells');
    }
    _stage = calloc<Float>(2 * mrtFrameSamples);
    _noteOut = calloc<Int32>(1);
  }

  final bool _owner;
  final Pointer<Void> _a;
  late final Pointer<Float> _stage;
  late final Pointer<Int32> _noteOut;
  var _disposed = false;

  /// Address of the native object, for [MusicAudio.attach] in another isolate.
  int get address => _a.address;

  static const sampleRate = mrtSampleRate;

  /// Physical ring capacity per channel; buffer sizes above it are clamped.
  static int get physicalCapacity => n.mrt_ring_physical_capacity();

  // ---- Device ---------------------------------------------------------------

  /// Opens the default output device (WASAPI shared on Windows). Throws with
  /// the miniaudio message on failure.
  void start() {
    final err = calloc<Uint8>(256);
    try {
      final r = n.mrt_audio_start(_a, err, 256);
      if (r != 0) {
        throw StateError(
          'Audio device failed ($r): ${err.cast<Utf8>().toDartString()}',
        );
      }
    } finally {
      calloc.free(err);
    }
  }

  void stop() => n.mrt_audio_stop(_a);
  bool get isStarted => n.mrt_audio_is_started(_a) != 0;

  /// Device-side buffering in frames at 48 kHz (0 until started).
  int get deviceLatencyFrames => n.mrt_audio_device_latency_frames(_a);

  /// Pulls [frames] of interleaved stereo through the callback's code path
  /// without a device (tests). Throws while the device is started.
  Float32List render(int frames) {
    final out = calloc<Float>(frames * 2);
    try {
      if (n.mrt_audio_render(_a, out, frames) != 0) {
        throw StateError('render() while the device is running');
      }
      return Float32List.fromList(out.asTypedList(frames * 2));
    } finally {
      calloc.free(out);
    }
  }

  // ---- Ring -----------------------------------------------------------------

  int get virtualCapacity => n.mrt_ring_virtual_capacity(_a);
  set virtualCapacity(int frames) =>
      n.mrt_ring_set_virtual_capacity(_a, frames);

  /// Buffered frames not yet played.
  int get available => n.mrt_ring_available(_a);

  /// Frames the producer may write now ([physical]: ignore the virtual cap).
  int free({bool physical = false}) => n.mrt_ring_free(_a, physical ? 1 : 0);

  /// Producer only. Writes [frames] frames from [planar] (left block then
  /// right block, each [frames] long, starting at [offset]); all or nothing.
  bool write(
    Float32List planar, {
    int frames = mrtFrameSamples,
    int offset = 0,
    bool physical = false,
  }) {
    if (frames > mrtFrameSamples) throw ArgumentError.value(frames, 'frames');
    final s = _stage.asTypedList(2 * mrtFrameSamples);
    s.setRange(0, frames, planar, offset);
    s.setRange(
      mrtFrameSamples,
      mrtFrameSamples + frames,
      planar,
      offset + frames,
    );
    return n.mrt_ring_write(
          _a,
          _stage,
          _stage + mrtFrameSamples,
          frames,
          physical ? 1 : 0,
        ) !=
        0;
  }

  /// Producer only: the consumer discards everything written so far.
  void flush() => n.mrt_ring_flush(_a);

  // ---- Control cells --------------------------------------------------------

  int geti(int cell) => n.mrt_ctl_get_i32(_a, cell);
  void seti(int cell, int v) => n.mrt_ctl_set_i32(_a, cell, v);
  int addi(int cell, [int v = 1]) => n.mrt_ctl_add_i32(_a, cell, v);
  double getf(int cell) => n.mrt_ctl_get_f32(_a, cell);
  void setf(int cell, double v) => n.mrt_ctl_set_f32(_a, cell, v);

  /// Jam's Solo mode: the worker gates the output and ramps the note
  /// guidance while no key is held (SoloShaper).
  bool get solo => geti(MrtCtl.solo) != 0;
  set solo(bool v) => seti(MrtCtl.solo, v ? 1 : 0);

  bool get paused => geti(MrtCtl.paused) != 0;
  set paused(bool v) => seti(MrtCtl.paused, v ? 1 : 0);
  double get volumeDb => getf(MrtCtl.volumeDb);
  set volumeDb(double v) => setf(MrtCtl.volumeDb, v);

  /// Restarts the fade-in envelope (after a reset).
  void restartFadeIn() => addi(MrtCtl.envRestart);

  /// UI side: queues a note event; false when the queue is full.
  bool pushNote(int event) => n.mrt_ctl_note_push(_a, event) != 0;

  /// Worker side: next queued note event, or null.
  int? popNote() =>
      n.mrt_ctl_note_pop(_a, _noteOut) != 0 ? _noteOut.value : null;

  MrtSettings readSettings() => MrtSettings(
    temperature: getf(MrtCtl.temperature),
    topK: geti(MrtCtl.topK),
    cfgStyle: getf(MrtCtl.cfgStyle),
    cfgNotes: getf(MrtCtl.cfgNotes),
    cfgDrums: getf(MrtCtl.cfgDrums),
    onsetMode: OnsetMode.values[geti(MrtCtl.onsetMode).clamp(0, 1)],
    unmaskWidth: geti(MrtCtl.unmaskWidth),
    drumless: geti(MrtCtl.drumless) != 0,
  );

  void writeSettings(MrtSettings s) {
    setf(MrtCtl.temperature, s.temperature);
    seti(MrtCtl.topK, s.topK);
    setf(MrtCtl.cfgStyle, s.cfgStyle);
    setf(MrtCtl.cfgNotes, s.cfgNotes);
    setf(MrtCtl.cfgDrums, s.cfgDrums);
    seti(MrtCtl.onsetMode, s.onsetMode.index);
    seti(MrtCtl.unmaskWidth, s.unmaskWidth);
    seti(MrtCtl.drumless, s.drumless ? 1 : 0);
  }

  /// Seeds are unsigned 32-bit.
  int get seed => geti(MrtCtl.seed) & 0xFFFFFFFF;
  void setSeed(int v) {
    seti(MrtCtl.seed, v);
    addi(MrtCtl.seedGen);
  }

  void setWeights(List<double> w) {
    for (var i = 0; i < MrtCtl.weightCount; i++) {
      setf(MrtCtl.weight0 + i, i < w.length ? w[i] : 0);
    }
    addi(MrtCtl.weightsGen);
  }

  double weight(int i) => getf(MrtCtl.weight0 + i);

  PlaybackPhase get phase =>
      PlaybackPhase.values[geti(MrtCtl.state).clamp(0, 3)];

  /// Stops the device if this is the owner, frees native memory.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    calloc.free(_stage);
    calloc.free(_noteOut);
    if (_owner) n.mrt_audio_destroy(_a);
  }
}
