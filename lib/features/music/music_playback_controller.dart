import 'dart:async';
import 'dart:isolate';

import 'package:flutter/foundation.dart';

import '../../core/inference/inference_worker.dart';
import '../../core/metrics/run_metrics.dart';
import 'audio/music_audio.dart';
import 'audio/play_music_task.dart';
import 'engine/conditioning.dart';
import 'engine/mrt_engine.dart';
import 'engine/mrt_tasks.dart';
import 'musiccoca/musiccoca.dart';

enum MusicSessionState { unloaded, loading, paused, playing, error }

/// Allowed ring fill targets (frames per channel): latency vs. tolerance
/// for slow frames.
const musicBufferSizes = [2048, 4096, 8192];

/// One snapshot of the live numbers, polled from native memory at ~25 Hz.
@immutable
class MusicMetrics {
  const MusicMetrics({
    this.phase = PlaybackPhase.stopped,
    this.frameMs = 0,
    this.frameMsAvg = 0,
    this.frameMsMax = 0,
    this.ringFrames = 0,
    this.ringCapacity = 0,
    this.underrunEvents = 0,
    this.underrunFrames = 0,
    this.dropping = false,
    this.peakL = 0,
    this.peakR = 0,
    this.latencyMs = 0,
    this.encoding = false,
    this.framesGenerated = 0,
  });

  static const idle = MusicMetrics();

  final PlaybackPhase phase;

  /// Last frame, mean and max of the last 25 frames (ms of wall time).
  final double frameMs, frameMsAvg, frameMsMax;
  final int ringFrames, ringCapacity;

  /// Device callbacks that ran dry, and the missing frames, since the last
  /// reset.
  final int underrunEvents, underrunFrames;

  /// An underrun happened within the last second.
  final bool dropping;
  final double peakL, peakR;

  /// Buffered audio plus device buffering, in ms: how long a note takes to
  /// be heard once the model has generated it.
  final double latencyMs;

  /// MusicCoCa is encoding a prompt (generation is paused meanwhile).
  final bool encoding;
  final int framesGenerated;

  /// Mean frame time as a share of the 40 ms real-time budget.
  double get budgetPercent => frameMsAvg / 40.0 * 100;
  bool get overBudget => frameMsAvg > 40.0;
}

/// Engine and audio device for the music use cases (Jam, Collider), driven
/// from the UI isolate.
///
/// The session lives between [load] and [unload]: the engine is resident in
/// the shared worker, a [PlayMusicTask] runs there (idle while paused), and
/// a native [MusicAudio] holds the device, the ring and the control block.
/// Numeric parameters, notes, volume and metrics cross isolates through that
/// control block without messages; prompt contents go through the task's
/// port. If another use case loads its model, [onEvicted] ends the session.
class MusicPlaybackController {
  MusicPlaybackController({
    Future<InferenceWorker> Function()? workerProvider,
    this.paths,
    this.options = const MrtOptions(),
    this.label = 'Music',
    this.onEvicted,
    this.loadTaskFactory,
    this.playTaskFactory,
  }) : _workerProvider = workerProvider ?? InferenceWorker.shared;

  final MrtOptions options;
  final String label;

  /// Called after the session was torn down because another use case took
  /// the worker.
  final void Function()? onEvicted;

  final Future<InferenceWorker> Function() _workerProvider;

  /// Model files; null: the installed location.
  final MrtModelPaths? paths;

  /// Overrides for tests: what to load, and which task generates audio.
  final WorkerTask<Object?> Function()? loadTaskFactory;
  final PlayMusicTask Function(int audioAddress, List<PromptSlot> slots)?
  playTaskFactory;

  final _metrics = ValueNotifier<MusicMetrics>(MusicMetrics.idle);
  final _state = ValueNotifier<MusicSessionState>(MusicSessionState.unloaded);
  final _promptEvents = StreamController<Object>.broadcast();
  final _recording = ValueNotifier<bool>(false);
  final _rendering = ValueNotifier<bool>(false);
  Completer<RecordingStatus>? _recordAck;

  ValueListenable<MusicMetrics> get metrics => _metrics;
  ValueListenable<MusicSessionState> get state => _state;

  /// The live output is being written to a WAV file ([startRecording]).
  ValueListenable<bool> get recording => _recording;

  /// An offline render holds the engine ([renderOffline]); live playback is
  /// suspended meanwhile.
  ValueListenable<bool> get rendering => _rendering;

  /// Generation number of the latest content command (echoed in
  /// [PromptStatusEvent] and [PromptsResolved]).
  int get promptGeneration => _promptGeneration;

  /// [PromptStatusEvent]s and [PromptsResolved] replies of the running task.
  Stream<Object> get promptEvents => _promptEvents.stream;

  String? error;

  /// Result of the last playback task, with its time profile, once it ended
  /// (after [unload] or a render).
  PlayStats? lastPlayStats;

  WorkerClient? _client;
  MusicAudio? _audio;
  Future<void>? _playFuture;
  SendPort? _commands;
  Object? _queuedCommand;
  Timer? _poll;
  Future<void>? _teardown;

  // Settings are kept here so they survive between sessions.
  double _volumeDb = 0;
  int _bufferFrames = 4096;
  MrtSettings _settings = const MrtSettings();
  int _seed = 0;
  var _solo = false;
  var _slots = const <PromptSlot>[];
  var _slotSignature = const <String?>[];
  var _promptGeneration = 0;
  var _wantPlay = false;
  var _underrunBase = (0, 0);
  var _lastUnderrunFrames = 0;
  var _lastDropAt = const Duration(seconds: -10);
  final _clock = Stopwatch()..start();

  bool get isLoaded =>
      _audio != null && _state.value != MusicSessionState.loading;

  /// Direct access for tests and advanced use.
  MusicAudio? get audio => _audio;

  // ---- Session ----------------------------------------------------------------

  /// Opens the audio device, loads the engine and starts the (paused)
  /// playback task. Use [setPrompts] first or right after to choose the style.
  Future<LoadInfo?> load() async {
    if (_state.value == MusicSessionState.loading) {
      throw StateError('Already loading');
    }
    await unload();
    error = null;
    _state.value = MusicSessionState.loading;
    final audio = MusicAudio.create();
    _audio = audio;
    // A fresh native object counts underruns from zero again.
    _underrunBase = (0, 0);
    _lastUnderrunFrames = 0;
    try {
      audio
        ..paused = true
        ..volumeDb = _volumeDb
        ..virtualCapacity = _bufferFrames
        ..writeSettings(_settings)
        ..solo = _solo
        ..setSeed(_seed)
        ..setWeights([for (final s in _slots) s.weight]);
      audio.start();
      final worker = await _workerProvider();
      final client = _client ??= worker.client(label, onEvicted: _evicted);
      final loadTask =
          loadTaskFactory?.call() ??
          LoadMrtTask(paths ?? MrtModelPaths.installed(), options);
      final play =
          playTaskFactory?.call(audio.address, _slots) ??
          PlayMusicTask(audioAddress: audio.address, initialSlots: _slots);
      final info = await client.exclusive(() async {
        final r = await client.load(loadTask);
        // Not awaited: it runs until the session ends. The lease is released
        // right away; another use case taking the worker evicts this session.
        _playFuture = client
            .run(play, onProgress: _onProgress)
            .then<void>((s) => lastPlayStats = s, onError: _playEnded);
        return r;
      });
      _poll = Timer.periodic(
        const Duration(milliseconds: 40),
        (_) => _sample(),
      );
      _state.value = _wantPlay
          ? MusicSessionState.playing
          : MusicSessionState.paused;
      audio.paused = !_wantPlay;
      return info is LoadInfo ? info : null;
    } catch (e) {
      error = '$e';
      await _end(unloadModel: true);
      _state.value = MusicSessionState.error;
      rethrow;
    }
  }

  /// Ends the session: closes the device first, then stops the task and
  /// frees the engine.
  Future<void> unload() => _end(unloadModel: true);

  void _evicted(WorkerClient by) {
    _end(unloadModel: false).whenComplete(() => onEvicted?.call());
  }

  void _playEnded(Object e, StackTrace st) {
    if (e is WorkerCancelled || _audio == null) return;
    error = '$e';
    _state.value = MusicSessionState.error;
    _end(unloadModel: true);
  }

  Future<void> _end({required bool unloadModel}) {
    final running = _teardown;
    if (running != null) return running;
    if (_audio == null && !(unloadModel && (_client?.isResident ?? false))) {
      return Future.value();
    }
    return _teardown = _endNow(unloadModel)
        .whenComplete(() => _teardown = null);
  }

  Future<void> _endNow(bool unloadModel) async {
    _poll?.cancel();
    _poll = null;
    final audio = _audio;
    audio?.stop();
    _client?.cancel();
    try {
      await _playFuture;
    } catch (_) {}
    _playFuture = null;
    _commands = null;
    _queuedCommand = null;
    _recording.value = false;
    _recordAck?.complete(const RecordingStatus(null, 0, false, null));
    _recordAck = null;
    audio?.dispose();
    _audio = null;
    if (unloadModel) {
      final c = _client;
      if (c != null && c.isResident) {
        try {
          await c.exclusive(c.unload);
        } catch (_) {}
      }
    }
    if (_state.value != MusicSessionState.error) {
      _state.value = MusicSessionState.unloaded;
    }
    _metrics.value = MusicMetrics.idle;
  }

  // ---- Transport --------------------------------------------------------------

  /// Resumes (or starts) generation; the model runs only while playing.
  void play() {
    _wantPlay = true;
    final a = _audio;
    if (a == null || _state.value == MusicSessionState.loading) return;
    a.paused = false;
    _state.value = MusicSessionState.playing;
  }

  void pause() {
    _wantPlay = false;
    final a = _audio;
    if (a == null || _state.value == MusicSessionState.loading) return;
    a.paused = true;
    _state.value = MusicSessionState.paused;
  }

  void togglePlay() => _wantPlay ? pause() : play();

  /// Clears the model's state, then fades the music back in. Keys that are
  /// still held down keep sounding (the task presses them again).
  void reset() {
    final a = _audio;
    if (a == null) return;
    _underrunBase = (
      a.geti(MrtCtl.underrunEvents),
      a.geti(MrtCtl.underrunFrames),
    );
    a.addi(MrtCtl.resetReq);
  }

  // ---- Live parameters ---------------------------------------------------------

  /// -60 (silent) to 0 dB, smoothed over 10 ms.
  void setVolumeDb(double db) {
    _volumeDb = db.clamp(-60.0, 0.0);
    _audio?.volumeDb = _volumeDb;
  }

  /// One of [musicBufferSizes], in frames at 48 kHz.
  void setBufferSize(int frames) {
    if (!musicBufferSizes.contains(frames)) {
      throw ArgumentError.value(frames, 'frames', 'one of $musicBufferSizes');
    }
    _bufferFrames = frames;
    _audio?.virtualCapacity = frames;
  }

  int get bufferSize => _bufferFrames;

  void setSettings(MrtSettings s) {
    _settings = s;
    _audio?.writeSettings(s);
  }

  MrtSettings get settings => _settings;

  /// Jam's Solo mode (output gate and note-guidance ramp, see SoloShaper).
  /// Unmask width and the `SOLO` prompt prefix are the caller's business.
  void setSolo(bool on) {
    _solo = on;
    _audio?.solo = on;
  }

  bool get solo => _solo;

  /// Unsigned 32-bit; restarts the noise stream right away.
  void setSeed(int seed) {
    _seed = seed & 0xFFFFFFFF;
    _audio?.setSeed(_seed);
  }

  /// Sets the prompts (up to [MusicCoca.maxPrompts] and the 8 weight cells).
  /// A weight-only change re-blends cached embeddings without any message to
  /// the worker; new text or audio goes through the task's port. [resetAfter]
  /// resets the model once the new style is applied.
  void setPrompts(List<PromptSlot> slots, {bool resetAfter = false}) {
    if (slots.length > MusicCoca.maxPrompts) {
      throw ArgumentError('At most ${MusicCoca.maxPrompts} prompts');
    }
    _slots = List.unmodifiable(slots);
    final weights = [for (final s in slots) s.weight];
    final sig = [
      for (final s in slots)
        s.audioKey != null ? 'a:${s.audioKey}' : 't:${s.text}',
    ];
    final contentChanged = !listEquals(sig, _slotSignature);
    _slotSignature = sig;
    final a = _audio;
    // Weights first: the task reads them when it applies the contents.
    a?.setWeights(weights);
    if (a == null || !(contentChanged || resetAfter)) return;
    final cmd = SetPromptsCommand(
      [...slots],
      ++_promptGeneration,
      resetAfter: resetAfter,
    );
    final port = _commands;
    if (port != null) {
      port.send(cmd);
    } else {
      // Task not up yet (session loading); it is also given the slots
      // directly, so only a reset request needs to wait.
      _queuedCommand = cmd;
    }
  }

  // ---- Recording and offline render -------------------------------------------

  /// Starts writing the generated audio (before volume and fade-in) to a
  /// 16-bit stereo WAV at [path]. Only frames generated while playing are
  /// recorded. Throws if the file cannot be created.
  Future<void> startRecording(String path) async {
    final port = _commands;
    if (port == null) throw StateError('No running session');
    if (_recording.value || _recordAck != null) {
      throw StateError('Already recording');
    }
    final ack = _recordAck = Completer<RecordingStatus>();
    port.send(RecordCommand(path));
    final r = await ack.future.timeout(const Duration(seconds: 5));
    if (r.error != null) throw StateError(r.error!);
  }

  /// Finishes the WAV file; null if nothing was being recorded.
  Future<RecordingStatus?> stopRecording() async {
    final port = _commands;
    if (!_recording.value || port == null || _recordAck != null) return null;
    final ack = _recordAck = Completer<RecordingStatus>();
    port.send(const RecordCommand(null));
    return ack.future.timeout(const Duration(seconds: 5));
  }

  /// Renders [seconds] of audio from the current prompts, settings and seed
  /// with the resident engine, calling [onAudio] with interleaved stereo
  /// chunks. Live playback is stopped for the duration and restarted after
  /// (also when cancelled with [cancelRender], which throws
  /// [WorkerCancelled]).
  Future<RenderStats> renderOffline({
    required double seconds,
    required void Function(Float32List interleaved) onAudio,
    void Function(int done, int total)? onProgress,
  }) async {
    final client = _client;
    final audio = _audio;
    if (client == null || audio == null || !isLoaded) {
      throw StateError('Model not loaded');
    }
    if (_rendering.value) throw StateError('Already rendering');
    _rendering.value = true;
    try {
      if (_recording.value) await stopRecording();
      audio.paused = true;
      _state.value = MusicSessionState.paused;
      client.cancel();
      try {
        await _playFuture;
      } catch (_) {}
      _playFuture = null;
      _commands = null;
      final task = RenderMusicTask(
        slots: _slots,
        seconds: seconds,
        settings: _settings,
        seed: _seed,
      );
      try {
        return await client.exclusive(
          () => client.run(
            task,
            onProgress: (m) {
              if (m is MusicAudioChunk) {
                onAudio(m.materialize());
              } else if (m is RenderProgress) {
                onProgress?.call(m.done, m.total);
              }
            },
          ),
        );
      } finally {
        await _restartPlay();
      }
    } finally {
      _rendering.value = false;
    }
  }

  void cancelRender() {
    if (_rendering.value) _client?.cancel();
  }

  Future<void> _restartPlay() async {
    final audio = _audio, client = _client;
    if (audio == null || client == null || !client.isResident) return;
    final play =
        playTaskFactory?.call(audio.address, _slots) ??
        PlayMusicTask(audioAddress: audio.address, initialSlots: _slots);
    await client.exclusive(() async {
      _playFuture = client
          .run(play, onProgress: _onProgress)
          .then<void>((s) => lastPlayStats = s, onError: _playEnded);
    });
    audio.paused = !_wantPlay;
    _state.value = _wantPlay
        ? MusicSessionState.playing
        : MusicSessionState.paused;
  }

  // ---- Notes (Jam) --------------------------------------------------------------

  bool noteOn(int pitch) =>
      _audio?.pushNote(NoteEvent.on | (pitch & 0x7F)) ?? false;
  bool noteOff(int pitch) =>
      _audio?.pushNote(NoteEvent.off | (pitch & 0x7F)) ?? false;
  bool allNotesOff() => _audio?.pushNote(NoteEvent.allOff) ?? false;

  // ---- Internals ----------------------------------------------------------------

  void _onProgress(Object m) {
    switch (m) {
      case PlayReady(:final commands):
        _commands = commands;
        final q = _queuedCommand;
        if (q != null) {
          _queuedCommand = null;
          commands.send(q);
        }
      case PromptStatusEvent() || PromptsResolved():
        if (!_promptEvents.isClosed) _promptEvents.add(m);
      case RecordingStatus():
        _recording.value = m.active;
        _recordAck?.complete(m);
        _recordAck = null;
    }
  }

  void _sample() {
    final a = _audio;
    if (a == null) return;
    final events = a.geti(MrtCtl.underrunEvents) - _underrunBase.$1;
    final frames = a.geti(MrtCtl.underrunFrames) - _underrunBase.$2;
    if (frames > _lastUnderrunFrames) _lastDropAt = _clock.elapsed;
    _lastUnderrunFrames = frames;
    final avail = a.available;
    _metrics.value = MusicMetrics(
      phase: a.phase,
      frameMs: a.getf(MrtCtl.frameMs),
      frameMsAvg: a.getf(MrtCtl.frameMsAvg),
      frameMsMax: a.getf(MrtCtl.frameMsMax),
      ringFrames: avail,
      ringCapacity: a.virtualCapacity,
      underrunEvents: events,
      underrunFrames: frames,
      dropping: _clock.elapsed - _lastDropAt < const Duration(seconds: 1),
      peakL: a.getf(MrtCtl.peakL),
      peakR: a.getf(MrtCtl.peakR),
      latencyMs: (avail + a.deviceLatencyFrames) / mrtSampleRate * 1000,
      encoding: a.geti(MrtCtl.encoding) != 0,
      framesGenerated: a.geti(MrtCtl.framesGenerated),
    );
  }

  Future<void> dispose() async {
    await unload();
    await _promptEvents.close();
    _metrics.dispose();
    _state.dispose();
    _recording.dispose();
    _rendering.dispose();
  }
}
