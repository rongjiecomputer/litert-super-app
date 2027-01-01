import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import '../../../core/inference/inference_worker.dart';
import '../engine/conditioning.dart';
import '../engine/mrt_engine.dart';
import '../engine/solo_shaper.dart';
import '../engine/wav_writer.dart';
import '../musiccoca/musiccoca.dart';
import 'music_audio.dart';

/// What [PlayMusicTask] needs from a generator; [MrtFrameSource] adapts the
/// resident [MrtEngine], tests supply fakes.
abstract interface class MusicFrameSource {
  /// Planar 2 x [mrtFrameSamples] floats, or null for a latency frame.
  Float32List? generateFrame();
  void reset();
  set settings(MrtSettings value);
  set seed(int value);
  NoteTracker get notes;
  MusicCocaResult? setPrompts(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  });
}

class MrtFrameSource implements MusicFrameSource {
  MrtFrameSource(this.engine);
  final MrtEngine engine;

  @override
  Float32List? generateFrame() => engine.generateFrame();
  @override
  void reset() => engine.reset();
  @override
  set settings(MrtSettings value) => engine.settings = value;
  @override
  set seed(int value) => engine.seed = value;
  @override
  NoteTracker get notes => engine.notes;
  @override
  MusicCocaResult? setPrompts(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  }) => engine.setPrompts(slots, onStatus: onStatus);
}

// ---- Messages ---------------------------------------------------------------

/// Progress message: the task is listening for [SetPromptsCommand]s here.
class PlayReady {
  const PlayReady(this.commands);
  final SendPort commands;
}

/// UI -> task (through [PlayReady.commands]): the contents of the prompt
/// slots. Their weights come from the control block, so weight-only changes
/// never travel through here.
class SetPromptsCommand {
  const SetPromptsCommand(
    this.slots,
    this.generation, {
    this.resetAfter = false,
  });
  final List<PromptSlot> slots;

  /// Echoed in the replies so the UI can ignore stale ones.
  final int generation;

  /// Reset the model once the new style is in (Jam does after every prompt).
  final bool resetAfter;
}

/// Progress message: slot [slot] of command [generation] changed status.
class PromptStatusEvent {
  const PromptStatusEvent(this.generation, this.slot, this.status);
  final int generation, slot;
  final PromptStatus status;
}

/// Progress message: command [generation] was applied ([error] otherwise).
class PromptsResolved {
  const PromptsResolved(this.generation, this.result, this.error);
  final int generation;
  final MusicCocaResult? result;
  final String? error;
}

/// UI -> task: start recording the generated frames to the WAV file at
/// [path], or stop recording when [path] is null.
class RecordCommand {
  const RecordCommand(this.path);
  final String? path;
}

/// Progress message: the recording started ([active]) or ended. [frames] is
/// the number of 48 kHz frames in the finished file; [error] is set when the
/// file could not be written.
class RecordingStatus {
  const RecordingStatus(this.path, this.frames, this.active, this.error);
  final String? path;
  final int frames;
  final bool active;
  final String? error;
}

class PlayStats {
  const PlayStats({
    required this.frames,
    required this.resets,
    required this.wallMs,
    this.profile = const {},
  });
  final int frames, resets;
  final double wallMs;

  /// Where the loop spent its time: `<stage>_ms` totals, `<stage>_n` counts
  /// and `<stage>_max` worst cases for `gen` (frame generation), `apply`
  /// (prompt updates; `text`, `mapper` and `quant` are its MusicCoCa stages),
  /// `sleep` (waiting for ring space or paused) and `prime` (reset bursts).
  final Map<String, double> profile;
}

// ---- Task -------------------------------------------------------------------

/// Generates music for the real-time output until cancelled.
///
/// Runs in the worker isolate next to the resident engine and is the ring's
/// only producer. Live parameters arrive through the native control block
/// (the [MusicAudio] at [audioAddress], read between frames without any
/// messaging); only prompt contents, which are not plain numbers, come
/// through a port the task opens and announces with [PlayReady]. Results and
/// metrics go back the same way in reverse: metrics through the control
/// block, prompt results as progress messages.
///
/// The task starts paused (the model stays idle) until the UI clears the
/// paused flag; every start and reset runs the reset sequence below.
class PlayMusicTask extends WorkerTask<PlayStats> {
  const PlayMusicTask({
    required this.audioAddress,
    this.initialSlots = const [],
    this.primeFrames = 3,
  });

  final int audioAddress;

  /// Prompt contents to encode before the first frame.
  final List<PromptSlot> initialSlots;
  final int primeFrames;

  MusicFrameSource openSource(WorkerContext ctx) =>
      MrtFrameSource(ctx.requireEngine<MrtEngine>());

  @override
  Future<PlayStats> run(WorkerContext ctx) async {
    final audio = MusicAudio.attach(audioAddress);
    final commands = ReceivePort();
    try {
      return await _PlayLoop(
        ctx,
        audio,
        openSource(ctx),
        commands,
        initialSlots,
        primeFrames,
      ).run();
    } finally {
      commands.close();
      audio.seti(MrtCtl.state, PlaybackPhase.stopped.index);
      audio.seti(MrtCtl.encoding, 0);
      audio.seti(MrtCtl.priming, 0);
      audio.dispose();
    }
  }
}

const _frameWindow = 25;

class _PlayLoop {
  _PlayLoop(
    this.ctx,
    this.audio,
    this.source,
    this.port,
    List<PromptSlot> initial,
    this.primeFrames,
  ) : _slots = [...initial],
      _promptsDirty = initial.isNotEmpty;

  final WorkerContext ctx;
  final MusicAudio audio;
  final MusicFrameSource source;
  final ReceivePort port;
  final int primeFrames;

  List<PromptSlot> _slots;
  var _promptsDirty = false;
  var _resetAfterPrompts = false;
  var _promptGeneration = 0;
  var _needReset = true;
  var _seenResetReq = 0;
  var _seenSeedGen = 0, _seenWeightsGen = -1;
  var _frames = 0, _resets = 0;

  /// A generated frame still waiting for ring space.
  Float32List? _pending;
  final _times = Float64List(_frameWindow);
  var _timeCount = 0;
  final _inbox = <SetPromptsCommand>[];
  final _profile = <String, double>{};
  List<double>? _appliedWeights;

  /// Keys the UI holds down, as the note events said. A reset clears the
  /// engine's note tracker; these are pressed again afterwards so a key held
  /// across a preset change or a reset keeps sounding (as a new onset).
  final _held = Uint8List(mrtPitches);

  final _solo = SoloShaper();
  var _soloOn = false;
  var _baseSettings = const MrtSettings();

  void _prof(String stage, double ms) {
    _profile['${stage}_ms'] = (_profile['${stage}_ms'] ?? 0) + ms;
    _profile['${stage}_n'] = (_profile['${stage}_n'] ?? 0) + 1;
    if (ms > (_profile['${stage}_max'] ?? 0)) _profile['${stage}_max'] = ms;
  }

  Future<void> _sleepFor(Duration d) async {
    final sw = Stopwatch()..start();
    await Future<void>.delayed(d);
    _prof('sleep', sw.elapsedMicroseconds / 1000);
  }

  final _recordInbox = <RecordCommand>[];

  /// Recording tee: written from the generating loop (never the audio
  /// callback), so disk latency can only slow generation, not glitch the
  /// device directly.
  StereoWavWriter? _wav;
  String? _wavPath;
  final _interleaved = Float32List(2 * mrtFrameSamples);

  static const _sleep = Duration(milliseconds: 2);

  Future<PlayStats> run() async {
    port.listen((m) {
      if (m is SetPromptsCommand) _inbox.add(m);
      if (m is RecordCommand) _recordInbox.add(m);
    });
    ctx.progress(PlayReady(port.sendPort));
    _seenResetReq = audio.geti(MrtCtl.resetReq);
    final wall = Stopwatch()..start();
    try {
      await _loop();
    } on WorkerCancelled {
      // Cancelling is how a session ends; report what was played.
    } finally {
      _stopRecording();
    }
    return PlayStats(
      frames: _frames,
      resets: _resets,
      wallMs: wall.elapsedMicroseconds / 1000,
      profile: Map.of(_profile),
    );
  }

  Future<void> _loop() async {
    while (true) {
      // Also lets the port deliver commands and cancel requests through.
      await ctx.checkpoint();
      _drainCommands();
      _applyControl();
      if (_promptsDirty) _applyPrompts();

      final resetReq = audio.geti(MrtCtl.resetReq);
      if (resetReq != _seenResetReq) {
        _seenResetReq = resetReq;
        _needReset = true;
      }

      if (audio.paused) {
        _phase(PlaybackPhase.paused);
        await _sleepFor(const Duration(milliseconds: 10));
        continue;
      }
      if (_needReset) {
        _needReset = false;
        await _resetAndPrime();
        continue;
      }
      _phase(PlaybackPhase.playing);
      // Generate first, then wait for room: the frame is made while the ring
      // plays out, so back-pressure doesn't serialize generation and playback
      // (with a 2048-frame cap the ring has room for a frame only when it is
      // nearly empty).
      var frame = _pending;
      if (frame == null) {
        frame = _generate();
        if (frame == null) continue;
      }
      if (audio.write(frame)) {
        _pending = null;
        _tee(frame);
      } else {
        _pending = frame;
        // Sleep until about when the consumer will have made room, not a
        // fixed tick: over-sleeping eats the little slack a small buffer has.
        final missing = mrtFrameSamples - audio.free();
        final ms = (missing * 1000 ~/ mrtSampleRate) - 1;
        await _sleepFor(Duration(milliseconds: ms.clamp(1, 10)));
      }
    }
  }

  void _startRecording(String path) {
    try {
      _wav = StereoWavWriter(path, sampleRate: mrtSampleRate);
      _wavPath = path;
      ctx.progress(RecordingStatus(path, 0, true, null));
    } catch (e) {
      ctx.progress(RecordingStatus(path, 0, false, '$e'));
    }
  }

  /// Planar frame -> interleaved WAV data.
  void _tee(Float32List planar) {
    final w = _wav;
    if (w == null) return;
    for (var i = 0; i < mrtFrameSamples; i++) {
      _interleaved[2 * i] = planar[i];
      _interleaved[2 * i + 1] = planar[mrtFrameSamples + i];
    }
    try {
      w.add(_interleaved);
    } catch (e) {
      _stopRecording(error: '$e');
    }
  }

  void _stopRecording({String? error}) {
    final w = _wav;
    if (w == null) return;
    final path = _wavPath;
    _wav = null;
    _wavPath = null;
    final frames = w.frames;
    try {
      w.close();
    } catch (e) {
      error ??= '$e';
    }
    ctx.progress(RecordingStatus(path, frames, false, error));
  }

  void _phase(PlaybackPhase p) => audio.seti(MrtCtl.state, p.index);

  void _drainCommands() {
    int? ev;
    while ((ev = audio.popNote()) != null) {
      final kind = ev! & ~0xFF, pitch = ev & 0xFF;
      switch (kind) {
        case NoteEvent.on:
          source.notes.noteOn(pitch);
          if (pitch < mrtPitches) _held[pitch] = 1;
        case NoteEvent.off:
          source.notes.noteOff(pitch);
          if (pitch < mrtPitches) _held[pitch] = 0;
        case NoteEvent.allOff:
          source.notes.allOff();
          _held.fillRange(0, mrtPitches, 0);
      }
    }
    while (_recordInbox.isNotEmpty) {
      final c = _recordInbox.removeAt(0);
      _stopRecording();
      if (c.path != null) _startRecording(c.path!);
    }
    if (_inbox.isNotEmpty) {
      final last = _inbox.last;
      _inbox.clear();
      _slots = [...last.slots];
      _promptGeneration = last.generation;
      _promptsDirty = true;
      _resetAfterPrompts |= last.resetAfter;
    }
  }

  void _applyControl() {
    _baseSettings = audio.readSettings();
    _soloOn = audio.solo;
    if (!_soloOn) _solo.bypass(_baseSettings);
    source.settings = _baseSettings;
    final seedGen = audio.geti(MrtCtl.seedGen);
    if (seedGen != _seenSeedGen) {
      _seenSeedGen = seedGen;
      source.seed = audio.seed;
    }
    final wGen = audio.geti(MrtCtl.weightsGen);
    if (wGen != _seenWeightsGen) {
      _seenWeightsGen = wGen;
      // Re-blends cached embeddings; no encoder runs for a weight change.
      // Changes too small to move the blend are skipped: each re-blend costs
      // a quantizer run (~6 ms on the CPU) out of the 40 ms frame budget.
      if (_slots.isNotEmpty && _weightsMoved()) _promptsDirty = true;
    }
  }

  static const _minWeightStep = 0.004;

  /// Whether the weights differ noticeably from those last applied (always
  /// true after a content change).
  bool _weightsMoved() {
    final last = _appliedWeights;
    if (last == null || last.length != _slots.length) return true;
    for (var i = 0; i < last.length; i++) {
      final w = i < MrtCtl.weightCount ? audio.weight(i) : 0;
      if ((w - last[i]).abs() >= _minWeightStep) return true;
    }
    return false;
  }

  void _applyPrompts() {
    _promptsDirty = false;
    final generation = _promptGeneration;
    final slots = [
      for (var i = 0; i < _slots.length; i++)
        _withWeight(_slots[i], i < MrtCtl.weightCount ? audio.weight(i) : 0),
    ];
    _appliedWeights = [for (final s in slots) s.weight];
    audio.seti(MrtCtl.encoding, 1);
    if (_resetAfterPrompts && !audio.paused) {
      // The reset that follows will silence the output anyway; do it before
      // the encode stalls generation so that stall isn't heard as a dropout.
      _phase(PlaybackPhase.priming);
      audio.seti(MrtCtl.priming, 1);
    }
    final coca = switch (source) {
      MrtFrameSource(:final engine) => engine.musicCoca,
      _ => null,
    };
    final encodes0 = coca?.textEncodeCount ?? 0;
    final sw = Stopwatch()..start();
    try {
      final r = source.setPrompts(
        slots,
        onStatus: (i, s) => ctx.progress(PromptStatusEvent(generation, i, s)),
      );
      // Embeddings are cached by key now; drop the 10 s audio buffers unless
      // the encode failed and a retry still needs them.
      if (r != null) {
        _slots = [
          for (var i = 0; i < _slots.length; i++)
            r.statuses[i] == PromptStatus.ok && _slots[i].audioKey != null
                ? PromptSlot.audio(_slots[i].audioKey!, _slots[i].weight)
                : _slots[i],
        ];
      }
      ctx.progress(PromptsResolved(generation, r, null));
    } catch (e) {
      ctx.progress(PromptsResolved(generation, null, '$e'));
    } finally {
      _prof('apply', sw.elapsedMicroseconds / 1000);
      if (coca != null) {
        if (coca.textEncodeCount != encodes0) {
          _prof('text', coca.lastMs['text_encoder'] ?? 0);
          _prof('mapper', coca.lastMs['mapper'] ?? 0);
        }
        _prof('quant', coca.lastMs['quantizer'] ?? 0);
      }
      if (_resetAfterPrompts) _needReset = true;
      _resetAfterPrompts = false;
      audio.seti(MrtCtl.encoding, 0);
      audio.addi(MrtCtl.promptsApplied);
    }
  }

  /// Engine reset, then a short burst of frames into the (flushed) ring while
  /// the device is muted, then the fade-in. The burst may use the whole
  /// physical ring: a small virtual capacity would hold only one frame, and
  /// the head start is what hides the first slow frames.
  Future<void> _resetAndPrime() async {
    final primeSw = Stopwatch()..start();
    _phase(PlaybackPhase.priming);
    _pending = null;
    audio.seti(MrtCtl.priming, 1);
    source.reset();
    for (var p = 0; p < mrtPitches; p++) {
      if (_held[p] != 0) source.notes.noteOn(p);
    }
    audio.flush();
    audio.restartFadeIn();
    var written = 0;
    while (written < primeFrames) {
      await ctx.checkpoint();
      final frame = _generate();
      if (frame == null) continue;
      // The flush above is applied by the next device callback, so space may
      // take a few ms to show up.
      while (!audio.write(frame, physical: true)) {
        await ctx.checkpoint();
        await _sleepFor(_sleep);
      }
      _tee(frame);
      written++;
    }
    _prof('prime', primeSw.elapsedMicroseconds / 1000);
    _resets++;
    audio.addi(MrtCtl.resetsDone);
    audio.seti(MrtCtl.priming, 0);
  }

  Float32List? _generate() {
    // Solo shaping advances once per generated frame, not per loop pass (the
    // loop also spins while it waits for ring space).
    final held = _soloOn && SoloShaper.anyHeld(source.notes);
    if (_soloOn) {
      source.settings = _solo.settingsFor(_baseSettings, held: held);
    }
    final sw = Stopwatch()..start();
    final f = source.generateFrame();
    final ms = sw.elapsedMicroseconds / 1000;
    if (f != null && _soloOn) _solo.applyGate(f, held: held);
    _prof('gen', ms);
    _times[_frames % _frameWindow] = ms;
    if (_timeCount < _frameWindow) _timeCount++;
    _frames++;
    var sum = 0.0, max = 0.0;
    for (var i = 0; i < _timeCount; i++) {
      sum += _times[i];
      if (_times[i] > max) max = _times[i];
    }
    audio
      ..setf(MrtCtl.frameMs, ms)
      ..setf(MrtCtl.frameMsAvg, sum / _timeCount)
      ..setf(MrtCtl.frameMsMax, max)
      ..seti(MrtCtl.framesGenerated, _frames);
    return f;
  }
}

PromptSlot _withWeight(PromptSlot s, double w) => s.audioKey != null
    ? PromptSlot.audio(s.audioKey!, w, audio: s.audio)
    : (s.text != null ? PromptSlot.text(s.text!, w) : const PromptSlot.empty());
