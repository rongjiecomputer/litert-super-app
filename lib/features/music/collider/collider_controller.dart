import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:ui';

import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;

import '../../../core/metrics/run_metrics.dart';
import '../audio/play_music_task.dart';
import '../engine/conditioning.dart';
import '../engine/mrt_tasks.dart';
import '../engine/wav_writer.dart';
import '../music_playback_controller.dart';
import '../musiccoca/musiccoca.dart';
import 'collider_math.dart';
import 'collider_storage.dart';
import 'prompt_suggestions.dart';

/// Colors of the prompt rings (Magenta RealTime's palette).
const colliderColors = [
  0xFF7FB2FF,
  0xFFFF4C8D,
  0xFFFFC23C,
  0xFF84F3ED,
  0xFFAE5CFF,
  0xFF7C89FF,
  0xFFFF70F9,
  0xFF81D5FA,
];

const colliderCfgStyle = 5.0, colliderCfgNotes = 0.0, colliderCfgDrums = 4.0;

class ColliderPrompt {
  ColliderPrompt(
    this.id,
    this.text,
    this.colorIndex,
    double x,
    double y, {
    this.audioPath,
    this.audioSlot,
    this.audio,
  }) : ball = Ball(x, y, promptRadius);

  final int id;

  /// The prompt text, or the file name of an audio prompt.
  String text;
  final int colorIndex;
  final Ball ball;
  final String? audioPath;
  final int? audioSlot;
  Float32List? audio;

  /// Being encoded by MusicCoCa.
  bool loading = false;
  bool error = false;

  /// Seconds of dash animation accumulated while playing.
  double dashOffset = 0;

  bool get isAudio => audioPath != null;
  String get audioKey => 'file:$audioPath';
  String get label => isAudio ? '♪ $text' : text;
}

/// Repaint trigger for the surface painter, separate from the controller's
/// structural notifications so a frame never rebuilds widgets.
class FrameTick extends ChangeNotifier {
  void tick() => notifyListeners();
}

/// State and behaviour of the Collider page: prompts, listener, physics,
/// settings, and the bridge to [MusicPlaybackController].
class ColliderController extends ChangeNotifier {
  ColliderController({
    required this.music,
    required this.storage,
    required this.decodeAudio,
    math.Random? random,
    Duration Function()? clock,
    Duration sendInterval = const Duration(milliseconds: 100),
  }) : _random = random ?? math.Random(),
       _settings = ColliderSettings.fromJson(storage.load()['settings']) {
    _deck = List.of(allSuggestions)..shuffle(_random);
    _throttle = Throttle(sendInterval, _send, now: clock);
    music
      ..setVolumeDb(_settings.volumeDb)
      ..setBufferSize(_settings.bufferSize)
      ..setSeed(_settings.seed);
    _applyMrtSettings();
    _events = music.promptEvents.listen(_onPromptEvent);
  }

  final MusicPlaybackController music;
  final ColliderStorage storage;
  final AudioPromptDecoder decodeAudio;
  final math.Random _random;
  final repaint = FrameTick();
  final _notices = StreamController<String>.broadcast();
  late final Throttle _throttle;
  late final List<String> _deck;
  late final StreamSubscription<Object> _events;
  var _deckIndex = 0;
  ColliderSettings _settings;

  /// Messages for the user (decode failures, dropped prompts); the page shows
  /// them as snack bars.
  Stream<String> get notices => _notices.stream;

  // ---- surface state ---------------------------------------------------------

  Size? size;
  final prompts = <ColliderPrompt>[];
  Ball listener = Ball(0, 0, listenerRadius);
  int? selectedId;

  /// The prompt whose label is being edited; [selectAllOnEdit] for one that
  /// was just created.
  int? editingId;
  var selectAllOnEdit = false;
  var hasThrown = false;
  var showLimitHint = false;
  var _nextId = 0;
  var _nextColor = 0;
  Timer? _hintTimer, _saveTimer;
  var _disposed = false;

  /// Exponentially released output level 0..1 for the volume rings.
  double level = 0;

  /// Engine slot of each prompt id, as of the last send.
  final _slotOf = <int, int>{};

  Rect get bounds => Rect.fromLTWH(0, 0, size?.width ?? 0, size?.height ?? 0);

  ColliderSettings get settings => _settings;
  double get physicsSpeed => sliderToSpeed(_settings.sliderPos);
  bool get atPromptLimit => prompts.length >= maxPrompts;

  bool get playing => music.state.value == MusicSessionState.playing;

  /// Another use case took the model; the page offers to load it again.
  bool evicted = false;

  // ---- layout -----------------------------------------------------------------

  /// Called with the canvas size; the first call builds the initial layout
  /// (saved, else three suggestions in a triangle around the listener).
  void attach(Size s) {
    if (s.isEmpty) return;
    final first = size == null;
    size = s;
    if (first) {
      final saved = SavedLayout.fromJson(storage.load()['layout']);
      if (saved != null) {
        _restore(saved);
      } else {
        _buildInitial();
      }
      _send();
    } else {
      _clampAll();
    }
    notifyListeners();
  }

  Offset _clamp(Offset o, double r) => Offset(
    o.dx.clamp(r, math.max(r, size!.width - r)).toDouble(),
    o.dy.clamp(r, math.max(r, size!.height - r)).toDouble(),
  );

  void _clampAll() {
    for (final b in [listener, ...prompts.map((p) => p.ball)]) {
      final c = _clamp(b.pos, b.radius);
      b
        ..x = c.dx
        ..y = c.dy;
    }
  }

  void _buildInitial() {
    final l = initialLayout(size!);
    for (var i = 0; i < 3; i++) {
      prompts.add(
        ColliderPrompt(
          _nextId++,
          _deck[_deckIndex++],
          _nextColor++,
          l.prompts[i].dx,
          l.prompts[i].dy,
        ),
      );
    }
    listener = Ball(l.listener.dx, l.listener.dy, listenerRadius);
  }

  void _restore(SavedLayout l) {
    final s = size!;
    Offset pos(double u, double v, double r) =>
        _clamp(Offset(u * s.width, v * s.height), r);
    for (final sp in l.prompts) {
      final o = pos(sp.u, sp.v, promptRadius);
      final color = sp.colorIndex;
      _nextColor = math.max(_nextColor, color + 1);
      if (sp.audioPath == null) {
        prompts.add(ColliderPrompt(_nextId++, sp.text, color, o.dx, o.dy));
      } else {
        final slot = findFreeAudioSlot(prompts.map((p) => p.audioSlot));
        final pr = ColliderPrompt(
          _nextId++,
          sp.text,
          color,
          o.dx,
          o.dy,
          audioPath: sp.audioPath,
          audioSlot: slot,
        )..loading = true;
        prompts.add(pr);
        _decodeInto(pr);
      }
    }
    final lp = pos(l.listenerU, l.listenerV, listenerRadius);
    listener = Ball(lp.dx, lp.dy, listenerRadius);
  }

  Future<void> _decodeInto(ColliderPrompt pr) async {
    try {
      pr.audio = await decodeAudio(pr.audioPath!);
      pr.loading = false;
    } catch (e) {
      _notices.add('Could not read ${p.basename(pr.audioPath!)}: $e');
      prompts.remove(pr);
    }
    if (_disposed) return;
    _send();
    _saveSoon();
    notifyListeners();
  }

  SavedLayout? get _savedLayout {
    final s = size;
    if (s == null || prompts.isEmpty) return null;
    return SavedLayout(
      [
        for (final pr in prompts)
          SavedPrompt(
            text: pr.text,
            u: pr.ball.x / s.width,
            v: pr.ball.y / s.height,
            colorIndex: pr.colorIndex,
            audioPath: pr.audioPath,
          ),
      ],
      listener.x / s.width,
      listener.y / s.height,
    );
  }

  void _saveSoon() {
    _saveTimer?.cancel();
    _saveTimer = Timer(const Duration(milliseconds: 500), save);
  }

  void save() {
    _saveTimer?.cancel();
    _saveTimer = null;
    storage.save({
      'layout': _savedLayout?.toJson(),
      'settings': _settings.toJson(),
    });
  }

  // ---- prompts ----------------------------------------------------------------

  ColliderPrompt? promptById(int id) {
    for (final p in prompts) {
      if (p.id == id) return p;
    }
    return null;
  }

  String _dealCard() {
    if (_deckIndex >= _deck.length) {
      _deck.shuffle(_random);
      _deckIndex = 0;
    }
    return _deck[_deckIndex++];
  }

  /// Adds a text prompt at [at] (clamped into the canvas) with the next
  /// suggestion, ready for editing. Returns null at the limit.
  ColliderPrompt? addPrompt(Offset at) {
    if (atPromptLimit) {
      _flashLimit();
      return null;
    }
    final o = _clamp(at, promptRadius + 10);
    final pr = ColliderPrompt(_nextId++, _dealCard(), _nextColor++, o.dx, o.dy);
    prompts.add(pr);
    editingId = pr.id;
    selectAllOnEdit = true;
    selectedId = null;
    _changed(contentChanged: true);
    return pr;
  }

  ColliderPrompt? addPromptRandom() {
    final s = size;
    if (s == null) return null;
    const pad = 60.0;
    return addPrompt(
      Offset(
        pad + _random.nextDouble() * math.max(1, s.width - 2 * pad),
        pad + _random.nextDouble() * math.max(1, s.height - 2 * pad),
      ),
    );
  }

  /// Adds a read-only audio prompt from [path] at a random spot.
  Future<void> addAudioPrompt(String path) async {
    final s = size;
    if (s == null) return;
    if (atPromptLimit) {
      _flashLimit();
      return;
    }
    final slot = findFreeAudioSlot(prompts.map((p) => p.audioSlot));
    if (slot == -1) return;
    final Float32List pcm;
    try {
      pcm = await decodeAudio(path);
    } catch (e) {
      _notices.add('Could not read ${p.basename(path)}: $e');
      return;
    }
    if (_disposed || atPromptLimit) return;
    const pad = 60.0;
    final pr = ColliderPrompt(
      _nextId++,
      p.basename(path),
      _nextColor++,
      pad + _random.nextDouble() * math.max(1, s.width - 2 * pad),
      pad + _random.nextDouble() * math.max(1, s.height - 2 * pad),
      audioPath: path,
      audioSlot: slot,
      audio: pcm,
    );
    prompts.add(pr);
    _changed(contentChanged: true);
  }

  void _flashLimit() {
    showLimitHint = true;
    _hintTimer?.cancel();
    _hintTimer = Timer(const Duration(seconds: 2), () {
      showLimitHint = false;
      if (!_disposed) notifyListeners();
    });
    notifyListeners();
  }

  /// Commits an edited label; blank reverts.
  void setText(int id, String text) {
    final pr = promptById(id);
    final t = text.trim();
    if (pr == null || pr.isAudio || t.isEmpty || t == pr.text) return;
    pr.text = t;
    pr.error = false;
    _changed(contentChanged: true);
  }

  void deletePrompt(int id) {
    final pr = promptById(id);
    if (pr == null) return;
    prompts.remove(pr);
    if (selectedId == id) selectedId = null;
    if (editingId == id) editingId = null;
    _changed(contentChanged: true);
  }

  void select(int? id) {
    if (selectedId == id) return;
    selectedId = id;
    notifyListeners();
  }

  void beginEdit(int id) {
    final pr = promptById(id);
    if (pr == null || pr.isAudio) return;
    pr.ball.stop();
    editingId = id;
    selectAllOnEdit = false;
    selectedId = null;
    notifyListeners();
  }

  void endEdit() {
    if (editingId == null) return;
    editingId = null;
    selectAllOnEdit = false;
    notifyListeners();
  }

  void _changed({required bool contentChanged}) {
    _send();
    _saveSoon();
    notifyListeners();
    repaint.tick();
  }

  // ---- interaction --------------------------------------------------------------

  void moveBall(Ball b, Offset to) {
    final c = _clamp(to, b.radius);
    b
      ..x = c.dx
      ..y = c.dy;
    _positionsChanged();
    repaint.tick();
  }

  /// Ends a drag: [velocity] (px/s) throws the ball.
  void releaseBall(Ball b, Offset? velocity) {
    if (velocity != null) {
      b.launch(velocity.dx, velocity.dy);
      if (!hasThrown) {
        hasThrown = true;
        notifyListeners();
      }
    }
  }

  void _positionsChanged() {
    _throttle.request();
    _saveSoon();
  }

  /// Advances the physics by [dt] seconds. [dragged] is the ball under the
  /// pointer, if any. Returns whether anything needs repainting.
  bool step(double dt, {Ball? dragged}) {
    final rawDt = math.min(dt, 0.05);
    final balls = [listener, for (final p in prompts) p.ball];
    final speed = physicsSpeed;
    var moved = false;
    for (final b in balls) {
      if (b.moving && !identical(b, dragged) && !_isEditing(b)) {
        advanceBall(b, rawDt, speed, bounds);
        moved = true;
      }
    }
    if (_settings.collisions && balls.any((b) => b.moving)) {
      resolveCollisions(balls, dragged, speed);
    }
    if (moved) _positionsChanged();

    final peak = math.max(music.metrics.value.peakL, music.metrics.value.peakR);
    final target = math.sqrt(peak.clamp(0.0, 1.0));
    level = target >= level
        ? target
        : level + (target - level) * math.min(1.0, rawDt * 12);

    var animating = moved || level > 0.002 || dragged != null;
    if (playing) {
      final w = weights;
      for (var i = 0; i < prompts.length; i++) {
        prompts[i].dashOffset += rawDt * (20 + 80 * w[i]);
      }
      animating = true;
    }
    return animating || prompts.any((p) => p.loading);
  }

  bool _isEditing(Ball b) =>
      editingId != null && identical(promptById(editingId!)?.ball, b);

  List<double> get weights =>
      calculateWeights(listener.pos, [for (final p in prompts) p.ball.pos]);

  // ---- engine bridge --------------------------------------------------------------

  List<PromptSlot> buildSlots() {
    final w = weights;
    final idx = assignEngineSlots([
      for (final p in prompts) (isAudio: p.isAudio, audioSlot: p.audioSlot),
    ]);
    final slots = List<PromptSlot>.filled(maxPrompts, const PromptSlot.empty());
    _slotOf.clear();
    for (var i = 0; i < prompts.length; i++) {
      final pr = prompts[i];
      final s = idx[i];
      if (s == -1) continue;
      _slotOf[pr.id] = s;
      // Audio is sent with every content command: a few hundred KB, and
      // the engine only re-encodes keys it has not cached.
      slots[s] = pr.isAudio
          ? (pr.audio == null
                ? const PromptSlot.empty()
                : PromptSlot.audio(pr.audioKey, w[i], audio: pr.audio))
          : PromptSlot.text(pr.text, w[i]);
    }
    return slots;
  }

  void _send() {
    if (_disposed) return;
    final gen = music.promptGeneration;
    music.setPrompts(buildSlots());
    if (music.promptGeneration != gen && music.isLoaded) {
      for (final p in prompts) {
        p.loading = true;
      }
    }
  }

  void _onPromptEvent(Object e) {
    switch (e) {
      case PromptStatusEvent(:final slot, :final status):
        for (final pr in prompts) {
          if (_slotOf[pr.id] != slot) continue;
          pr.loading = status == PromptStatus.encoding;
          pr.error = status == PromptStatus.error;
        }
      case PromptsResolved():
        for (final pr in prompts) {
          pr.loading = false;
        }
      default:
        return;
    }
    notifyListeners();
    repaint.tick();
  }

  // ---- session ---------------------------------------------------------------------

  Future<LoadInfo?> load() async {
    evicted = false;
    notifyListeners();
    _send();
    try {
      return await music.load();
    } finally {
      notifyListeners();
    }
  }

  void onEvicted() {
    evicted = true;
    for (final p in prompts) {
      p.loading = false;
    }
    notifyListeners();
  }

  void togglePlay() => music.togglePlay();
  void reset() => music.reset();

  void _applyMrtSettings() {
    music.setSettings(
      MrtSettings(
        temperature: _settings.temperature,
        topK: _settings.topK,
        cfgStyle: colliderCfgStyle,
        cfgNotes: colliderCfgNotes,
        cfgDrums: colliderCfgDrums,
        drumless: _settings.drumless,
      ),
    );
  }

  void updateSettings(ColliderSettings s) {
    final old = _settings;
    _settings = s;
    if (s.volumeDb != old.volumeDb) music.setVolumeDb(s.volumeDb);
    if (s.bufferSize != old.bufferSize) music.setBufferSize(s.bufferSize);
    if (s.seed != old.seed) music.setSeed(s.seed);
    if (s.temperature != old.temperature ||
        s.topK != old.topK ||
        s.drumless != old.drumless) {
      _applyMrtSettings();
    }
    _saveSoon();
    notifyListeners();
  }

  void restoreDefaults() {
    final d = const ColliderSettings();
    updateSettings(
      _settings.copyWith(
        temperature: d.temperature,
        topK: d.topK,
        drumless: d.drumless,
        bufferSize: d.bufferSize,
      ),
    );
  }

  // ---- record and render ---------------------------------------------------------------

  Future<void> startRecording(String path) => music.startRecording(path);
  Future<RecordingStatus?> stopRecording() => music.stopRecording();

  /// Renders [seconds] of the current blend to a WAV at [path]; the partial
  /// file is deleted when cancelled or failed.
  Future<RenderStats> renderToWav(
    String path,
    double seconds, {
    void Function(int done, int total)? onProgress,
  }) async {
    // Weights are read from the control block by the live task only; the
    // render takes the slots as they are, so give it the current ones.
    _throttle.cancel();
    _send();
    final wav = StereoWavWriter(path);
    var ok = false;
    try {
      final stats = await music.renderOffline(
        seconds: seconds,
        onAudio: wav.add,
        onProgress: onProgress,
      );
      ok = true;
      return stats;
    } finally {
      wav.close();
      if (!ok) {
        try {
          await File(path).delete();
        } catch (_) {}
      }
    }
  }

  void cancelRender() => music.cancelRender();

  @override
  void dispose() {
    _disposed = true;
    _throttle.cancel();
    _hintTimer?.cancel();
    if (_saveTimer != null) save();
    _events.cancel();
    _notices.close();
    repaint.dispose();
    super.dispose();
  }
}
