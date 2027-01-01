import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:path/path.dart' as p;

import '../../../core/metrics/run_metrics.dart';
import '../audio/play_music_task.dart';
import '../collider/collider_controller.dart' show colliderColors;
import '../collider/collider_storage.dart';
import '../collider/prompt_suggestions.dart';
import '../engine/conditioning.dart';
import '../music_playback_controller.dart';
import '../musiccoca/musiccoca.dart';
import 'jam_keys.dart';
import 'jam_storage.dart';
import 'midi_input.dart';

/// Unmask width that marks every pitch without a key "off" (Solo) versus
/// leaving them to the model (Jam).
const jamSoloUnmaskWidth = 127;

/// Colour of the page for a prompt: the first character picks one from the
/// palette, as Magenta RealTime's Jam does. Null for a blank prompt (the
/// colour then stays as it was).
int? promptColorIndex(String text) =>
    text.trim().isEmpty ? null : text.codeUnitAt(0) % colliderColors.length;

/// What the model is asked for: Solo prefixes a text prompt with `SOLO`, an
/// empty prompt asks for silence.
String jamPromptText(String text, {required bool solo}) {
  final clean = text.trim();
  if (clean.isEmpty) return 'silence';
  return solo ? 'SOLO $clean' : clean;
}

/// State and behaviour of the Jam page: one prompt, Jam/Solo mode, the notes
/// that are held (computer keyboard, on-screen piano, MIDI device) and the
/// bridge to [MusicPlaybackController].
class JamController extends ChangeNotifier {
  JamController({
    required this.music,
    required this.storage,
    required this.decodeAudio,
    required this.midi,
    this.promptDebounce = const Duration(milliseconds: 400),
    this.soloIdle = const Duration(seconds: 30),
    Duration midiPoll = const Duration(seconds: 2),
  }) {
    final saved = storage.load();
    settings = JamSettings.fromJson(saved['settings']);
    solo = saved['solo'] as bool? ?? false;
    final list = _presets;
    final savedText = saved['prompt'] as String?;
    var idx = (saved['rocker'] as num?)?.toInt() ?? -1;
    if (idx >= list.length) idx = -1;
    if (savedText == null || savedText.isEmpty) {
      // Nothing saved: open on a preset.
      idx = idx >= 0 ? idx : 0;
      text = list[idx];
    } else {
      text = savedText;
      if (idx < 0) idx = _indexOfPreset(text);
    }
    rockerIndex = idx;
    _colorIndex = promptColorIndex(text) ?? 0;
    _sentText = text;
    _sentSolo = solo;
    octave = ((saved['octave'] as num?)?.toInt() ?? 0).clamp(
      minOctave,
      maxOctave,
    );
    _savedMidi = saved['midi'] as String?;

    music
      ..setVolumeDb(settings.volumeDb)
      ..setBufferSize(settings.bufferSize)
      ..setSeed(settings.seed)
      ..setSolo(solo);
    _applyMrtSettings();
    _events = music.promptEvents.listen(_onPromptEvent);
    music.state.addListener(_onSessionState);

    refreshMidi();
    final name = _savedMidi;
    if (name != null) selectMidi(name, remember: false);
    if (midiPoll > Duration.zero) {
      _midiTimer = Timer.periodic(midiPoll, (_) => refreshMidi());
    }
  }

  final MusicPlaybackController music;
  final ColliderStorage storage;
  final AudioPromptDecoder decodeAudio;
  final MidiInput midi;

  /// Typing is sent to the model this long after the last keystroke.
  final Duration promptDebounce;

  /// Solo pauses playback after this long without a note.
  final Duration soloIdle;

  late final StreamSubscription<Object> _events;
  final _notices = StreamController<String>.broadcast();
  Timer? _debounce, _idleTimer, _saveTimer, _midiTimer;
  var _disposed = false;

  /// Messages for the user; the page shows them as snack bars.
  Stream<String> get notices => _notices.stream;

  // ---- prompt -----------------------------------------------------------------

  late JamSettings settings;
  late String text;
  late bool solo;

  /// Position of [text] in the active preset list, -1 for a custom prompt.
  late int rockerIndex;
  var _colorIndex = 0;

  /// A prompt encode (and the reset after it) is in flight.
  var busy = false;
  var _busyGeneration = 0;

  String? _audioName, _audioPath;
  Float32List? _audioPcm;
  late String _sentText;
  late bool _sentSolo;
  var _sentAudio = false;

  /// Another use case took the model; the page offers to load it again.
  var evicted = false;

  bool get isAudioPrompt => _audioPath != null;

  /// What the prompt box shows: the prompt, or the audio file's name.
  String get shownText => isAudioPrompt ? _audioName! : text;

  /// The page's colour.
  int get colorValue => colliderColors[_colorIndex];

  List<String> get _presets => solo ? instrumentSuggestions : promptSuggestions;

  int _indexOfPreset(String t) {
    final lower = t.toLowerCase();
    return _presets.indexWhere((s) => s.toLowerCase() == lower);
  }

  /// Typing in the prompt box; sent after [promptDebounce].
  void setText(String value) {
    if (isAudioPrompt || value == text) return;
    text = value;
    rockerIndex = _indexOfPreset(value);
    final c = promptColorIndex(value);
    if (c != null) _colorIndex = c;
    _debounce?.cancel();
    _debounce = Timer(promptDebounce, _pushPrompt);
    _saveSoon();
    notifyListeners();
  }

  /// Enter or leaving the box: send at once, unless nothing changed.
  void submitText() {
    _debounce?.cancel();
    _debounce = null;
    if (text != _sentText || solo != _sentSolo || isAudioPrompt != _sentAudio) {
      _pushPrompt();
    }
  }

  /// The rocker arrows: the next ([direction] 1) or previous preset of the
  /// active list, wrapping around.
  void rock(int direction) {
    final list = _presets;
    if (list.isEmpty) return;
    var next = rockerIndex + direction;
    if (next < 0) next = list.length - 1;
    if (next >= list.length) next = 0;
    _audioPath = _audioName = null;
    _audioPcm = null;
    rockerIndex = next;
    text = list[next];
    _colorIndex = promptColorIndex(text) ?? _colorIndex;
    _debounce?.cancel();
    _pushPrompt();
    _saveSoon();
    notifyListeners();
  }

  Future<void> loadAudioPrompt(String path) async {
    final Float32List pcm;
    try {
      pcm = await decodeAudio(path);
    } catch (e) {
      _notices.add('Could not read ${p.basename(path)}: $e');
      return;
    }
    if (_disposed) return;
    _audioPath = path;
    _audioName = p.basename(path);
    _audioPcm = pcm;
    _colorIndex = promptColorIndex(_audioName!) ?? _colorIndex;
    _debounce?.cancel();
    _pushPrompt();
    notifyListeners();
  }

  /// Back to the text prompt.
  void clearAudioPrompt() {
    if (!isAudioPrompt) return;
    _audioPath = _audioName = null;
    _audioPcm = null;
    _colorIndex = promptColorIndex(text) ?? _colorIndex;
    _pushPrompt();
    notifyListeners();
  }

  PromptSlot _slot() => isAudioPrompt
      ? PromptSlot.audio('file:$_audioPath', 1.0, audio: _audioPcm)
      : PromptSlot.text(jamPromptText(text, solo: solo), 1.0);

  /// Sends the prompt and resets the model once it is in, so the old style
  /// does not bleed into the new one.
  void _pushPrompt() {
    _debounce?.cancel();
    _debounce = null;
    music.setPrompts([_slot()], resetAfter: true);
    _sentText = text;
    _sentSolo = solo;
    _sentAudio = isAudioPrompt;
    if (music.isLoaded) {
      busy = true;
      _busyGeneration = music.promptGeneration;
      notifyListeners();
    }
  }

  void _onPromptEvent(Object e) {
    if (e is! PromptsResolved || e.generation < _busyGeneration) return;
    busy = false;
    if (e.error != null) {
      _notices.add('Could not encode the prompt: ${e.error}');
    } else if (e.result?.statuses.contains(PromptStatus.error) ?? false) {
      _notices.add('Could not encode the prompt');
    }
    notifyListeners();
  }

  // ---- mode and settings --------------------------------------------------------

  void setSolo(bool value) {
    if (value == solo) return;
    solo = value;
    music.setSolo(value);
    _applyMrtSettings();
    rockerIndex = _indexOfPreset(text);
    _pushPrompt();
    _armIdle();
    _saveSoon();
    notifyListeners();
  }

  void _applyMrtSettings() {
    music.setSettings(
      MrtSettings(
        temperature: settings.temperature,
        topK: settings.topK,
        cfgStyle: settings.cfgStyle,
        cfgNotes: settings.cfgNotes,
        cfgDrums: jamCfgDrums,
        onsetMode: settings.autoStrum ? OnsetMode.unmask : OnsetMode.mask,
        unmaskWidth: solo ? jamSoloUnmaskWidth : 0,
        drumless: settings.drumless,
      ),
    );
  }

  void updateSettings(JamSettings s) {
    final old = settings;
    settings = s;
    if (s.volumeDb != old.volumeDb) music.setVolumeDb(s.volumeDb);
    if (s.bufferSize != old.bufferSize) music.setBufferSize(s.bufferSize);
    if (s.seed != old.seed) music.setSeed(s.seed);
    if (s.temperature != old.temperature ||
        s.topK != old.topK ||
        s.cfgNotes != old.cfgNotes ||
        s.cfgStyle != old.cfgStyle ||
        s.autoStrum != old.autoStrum ||
        s.drumless != old.drumless) {
      _applyMrtSettings();
    }
    _saveSoon();
    notifyListeners();
  }

  /// The Chaos slider: one control for both sampling knobs.
  void setChaos(double temperature, int topK) =>
      updateSettings(settings.copyWith(temperature: temperature, topK: topK));

  void restoreDefaults() {
    const d = JamSettings();
    updateSettings(
      settings.copyWith(
        temperature: d.temperature,
        topK: d.topK,
        cfgNotes: d.cfgNotes,
        cfgStyle: d.cfgStyle,
        drumless: d.drumless,
        autoStrum: d.autoStrum,
        bufferSize: d.bufferSize,
      ),
    );
  }

  // ---- transport ---------------------------------------------------------------------

  bool get playing => music.state.value == MusicSessionState.playing;

  void togglePlay() {
    music.togglePlay();
    _armIdle();
  }

  void reset() => music.reset();

  void _onSessionState() {
    _armIdle();
    if (!_disposed) notifyListeners();
  }

  /// Solo stops by itself when nothing is played for [soloIdle]: the model
  /// would only be running to produce silence.
  void _armIdle() {
    _idleTimer?.cancel();
    _idleTimer = null;
    if (!solo || !playing || _disposed) return;
    _idleTimer = Timer(soloIdle, () {
      if (solo && playing) music.pause();
    });
  }

  // ---- notes -------------------------------------------------------------------------------

  final _count = List<int>.filled(mrtPitches, 0);
  final held = ValueNotifier<Set<int>>(const {});

  /// MIDI keyboard range shown while a device is selected: C3..C5, widened
  /// by octaves when a note falls outside.
  var midiStart = 48, midiEnd = 72;

  void noteOn(int pitch) {
    if (pitch < 0 || pitch >= mrtPitches) return;
    if (_count[pitch]++ > 0) return;
    music.noteOn(pitch);
    _publishHeld();
    var widened = false;
    if (pitch < midiStart) {
      midiStart = pitch ~/ 12 * 12;
      widened = true;
    }
    if (pitch > midiEnd) {
      midiEnd = (pitch + 12) ~/ 12 * 12;
      widened = true;
    }
    // The first note starts the music (and a Solo that went idle).
    if (music.isLoaded && !music.rendering.value && !playing) {
      music.play();
    }
    _armIdle();
    if (widened && !computerKeyboard) notifyListeners();
  }

  void noteOff(int pitch) {
    if (pitch < 0 || pitch >= mrtPitches || _count[pitch] == 0) return;
    if (--_count[pitch] > 0) return;
    music.noteOff(pitch);
    _publishHeld();
    _armIdle();
  }

  void releaseAllNotes() {
    if (_count.every((c) => c == 0)) return;
    _count.fillRange(0, mrtPitches, 0);
    _keyNotes.clear();
    _midiNotes.clear();
    music.allNotesOff();
    _publishHeld();
  }

  void _publishHeld() {
    held.value = {
      for (var i = 0; i < mrtPitches; i++)
        if (_count[i] > 0) i,
    };
  }

  // ---- computer keyboard ---------------------------------------------------------------------

  late int octave;
  final _keyNotes = <PhysicalKeyboardKey, int>{};

  /// Whether the computer keyboard plays notes (no MIDI device selected).
  bool get computerKeyboard => midiName == null;

  int get baseNote => defaultBaseNote + 12 * octave;

  /// The piano's range: the computer keyboard's 17 keys, or the MIDI range.
  (int, int) get pianoRange => computerKeyboard
      ? (baseNote, baseNote + qwertySpan)
      : (midiStart, midiEnd);

  bool get canOctaveDown => octave > minOctave;
  bool get canOctaveUp => octave < maxOctave;

  void shiftOctave(int by) {
    final next = (octave + by).clamp(minOctave, maxOctave);
    if (next == octave) return;
    octave = next;
    _saveSoon();
    notifyListeners();
  }

  /// A key went down. Returns whether the key is one of Jam's.
  bool keyDown(PhysicalKeyboardKey key) {
    if (!computerKeyboard) return false;
    if (key == PhysicalKeyboardKey.keyZ) {
      shiftOctave(-1);
      return true;
    }
    if (key == PhysicalKeyboardKey.keyX) {
      shiftOctave(1);
      return true;
    }
    final semitone = qwertyKeys[key];
    if (semitone == null) return false;
    final pitch = baseNote + semitone;
    if (!_keyNotes.containsKey(key) && pitch >= 0 && pitch < mrtPitches) {
      _keyNotes[key] = pitch;
      noteOn(pitch);
    }
    return true;
  }

  bool keyUp(PhysicalKeyboardKey key) {
    final pitch = _keyNotes.remove(key);
    if (pitch == null) return false;
    noteOff(pitch);
    return true;
  }

  /// Focus left the page: a key-up would never reach it.
  void releaseKeys() {
    for (final pitch in _keyNotes.values.toList()) {
      noteOff(pitch);
    }
    _keyNotes.clear();
  }

  // ---- MIDI --------------------------------------------------------------------------------------

  List<MidiDevice> midiDevices = const [];

  /// The selected device, null for the computer keyboard.
  String? midiName;
  String? _savedMidi;
  MidiConnection? _midiConnection;
  final _midiNotes = <int>{};

  /// Rereads the device list (devices can be plugged in at any time); drops
  /// back to the computer keyboard when the selected one is gone.
  void refreshMidi() {
    if (_disposed) return;
    final now = midi.devices();
    final changed = !listEquals(
      [for (final d in now) d.name],
      [for (final d in midiDevices) d.name],
    );
    midiDevices = now;
    final sel = midiName;
    if (sel != null && !now.any((d) => d.name == sel)) {
      _notices.add('$sel was disconnected; using the computer keyboard');
      _closeMidi();
      midiName = null;
      _saveSoon();
      notifyListeners();
    } else if (changed) {
      notifyListeners();
    }
  }

  /// Selects a MIDI device by name, or the computer keyboard for null.
  /// [remember] is false when restoring the saved choice at startup: a device
  /// that is not plugged in must not erase it.
  void selectMidi(String? name, {bool remember = true}) {
    _closeMidi();
    releaseKeys();
    midiName = null;
    if (name != null) {
      final device = midiDevices.where((d) => d.name == name).firstOrNull;
      if (device != null) {
        try {
          _midiConnection = midi.open(device, _onMidi);
          midiName = name;
        } catch (e) {
          _notices.add(e is StateError ? e.message : '$e');
        }
      }
    }
    if (remember) _savedMidi = midiName;
    _saveSoon();
    notifyListeners();
  }

  void _onMidi(MidiNote n) {
    if (n.on) {
      if (_midiNotes.add(n.pitch)) noteOn(n.pitch);
    } else if (_midiNotes.remove(n.pitch)) {
      noteOff(n.pitch);
    }
  }

  void _closeMidi() {
    _midiConnection?.close();
    _midiConnection = null;
    for (final pitch in _midiNotes.toList()) {
      noteOff(pitch);
    }
    _midiNotes.clear();
  }

  // ---- session --------------------------------------------------------------------------------------

  Future<LoadInfo?> load() async {
    evicted = false;
    notifyListeners();
    // The prompt is part of the session's start; a reset after it is moot.
    music.setPrompts([_slot()]);
    try {
      return await music.load();
    } finally {
      notifyListeners();
    }
  }

  void onEvicted() {
    evicted = true;
    busy = false;
    releaseAllNotes();
    notifyListeners();
  }

  // ---- persistence ----------------------------------------------------------------------------------

  void _saveSoon() {
    _saveTimer?.cancel();
    _saveTimer = Timer(const Duration(milliseconds: 500), save);
  }

  void save() {
    _saveTimer?.cancel();
    _saveTimer = null;
    storage.save({
      'settings': settings.toJson(),
      'solo': solo,
      'prompt': text,
      'rocker': rockerIndex,
      'octave': octave,
      'midi': _savedMidi,
    });
  }

  @override
  void dispose() {
    _disposed = true;
    _debounce?.cancel();
    _idleTimer?.cancel();
    _midiTimer?.cancel();
    if (_saveTimer != null) save();
    _closeMidi();
    releaseAllNotes();
    music.state.removeListener(_onSessionState);
    _events.cancel();
    _notices.close();
    held.dispose();
    super.dispose();
  }
}
