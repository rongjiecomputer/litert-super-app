import 'dart:async';

import 'package:ai_litert/features/music/audio/play_music_task.dart';
import 'package:ai_litert/features/music/collider/collider_storage.dart';
import 'package:ai_litert/features/music/collider/prompt_suggestions.dart';
import 'package:ai_litert/features/music/engine/conditioning.dart';
import 'package:ai_litert/features/music/engine/mrt_engine.dart'
    show mrtFrameSamples;
import 'package:ai_litert/features/music/engine/solo_shaper.dart';
import 'package:ai_litert/features/music/jam/jam_controller.dart';
import 'package:ai_litert/features/music/jam/jam_keys.dart';
import 'package:ai_litert/features/music/jam/jam_storage.dart';
import 'package:ai_litert/features/music/jam/jam_widgets.dart';
import 'package:ai_litert/features/music/jam/midi_input.dart';
import 'package:ai_litert/features/music/jam/piano_keyboard.dart';
import 'package:ai_litert/features/music/music_playback_controller.dart';
import 'package:ai_litert/features/music/musiccoca/musiccoca.dart';
import 'package:fake_async/fake_async.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

class FakeMusic implements MusicPlaybackController {
  final sent = <List<PromptSlot>>[];
  final resets = <bool>[];
  final noteLog = <String>[];
  var generation = 0;
  var loaded = true;
  var solo_ = false;
  var plays = 0, pauses = 0;
  MrtSettings? lastSettings;
  final events = StreamController<Object>.broadcast();
  @override
  final ValueNotifier<MusicSessionState> state = ValueNotifier(
    MusicSessionState.paused,
  );
  @override
  final ValueNotifier<bool> rendering = ValueNotifier(false);
  @override
  final ValueNotifier<MusicMetrics> metrics = ValueNotifier(MusicMetrics.idle);

  @override
  Stream<Object> get promptEvents => events.stream;
  @override
  int get promptGeneration => generation;
  @override
  bool get isLoaded => loaded;

  @override
  void setPrompts(List<PromptSlot> slots, {bool resetAfter = false}) {
    sent.add(slots);
    resets.add(resetAfter);
    if (resetAfter) generation++;
  }

  @override
  void setSettings(MrtSettings s) => lastSettings = s;
  @override
  void setSeed(int s) {}
  @override
  void setBufferSize(int s) {}
  @override
  void setVolumeDb(double v) {}
  @override
  void setSolo(bool on) => solo_ = on;
  @override
  bool noteOn(int pitch) {
    noteLog.add('on $pitch');
    return true;
  }

  @override
  bool noteOff(int pitch) {
    noteLog.add('off $pitch');
    return true;
  }

  @override
  bool allNotesOff() {
    noteLog.add('all off');
    return true;
  }

  @override
  void play() {
    plays++;
    state.value = MusicSessionState.playing;
  }

  @override
  void pause() {
    pauses++;
    state.value = MusicSessionState.paused;
  }

  @override
  void togglePlay() =>
      state.value == MusicSessionState.playing ? pause() : play();

  @override
  dynamic noSuchMethod(Invocation i) => super.noSuchMethod(i);
}

class FakeMidi implements MidiInput {
  var present = <MidiDevice>[const MidiDevice(0, 'Keys 49')];
  void Function(MidiNote)? sink;
  var closed = 0;
  var failOpen = false;

  @override
  List<MidiDevice> devices() => present;

  @override
  MidiConnection open(MidiDevice device, void Function(MidiNote) onNote) {
    if (failOpen) throw StateError('${device.name} is in use');
    sink = onNote;
    return _Conn(this);
  }
}

class _Conn implements MidiConnection {
  _Conn(this.m);
  final FakeMidi m;
  @override
  void close() {
    m.closed++;
    m.sink = null;
  }
}

JamController make(
  FakeMusic m, {
  FakeMidi? midi,
  ColliderStorage? storage,
  Duration soloIdle = const Duration(seconds: 30),
}) => JamController(
  music: m,
  storage: storage ?? MemoryColliderStorage(),
  decodeAudio: (_) async => Float32List(16000),
  midi: midi ?? FakeMidi(),
  soloIdle: soloIdle,
  midiPoll: Duration.zero,
);

Float32List frame(double v) =>
    Float32List(2 * mrtFrameSamples)..fillRange(0, 2 * mrtFrameSamples, v);

void main() {
  group('SoloShaper', () {
    test('a held key keeps the gate open and the slider guidance', () {
      final s = SoloShaper();
      const base = MrtSettings(cfgNotes: 2.4);
      final cfg = s.settingsFor(base, held: true).cfgNotes;
      final f = frame(1);
      s.applyGate(f, held: true);
      expect(cfg, 2.4);
      expect(f.every((v) => v == 1), isTrue);
    });

    test('released: gate fades linearly over 2 s', () {
      final s = SoloShaper();
      const frames = 25; // 1 s
      late Float32List last;
      for (var i = 0; i < frames; i++) {
        last = frame(1);
        s.applyGate(last, held: false);
      }
      expect(s.gate, closeTo(0.5, 1e-3));
      // Inside a frame the gain falls monotonically.
      expect(last[0], greaterThan(last[mrtFrameSamples - 1]));
      // Both channels get the same gain.
      expect(last[mrtFrameSamples], last[0]);
      for (var i = 0; i < 30; i++) {
        last = frame(1);
        s.applyGate(last, held: false);
      }
      expect(s.gate, 0);
      expect(last.every((v) => v == 0), isTrue);
    });

    test('a key press opens the gate at once', () {
      final s = SoloShaper();
      for (var i = 0; i < 55; i++) {
        s.applyGate(frame(1), held: false);
      }
      expect(s.gate, 0);
      final f = frame(1);
      s.applyGate(f, held: true);
      expect(s.gate, 1);
      expect(f.first, 1);
    });

    test('note guidance ramps to 50 in 2 s and snaps back on a key', () {
      final s = SoloShaper();
      const base = MrtSettings(cfgNotes: 2.4);
      s.settingsFor(base, held: true);
      var cfg = 0.0;
      for (var i = 0; i < 25; i++) {
        cfg = s.settingsFor(base, held: false).cfgNotes;
      }
      expect(cfg, closeTo((2.4 + 50) / 2, 0.01));
      for (var i = 0; i < 40; i++) {
        cfg = s.settingsFor(base, held: false).cfgNotes;
      }
      expect(cfg, SoloShaper.releasedCfgNotes);
      expect(s.settingsFor(base, held: true).cfgNotes, 2.4);
    });

    test('other settings pass through', () {
      final s = SoloShaper();
      const base = MrtSettings(temperature: 0.7, topK: 9, unmaskWidth: 127);
      final out = s.settingsFor(base, held: false);
      expect(out.temperature, 0.7);
      expect(out.topK, 9);
      expect(out.unmaskWidth, 127);
    });

    test('anyHeld sees onsets, sustained and latched-released notes', () {
      final t = NoteTracker();
      expect(SoloShaper.anyHeld(t), isFalse);
      t.noteOn(60);
      expect(SoloShaper.anyHeld(t), isTrue);
      t.noteOff(60); // released before a frame saw it: still latched
      expect(SoloShaper.anyHeld(t), isTrue);
      t.evaluateAndUpdate(60);
      expect(SoloShaper.anyHeld(t), isFalse);
    });

    test('bypass restores the open state', () {
      final s = SoloShaper();
      for (var i = 0; i < 55; i++) {
        s.applyGate(frame(1), held: false);
        s.settingsFor(const MrtSettings(), held: false);
      }
      s.bypass(const MrtSettings(cfgNotes: 1.5));
      expect(s.gate, 1);
      expect(s.cfgNotes, 1.5);
    });
  });

  group('MIDI', () {
    test('note on, note off and note on with velocity 0', () {
      MidiNote? n(int status, int pitch, int vel) =>
          parseMidiShortMessage(status | pitch << 8 | vel << 16);
      expect(n(0x90, 60, 100)?.on, isTrue);
      expect(n(0x90, 60, 100)?.pitch, 60);
      expect(n(0x80, 61, 64)?.on, isFalse);
      expect(n(0x90, 62, 0)?.on, isFalse);
      expect(n(0x93, 72, 1)?.on, isTrue, reason: 'any channel');
      expect(n(0xB0, 1, 20), isNull, reason: 'control change');
      expect(n(0xE0, 0, 64), isNull, reason: 'pitch bend');
      expect(parseMidiShortMessage(0xFE), isNull, reason: 'active sensing');
    });
  });

  group('helpers', () {
    test('prompt text: Solo prefix, silence, trimming', () {
      expect(jamPromptText('  Jazz ', solo: false), 'Jazz');
      expect(jamPromptText('Jazz', solo: true), 'SOLO Jazz');
      expect(jamPromptText('   ', solo: true), 'silence');
      expect(jamPromptText('', solo: false), 'silence');
    });

    test('colour follows the first character', () {
      expect(promptColorIndex(''), isNull);
      expect(promptColorIndex('  '), isNull);
      expect(promptColorIndex('D'), 68 % 8);
      expect(promptColorIndex('Dreamy'), promptColorIndex('Doom'));
    });

    test('chaos maps 0 / 0.5 / 1 to the documented ends', () {
      expect(chaosFromFraction(0), (0.5, 10));
      expect(chaosFromFraction(0.5), (1.0, 100));
      expect(chaosFromFraction(1), (2.0, 500));
      final (t, k) = chaosFromFraction(0.25);
      expect(t, closeTo(0.75, 1e-9));
      expect(k, 55);
    });

    test('octave label', () {
      expect(octaveLabel(60), 'C4');
      expect(octaveLabel(48), 'C3');
      expect(octaveLabel(12), 'C0');
    });

    test('settings survive JSON and are clamped', () {
      const s = JamSettings(
        temperature: 2,
        topK: 7,
        cfgNotes: 3,
        cfgStyle: 0.5,
        drumless: true,
        autoStrum: true,
        volumeDb: -12,
        bufferSize: 2048,
        seed: 9,
      );
      final back = JamSettings.fromJson(s.toJson());
      expect(back.toJson(), s.toJson());
      final wild = JamSettings.fromJson({
        'temperature': 99,
        'topK': 0,
        'cfgNotes': -4,
        'volumeDb': 5,
        'bufferSize': 123,
      });
      expect(wild.temperature, 3);
      expect(wild.topK, 1);
      expect(wild.cfgNotes, 0);
      expect(wild.volumeDb, 0);
      expect(wild.bufferSize, const JamSettings().bufferSize);
      expect(
        JamSettings.fromJson('junk').toJson(),
        const JamSettings().toJson(),
      );
    });
  });

  group('piano layout', () {
    final layout = PianoLayout(60, 72, const Size(1300, 200), gap: 0);
    // C4..C5 has 8 white keys of 162.5 px.

    test('white keys share the width', () {
      expect(layout.whites.length, 8);
      expect(layout.whites.first.pitch, 60);
      expect(layout.whites.last.pitch, 72);
      expect(layout.whites[1].rect.left, closeTo(162.5, 1e-9));
    });

    test('hits: white key low on the key, black key near the top', () {
      expect(layout.hit(const Offset(80, 190)), 60);
      expect(layout.hit(const Offset(200, 190)), 62);
      // The seam between C and D at the top is C#.
      expect(layout.hit(const Offset(162.5, 20)), 61);
      // Low on the seam it is the white key again.
      expect(layout.hit(const Offset(162.5, 190)), 62);
      expect(layout.hit(const Offset(-5, 10)), isNull);
    });

    test('no black key between E and F', () {
      expect(layout.blacks.map((k) => k.pitch % 12), isNot(contains(5)));
      expect(layout.blacks.length, 5);
    });

    test('a range that starts on a black key skips its seam', () {
      final l = PianoLayout(61, 64, const Size(300, 100));
      expect(l.whites.map((k) => k.pitch), [62, 64]);
      expect(l.blacks.map((k) => k.pitch), [63]);
    });
  });

  group('controller: prompt', () {
    test('opens on the first preset and sends it with the session', () async {
      final m = FakeMusic()..loaded = false;
      final c = make(m);
      expect(c.text, promptSuggestions.first);
      expect(c.rockerIndex, 0);
      // load() hands the prompt over before the session starts; the fake
      // can't load, so only look at what was queued.
      m.loaded = true;
      c.rock(1);
      expect(m.sent.last.single.text, promptSuggestions[1]);
      expect(m.resets.last, isTrue, reason: 'the model resets after a prompt');
      expect(m.sent.last.single.weight, 1.0);
      c.dispose();
    });

    test('typing is debounced, Enter sends at once, no change no send', () {
      fakeAsync((t) {
        final m = FakeMusic();
        final c = make(m);
        c.setText('a');
        c.setText('ab');
        t.elapse(const Duration(milliseconds: 399));
        expect(m.sent, isEmpty);
        t.elapse(const Duration(milliseconds: 2));
        expect(m.sent.single.single.text, 'ab');
        c.setText('abc');
        c.submitText();
        expect(m.sent.length, 2);
        expect(m.sent.last.single.text, 'abc');
        t.elapse(const Duration(seconds: 2));
        expect(m.sent.length, 2, reason: 'the debounce was cancelled');
        c.submitText(); // blur without a change
        expect(m.sent.length, 2);
        c.dispose();
      });
    });

    test('rocker wraps around both ways', () {
      final m = FakeMusic();
      final c = make(m);
      c.rock(-1);
      expect(c.text, promptSuggestions.last);
      expect(c.rockerIndex, promptSuggestions.length - 1);
      c.rock(1);
      expect(c.text, promptSuggestions.first);
      c.dispose();
    });

    test('a custom prompt has no rocker index; a preset match finds it', () {
      final m = FakeMusic();
      final c = make(m);
      c.setText('my own thing');
      expect(c.rockerIndex, -1);
      c.rock(1);
      expect(c.rockerIndex, 0, reason: 'from -1, next is the first');
      c.setText('jazz piano trio');
      expect(c.rockerIndex, 1, reason: 'case-insensitive match');
      c.dispose();
    });

    test('Solo prefixes text prompts, switches list and unmask width', () {
      final m = FakeMusic();
      final c = make(m);
      c.setText('Church Organ');
      c.submitText();
      expect(m.sent.last.single.text, 'Church Organ');
      expect(m.lastSettings!.unmaskWidth, 0);

      c.setSolo(true);
      expect(m.solo_, isTrue);
      expect(m.sent.last.single.text, 'SOLO Church Organ');
      expect(m.resets.last, isTrue);
      expect(m.lastSettings!.unmaskWidth, jamSoloUnmaskWidth);
      expect(c.rockerIndex, -1, reason: 'not in the instrument list');

      c.rock(1);
      expect(c.text, instrumentSuggestions.first);
      expect(m.sent.last.single.text, 'SOLO ${instrumentSuggestions.first}');

      c.setSolo(false);
      expect(m.sent.last.single.text, instrumentSuggestions.first);
      expect(m.lastSettings!.unmaskWidth, 0);
      expect(m.solo_, isFalse);
      c.dispose();
    });

    test('an empty prompt asks for silence', () {
      final m = FakeMusic();
      final c = make(m);
      c.setText('');
      c.submitText();
      expect(m.sent.last.single.text, 'silence');
      c.dispose();
    });

    test('audio prompt replaces the text, clearing returns to it', () async {
      final m = FakeMusic();
      final c = make(m);
      c.setText('Lo-fi Hip Hop Beat');
      c.submitText();
      await c.loadAudioPrompt('C:/x/loop.wav');
      expect(c.isAudioPrompt, isTrue);
      expect(c.shownText, 'loop.wav');
      expect(m.sent.last.single.audioKey, 'file:C:/x/loop.wav');
      expect(m.sent.last.single.audio, isNotNull);

      c.setSolo(true); // the prefix is for text only
      expect(m.sent.last.single.audioKey, 'file:C:/x/loop.wav');

      c.clearAudioPrompt();
      expect(c.isAudioPrompt, isFalse);
      expect(m.sent.last.single.text, 'SOLO Lo-fi Hip Hop Beat');

      await c.loadAudioPrompt('C:/x/loop.wav');
      c.rock(1);
      expect(c.isAudioPrompt, isFalse, reason: 'a preset replaces the file');
      c.dispose();
    });

    test('a file that cannot be read is reported, the prompt stays', () async {
      final m = FakeMusic();
      final c = JamController(
        music: m,
        storage: MemoryColliderStorage(),
        decodeAudio: (_) async => throw const FormatException('no audio'),
        midi: FakeMidi(),
        midiPoll: Duration.zero,
      );
      final notices = <String>[];
      c.notices.listen(notices.add);
      await c.loadAudioPrompt('C:/x/bad.mp3');
      await Future<void>.delayed(Duration.zero);
      expect(c.isAudioPrompt, isFalse);
      expect(notices.single, contains('bad.mp3'));
      c.dispose();
    });

    test('busy while a prompt is being applied', () async {
      final m = FakeMusic();
      final c = make(m);
      c.rock(1);
      expect(c.busy, isTrue);
      m.events.add(PromptsResolved(m.generation - 1, null, null));
      await Future<void>.delayed(Duration.zero);
      expect(c.busy, isTrue, reason: 'a stale reply');
      m.events.add(PromptsResolved(m.generation, null, null));
      await Future<void>.delayed(Duration.zero);
      expect(c.busy, isFalse);
      c.dispose();
    });

    test('colour follows the prompt but keeps through a blank one', () {
      final m = FakeMusic();
      final c = make(m);
      c.setText('Zebra');
      final zebra = c.colorValue;
      c.setText('');
      expect(c.colorValue, zebra);
      c.setText('Abba');
      expect(c.colorValue, isNot(zebra));
      c.dispose();
    });
  });

  group('controller: settings', () {
    test('mapped onto the engine settings', () {
      final m = FakeMusic();
      final c = make(m);
      final s = m.lastSettings!;
      expect((s.temperature, s.topK), (1.1, 50));
      expect((s.cfgNotes, s.cfgStyle, s.cfgDrums), (2.4, 1.6, 4.0));
      expect(s.onsetMode, OnsetMode.mask);
      c.updateSettings(c.settings.copyWith(autoStrum: true, cfgNotes: 4));
      expect(m.lastSettings!.onsetMode, OnsetMode.unmask);
      expect(m.lastSettings!.cfgNotes, 4);
      c.setChaos(2.0, 500);
      expect(m.lastSettings!.temperature, 2.0);
      expect(m.lastSettings!.topK, 500);
      c.restoreDefaults();
      expect(m.lastSettings!.temperature, 1.1);
      expect(m.lastSettings!.onsetMode, OnsetMode.mask);
      c.dispose();
    });

    test('state is restored from storage', () {
      final storage = MemoryColliderStorage();
      final a = make(FakeMusic(), storage: storage);
      a.setSolo(true);
      a.setText('Church Organ');
      a.updateSettings(a.settings.copyWith(volumeDb: -6));
      a.shiftOctave(1);
      a.dispose(); // saves

      final m = FakeMusic();
      final b = make(m, storage: storage);
      expect(b.solo, isTrue);
      expect(m.solo_, isTrue);
      expect(b.text, 'Church Organ');
      expect(b.settings.volumeDb, -6);
      expect(b.octave, 1);
      expect(m.lastSettings!.unmaskWidth, jamSoloUnmaskWidth);
      b.dispose();
    });
  });

  group('controller: notes', () {
    test('the first note starts playback; held notes are published', () {
      final m = FakeMusic();
      final c = make(m);
      expect(m.state.value, MusicSessionState.paused);
      c.noteOn(60);
      expect(m.plays, 1);
      expect(m.noteLog, ['on 60']);
      expect(c.held.value, {60});
      c.noteOn(64);
      expect(m.plays, 1, reason: 'already playing');
      c.noteOff(60);
      expect(c.held.value, {64});
      expect(m.noteLog, ['on 60', 'on 64', 'off 60']);
      c.dispose();
    });

    test('no auto-play while rendering or unloaded', () {
      final m = FakeMusic()..rendering.value = true;
      final c = make(m);
      c.noteOn(60);
      expect(m.plays, 0);
      m.rendering.value = false;
      m.loaded = false;
      c.noteOn(61);
      expect(m.plays, 0);
      c.dispose();
    });

    test('two sources on one pitch: the engine hears one press', () {
      final m = FakeMusic();
      final c = make(m);
      c.noteOn(60);
      c.noteOn(60);
      expect(m.noteLog, ['on 60']);
      c.noteOff(60);
      expect(m.noteLog, ['on 60'], reason: 'still held by the other source');
      c.noteOff(60);
      expect(m.noteLog, ['on 60', 'off 60']);
      c.noteOff(60); // stray release
      expect(m.noteLog.length, 2);
      c.dispose();
    });

    test('out-of-range pitches are ignored', () {
      final m = FakeMusic();
      final c = make(m);
      c.noteOn(-1);
      c.noteOn(128);
      c.noteOff(200);
      expect(m.noteLog, isEmpty);
      c.dispose();
    });

    test('releaseAllNotes', () {
      final m = FakeMusic();
      final c = make(m);
      c.noteOn(60);
      c.noteOn(67);
      c.releaseAllNotes();
      expect(m.noteLog.last, 'all off');
      expect(c.held.value, isEmpty);
      c.noteOff(60);
      expect(m.noteLog.length, 3, reason: 'nothing left to release');
      c.dispose();
    });

    test('dispose lets go of everything', () {
      final m = FakeMusic();
      final c = make(m);
      c.noteOn(60);
      c.dispose();
      expect(m.noteLog.last, 'all off');
    });
  });

  group('controller: computer keyboard', () {
    test('keys play from C4 and map by position', () {
      final m = FakeMusic();
      final c = make(m);
      expect(c.keyDown(PhysicalKeyboardKey.keyA), isTrue);
      expect(c.keyDown(PhysicalKeyboardKey.keyW), isTrue);
      expect(c.keyDown(PhysicalKeyboardKey.semicolon), isTrue);
      expect(c.held.value, {60, 61, 76});
      expect(c.keyDown(PhysicalKeyboardKey.keyQ), isFalse, reason: 'not a key');
      c.keyUp(PhysicalKeyboardKey.keyA);
      expect(c.held.value, {61, 76});
      expect(c.keyUp(PhysicalKeyboardKey.keyA), isFalse);
      c.dispose();
    });

    test('a key that is pressed again while down does not retrigger', () {
      final m = FakeMusic();
      final c = make(m);
      c.keyDown(PhysicalKeyboardKey.keyA);
      c.keyDown(PhysicalKeyboardKey.keyA);
      expect(m.noteLog, ['on 60']);
      c.dispose();
    });

    test('Z and X move the octave, held notes keep their pitch', () {
      final m = FakeMusic();
      final c = make(m);
      c.keyDown(PhysicalKeyboardKey.keyA);
      expect(c.keyDown(PhysicalKeyboardKey.keyX), isTrue);
      expect(c.octave, 1);
      expect(c.baseNote, 72);
      c.keyUp(PhysicalKeyboardKey.keyA);
      expect(m.noteLog, ['on 60', 'off 60'], reason: 'released at 60, not 72');
      c.keyDown(PhysicalKeyboardKey.keyA);
      expect(m.noteLog.last, 'on 72');
      for (var i = 0; i < 10; i++) {
        c.keyDown(PhysicalKeyboardKey.keyX);
      }
      expect(c.octave, maxOctave);
      expect(c.canOctaveUp, isFalse);
      for (var i = 0; i < 20; i++) {
        c.keyDown(PhysicalKeyboardKey.keyZ);
      }
      expect(c.octave, minOctave);
      expect(c.pianoRange, (12, 28));
      c.dispose();
    });

    test('releaseKeys lets go of every key', () {
      final m = FakeMusic();
      final c = make(m);
      c.keyDown(PhysicalKeyboardKey.keyA);
      c.keyDown(PhysicalKeyboardKey.keyS);
      c.releaseKeys();
      expect(c.held.value, isEmpty);
      c.dispose();
    });
  });

  group('controller: MIDI', () {
    test('selecting a device turns the computer keyboard off', () {
      final m = FakeMusic();
      final midi = FakeMidi();
      final c = make(m, midi: midi);
      c.refreshMidi();
      expect(c.midiDevices.single.name, 'Keys 49');
      expect(c.computerKeyboard, isTrue);
      c.selectMidi('Keys 49');
      expect(c.computerKeyboard, isFalse);
      expect(c.keyDown(PhysicalKeyboardKey.keyA), isFalse);
      expect(c.pianoRange, (48, 72));

      midi.sink!(const MidiNote(64, on: true));
      expect(c.held.value, {64});
      midi.sink!(const MidiNote(64, on: true)); // device repeats itself
      midi.sink!(const MidiNote(64, on: false));
      expect(m.noteLog, ['on 64', 'off 64']);
      c.dispose();
    });

    test('the piano range widens by whole octaves', () {
      final midi = FakeMidi();
      final c = make(FakeMusic(), midi: midi);
      c.refreshMidi();
      c.selectMidi('Keys 49');
      midi.sink!(const MidiNote(40, on: true));
      midi.sink!(const MidiNote(84, on: true));
      expect(c.pianoRange, (36, 96));
      c.dispose();
    });

    test('switching away releases the device notes and closes it', () {
      final m = FakeMusic();
      final midi = FakeMidi();
      final c = make(m, midi: midi);
      c.refreshMidi();
      c.selectMidi('Keys 49');
      midi.sink!(const MidiNote(60, on: true));
      c.selectMidi(null);
      expect(midi.closed, 1);
      expect(c.held.value, isEmpty);
      expect(c.computerKeyboard, isTrue);
      c.dispose();
    });

    test('unplugging the device falls back to the keyboard', () async {
      final m = FakeMusic();
      final midi = FakeMidi();
      final c = make(m, midi: midi);
      final notices = <String>[];
      c.notices.listen(notices.add);
      c.refreshMidi();
      c.selectMidi('Keys 49');
      midi.sink!(const MidiNote(60, on: true));
      midi.present = [];
      c.refreshMidi();
      await Future<void>.delayed(Duration.zero);
      expect(c.computerKeyboard, isTrue);
      expect(c.held.value, isEmpty);
      expect(notices.single, contains('disconnected'));
      c.dispose();
    });

    test('a device that cannot be opened is reported', () async {
      final midi = FakeMidi()..failOpen = true;
      final c = make(FakeMusic(), midi: midi);
      final notices = <String>[];
      c.notices.listen(notices.add);
      c.refreshMidi();
      c.selectMidi('Keys 49');
      await Future<void>.delayed(Duration.zero);
      expect(c.computerKeyboard, isTrue);
      expect(notices.single, 'Keys 49 is in use');
      c.dispose();
    });

    test('the saved device is reopened at startup, and kept if absent', () {
      final storage = MemoryColliderStorage();
      final midi = FakeMidi();
      final a = make(FakeMusic(), midi: midi, storage: storage);
      a.refreshMidi();
      a.selectMidi('Keys 49');
      a.dispose();

      final b = make(FakeMusic(), midi: midi, storage: storage);
      expect(b.midiName, 'Keys 49');
      b.dispose();

      final gone = FakeMidi()..present = [];
      final c = make(FakeMusic(), midi: gone, storage: storage);
      expect(c.computerKeyboard, isTrue);
      c.dispose(); // must not forget the choice
      final d = make(FakeMusic(), midi: midi, storage: storage);
      expect(d.midiName, 'Keys 49');
      d.dispose();
    });
  });

  group('controller: Solo idle', () {
    test('pauses after 30 s without notes, a note restarts the wait', () {
      fakeAsync((t) {
        final m = FakeMusic();
        final c = make(m);
        c.setSolo(true);
        m.play();
        t.elapse(const Duration(seconds: 29));
        expect(m.pauses, 0);
        c.noteOn(60);
        c.noteOff(60);
        t.elapse(const Duration(seconds: 29));
        expect(m.pauses, 0, reason: 'the note restarted the wait');
        t.elapse(const Duration(seconds: 2));
        expect(m.pauses, 1);
        c.dispose();
      });
    });

    test('a held note resumes a paused Solo', () {
      fakeAsync((t) {
        final m = FakeMusic();
        final c = make(m);
        c.setSolo(true);
        m.play();
        t.elapse(const Duration(seconds: 31));
        expect(m.state.value, MusicSessionState.paused);
        c.noteOn(60);
        expect(m.state.value, MusicSessionState.playing);
        c.dispose();
      });
    });

    test('Jam mode never auto-pauses', () {
      fakeAsync((t) {
        final m = FakeMusic();
        final c = make(m);
        m.play();
        t.elapse(const Duration(minutes: 5));
        expect(m.pauses, 0);
        c.dispose();
      });
    });

    test('leaving Solo cancels the wait', () {
      fakeAsync((t) {
        final m = FakeMusic();
        final c = make(m);
        c.setSolo(true);
        m.play();
        t.elapse(const Duration(seconds: 20));
        c.setSolo(false);
        t.elapse(const Duration(minutes: 1));
        expect(m.pauses, 0);
        c.dispose();
      });
    });
  });

  test('keyboard map: 17 distinct keys over 17 semitones', () {
    expect(qwertyKeys.values.toSet(), {
      for (var i = 0; i <= qwertySpan; i++) i,
    });
    expect(qwertyLabels.keys.toSet(), qwertyKeys.values.toSet());
    // The home row is white keys, the row above black.
    bool black(int s) => isBlackKey(defaultBaseNote + s);
    for (final e in qwertyKeys.entries) {
      final home = {
        PhysicalKeyboardKey.keyA,
        PhysicalKeyboardKey.keyS,
        PhysicalKeyboardKey.keyD,
        PhysicalKeyboardKey.keyF,
        PhysicalKeyboardKey.keyG,
        PhysicalKeyboardKey.keyH,
        PhysicalKeyboardKey.keyJ,
        PhysicalKeyboardKey.keyK,
        PhysicalKeyboardKey.keyL,
        PhysicalKeyboardKey.semicolon,
      };
      expect(black(e.value), !home.contains(e.key), reason: '${e.key}');
    }
  });
}
