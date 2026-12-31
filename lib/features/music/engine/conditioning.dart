import 'dart:typed_data';

/// Reserved ids in front of every conditioning vocabulary; the last one
/// (6) is the mask / "model decides" id.
const mrtReservedTokens = 7;
const mrtMaskId = mrtReservedTokens - 1;

const mrtMusicCocaLevels = 12;
const mrtPitches = 128;

/// 12 MusicCoCa tokens + 128 pitch states + 1 drum token.
const mrtCondLength = mrtMusicCocaLevels + mrtPitches + 1;

/// Only the coarsest levels steer generation; the finer tail is pinned to
/// the mask id (`kMusicCoCaMaskedTailLevels` in the reference engine).
const mrtMusicCocaMaskedTail = 6;

/// Per-pitch note lifecycle of the reference `MidiNoteTracker`.
enum NoteState { idle, onset, sustain, onsetReleased }

/// Whether an onset is signalled to the model ("unmask") or every sounding
/// note is just "active" ("mask", the reference default). Auto-Strum in Jam
/// is the unmask mode.
enum OnsetMode { mask, unmask }

/// Single-threaded port of `MidiNoteTracker`. An onset is latched for one
/// frame even when the key is released before the next frame is generated.
class NoteTracker {
  final _state = List<NoteState>.filled(mrtPitches, NoteState.idle);

  void noteOn(int pitch) {
    if (pitch >= 0 && pitch < mrtPitches) _state[pitch] = NoteState.onset;
  }

  void noteOff(int pitch) {
    if (pitch < 0 || pitch >= mrtPitches) return;
    final s = _state[pitch];
    if (s == NoteState.onset) {
      _state[pitch] = NoteState.onsetReleased;
    } else if (s == NoteState.sustain) {
      _state[pitch] = NoteState.idle;
    }
  }

  void allOff() {
    for (var i = 0; i < mrtPitches; i++) {
      noteOff(i);
    }
  }

  void clear() => _state.fillRange(0, mrtPitches, NoteState.idle);

  /// Must run exactly once per pitch per generated frame (the latch).
  NoteState evaluateAndUpdate(int pitch) {
    final s = _state[pitch];
    if (s == NoteState.onset) {
      _state[pitch] = NoteState.sustain;
    } else if (s == NoteState.onsetReleased) {
      _state[pitch] = NoteState.idle;
    }
    return s;
  }

  NoteState peek(int pitch) => _state[pitch];
}

/// Sampling and guidance parameters; immutable and sendable.
class MrtSettings {
  const MrtSettings({
    this.temperature = 1.0,
    this.topK = 100,
    this.cfgStyle = 3.0,
    this.cfgNotes = 5.0,
    this.cfgDrums = 1.0,
    this.onsetMode = OnsetMode.mask,
    this.unmaskWidth = 0,
    this.drumless = false,
  });

  final double temperature;
  final int topK;

  /// Guidance scales, binned in-graph into CFG tokens (style, notes, drums).
  final double cfgStyle, cfgNotes, cfgDrums;
  final OnsetMode onsetMode;

  /// 127 and up marks every idle pitch "off"; below that, only pitches
  /// within this many semitones of a sounding note are unmasked.
  final int unmaskWidth;
  final bool drumless;

  MrtSettings copyWith({
    double? temperature,
    int? topK,
    double? cfgStyle,
    double? cfgNotes,
    double? cfgDrums,
    OnsetMode? onsetMode,
    int? unmaskWidth,
    bool? drumless,
  }) => MrtSettings(
    temperature: temperature ?? this.temperature,
    topK: topK ?? this.topK,
    cfgStyle: cfgStyle ?? this.cfgStyle,
    cfgNotes: cfgNotes ?? this.cfgNotes,
    cfgDrums: cfgDrums ?? this.cfgDrums,
    onsetMode: onsetMode ?? this.onsetMode,
    unmaskWidth: unmaskWidth ?? this.unmaskWidth,
    drumless: drumless ?? this.drumless,
  );
}

/// Token for a sounding [state] (`calculate_token`): 0 off, 1 continuation,
/// 2 onset, 3 active; added to [mrtReservedTokens] by the caller.
int noteToken(NoteState state, OnsetMode mode) {
  if (state == NoteState.idle) return 0;
  if (mode == OnsetMode.unmask) {
    final onset = state == NoteState.onset || state == NoteState.onsetReleased;
    return onset ? 2 : 1;
  }
  return 3;
}

/// Fills [cond] (length [mrtCondLength], ids already offset by the reserved
/// count) as `populate_condition_tokens` + the MusicCoCa prefix of
/// `generate_frame` do. [musicCoca] holds raw tokens 0..1023 (12 of them).
/// [evaluate] is called once per pitch, 0..127 in order.
void populateCondition(
  Int32List cond, {
  required Int32List musicCoca,
  required NoteState Function(int pitch) evaluate,
  required MrtSettings settings,
  int maskedTail = mrtMusicCocaMaskedTail,
}) {
  const kept0 = mrtMusicCocaLevels;
  final kept = kept0 - maskedTail;
  for (var i = 0; i < kept0; i++) {
    cond[i] = i < kept ? musicCoca[i] + mrtReservedTokens : mrtMaskId;
  }
  const base = mrtMusicCocaLevels;
  final mode = settings.onsetMode;
  final width = settings.unmaskWidth;
  if (width >= 127) {
    for (var i = 0; i < mrtPitches; i++) {
      cond[base + i] = mrtReservedTokens + noteToken(evaluate(i), mode);
    }
  } else {
    final states = List<NoteState>.filled(mrtPitches, NoteState.idle);
    final active = <int>[];
    for (var i = 0; i < mrtPitches; i++) {
      cond[base + i] = mrtMaskId;
      final s = evaluate(i);
      states[i] = s;
      if (s != NoteState.idle) active.add(i);
    }
    // Neighbourhoods first, then the notes themselves, so a sounding note is
    // never overwritten by a neighbour's "off".
    for (final i in active) {
      final lo = i - width < 0 ? 0 : i - width;
      final hi = i + width + 1 > mrtPitches ? mrtPitches : i + width + 1;
      for (var j = lo; j < hi; j++) {
        cond[base + j] = mrtReservedTokens;
      }
    }
    for (final i in active) {
      cond[base + i] = mrtReservedTokens + noteToken(states[i], mode);
    }
  }
  cond[base + mrtPitches] = settings.drumless ? mrtReservedTokens : mrtMaskId;
}
