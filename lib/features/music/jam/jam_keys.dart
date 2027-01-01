import 'package:flutter/services.dart';

/// Computer keyboard as a piano, one octave and a half from the home row: the
/// white keys on A S D F G H J K L ; and the black keys on the row above.
/// Keyed by physical position so the layout is the same on AZERTY or
/// Dvorak; the value is the semitone above the base note.
final qwertyKeys = <PhysicalKeyboardKey, int>{
  PhysicalKeyboardKey.keyA: 0,
  PhysicalKeyboardKey.keyW: 1,
  PhysicalKeyboardKey.keyS: 2,
  PhysicalKeyboardKey.keyE: 3,
  PhysicalKeyboardKey.keyD: 4,
  PhysicalKeyboardKey.keyF: 5,
  PhysicalKeyboardKey.keyT: 6,
  PhysicalKeyboardKey.keyG: 7,
  PhysicalKeyboardKey.keyY: 8,
  PhysicalKeyboardKey.keyH: 9,
  PhysicalKeyboardKey.keyU: 10,
  PhysicalKeyboardKey.keyJ: 11,
  PhysicalKeyboardKey.keyK: 12,
  PhysicalKeyboardKey.keyO: 13,
  PhysicalKeyboardKey.keyL: 14,
  PhysicalKeyboardKey.keyP: 15,
  PhysicalKeyboardKey.semicolon: 16,
};

/// Key caps for [qwertyKeys] by semitone, for the on-screen piano.
const qwertyLabels = <int, String>{
  0: 'A',
  1: 'W',
  2: 'S',
  3: 'E',
  4: 'D',
  5: 'F',
  6: 'T',
  7: 'G',
  8: 'Y',
  9: 'H',
  10: 'U',
  11: 'J',
  12: 'K',
  13: 'O',
  14: 'L',
  15: 'P',
  16: ';',
};

/// Highest semitone offset of [qwertyKeys].
const qwertySpan = 16;

/// C4 with the octave offset at 0; `Z` and `X` move it within
/// [minOctave]..[maxOctave].
const defaultBaseNote = 60;
const minOctave = -4, maxOctave = 4;

/// "C3" for MIDI note 48: the octave of the C that [base] is (or follows).
String octaveLabel(int base) => 'C${base ~/ 12 - 1}';
