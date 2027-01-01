import 'dart:typed_data';

import 'conditioning.dart';
import 'mrt_engine.dart' show mrtFrameSamples, mrtSampleRate;

/// Jam's Solo mode, applied per generated frame next to the engine.
///
/// A solo instrument should only be heard while it is played: the output gate
/// opens the moment a key is down and fades out linearly over [decaySeconds]
/// after the last key is released. The note guidance (`cfgNotes`) is the
/// slider's value while a key is down and ramps to [releasedCfgNotes] over
/// the same time afterwards, so the model stops inventing notes of its own
/// once the player lets go (the reference Jam ramps the same way in its audio
/// callback; here the ring sits between generation and playback, so the
/// shaping follows the notes at generation time instead).
///
/// Call [settingsFor] once before every generated frame and [applyGate] on
/// the frame it returns: both advance their state by one frame.
class SoloShaper {
  SoloShaper({this.decaySeconds = 2.0});

  static const releasedCfgNotes = 50.0;

  final double decaySeconds;

  /// Output gain, 0..1.
  double gate = 1;

  /// Note guidance currently in effect. Starts at the released value: with no
  /// key down nothing should be invented.
  double cfgNotes = releasedCfgNotes;

  /// Whether any pitch is sounding or has a latched onset. A key tapped and
  /// released inside one frame still counts for that frame, so a short tap is
  /// heard.
  static bool anyHeld(NoteTracker notes) {
    for (var i = 0; i < mrtPitches; i++) {
      if (notes.peek(i) != NoteState.idle) return true;
    }
    return false;
  }

  /// [base] with the note guidance for the next frame.
  MrtSettings settingsFor(MrtSettings base, {required bool held}) {
    final slider = base.cfgNotes;
    if (held) {
      cfgNotes = slider;
    } else if (cfgNotes < releasedCfgNotes) {
      final perFrame =
          (releasedCfgNotes - slider) *
          mrtFrameSamples /
          (mrtSampleRate * decaySeconds);
      final next = cfgNotes + perFrame;
      cfgNotes = next < releasedCfgNotes ? next : releasedCfgNotes;
    }
    return base.copyWith(cfgNotes: cfgNotes);
  }

  /// Fades the planar [frame] (left block, then right block) in place.
  void applyGate(Float32List frame, {required bool held}) {
    if (held) {
      gate = 1;
      return;
    }
    if (gate <= 0) {
      frame.fillRange(0, frame.length, 0);
      return;
    }
    final step = 1 / (mrtSampleRate * decaySeconds);
    for (var i = 0; i < mrtFrameSamples; i++) {
      gate = gate > step ? gate - step : 0;
      final g = gate;
      frame[i] *= g;
      frame[mrtFrameSamples + i] *= g;
    }
  }

  /// Back to the open state (Jam mode, or Solo just switched on with the
  /// slider's guidance).
  void bypass(MrtSettings base) {
    gate = 1;
    cfgNotes = base.cfgNotes;
  }
}
