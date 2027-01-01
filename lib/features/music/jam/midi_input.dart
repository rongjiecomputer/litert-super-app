import 'dart:io';

import 'winmm_midi.dart';

class MidiDevice {
  const MidiDevice(this.id, this.name);

  /// Driver index; it shifts when devices come and go, so it is only good
  /// right after [MidiInput.devices].
  final int id;
  final String name;

  @override
  String toString() => 'MidiDevice($id, $name)';
}

/// A note going down or up on a device. Velocity is ignored: the model only
/// knows whether a key is held.
class MidiNote {
  const MidiNote(this.pitch, {required this.on});
  final int pitch;
  final bool on;
}

/// Note-on / note-off of a packed MIDI short message (status in the low
/// byte, then the two data bytes), on any channel; null for everything else.
/// A note-on with velocity 0 is a note-off, as the MIDI spec has it.
MidiNote? parseMidiShortMessage(int packed) {
  final status = packed & 0xFF;
  final kind = status & 0xF0;
  if (kind != 0x80 && kind != 0x90) return null;
  final pitch = (packed >> 8) & 0x7F;
  final velocity = (packed >> 16) & 0x7F;
  return MidiNote(pitch, on: kind == 0x90 && velocity > 0);
}

abstract interface class MidiConnection {
  void close();
}

abstract interface class MidiInput {
  /// Input devices present now.
  List<MidiDevice> devices();

  /// Starts delivering [device]'s notes to [onNote] (on the UI isolate).
  /// Throws [StateError] with a readable message when it cannot be opened.
  MidiConnection open(MidiDevice device, void Function(MidiNote note) onNote);
}

/// Platforms without MIDI support: no devices.
class NoMidiInput implements MidiInput {
  const NoMidiInput();

  @override
  List<MidiDevice> devices() => const [];

  @override
  MidiConnection open(MidiDevice device, void Function(MidiNote note) onNote) =>
      throw StateError('MIDI input is not available on this platform');
}

MidiInput createMidiInput() =>
    Platform.isWindows ? WinMmMidiInput() : const NoMidiInput();
