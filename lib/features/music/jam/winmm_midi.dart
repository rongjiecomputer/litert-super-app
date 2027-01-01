import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'midi_input.dart';

// winmm.dll: the Windows multimedia MIDI input API.
const _mmsyserrNoError = 0;
const _mmsyserrAllocated = 4;
const _callbackFunction = 0x00030000;
const _midiInData = 0x3C3; // MIM_DATA
const _midiInCapsSize = 76; // sizeof(MIDIINCAPSW)
const _midiInCapsNameOffset = 8; // WCHAR szPname[32]
const _midiInCapsNameChars = 32;

typedef _MidiInProc = Void Function(
  IntPtr hMidiIn,
  Uint32 msg,
  IntPtr instance,
  IntPtr param1,
  IntPtr param2,
);

typedef _OpenC = Uint32 Function(
  Pointer<IntPtr>,
  Uint32,
  IntPtr,
  IntPtr,
  Uint32,
);
typedef _OpenD = int Function(Pointer<IntPtr>, int, int, int, int);
typedef _HandleC = Uint32 Function(IntPtr);
typedef _HandleD = int Function(int);

/// The library and its one driver callback, shared by every connection.
///
/// The callback arrives on a thread owned by the driver, so it is a
/// `NativeCallable.listener`: the call is posted to this isolate's event
/// loop. It is never closed. A late message for a closed device (the driver
/// may still deliver one while the handle is being closed) would otherwise
/// call into freed code; here it finds no handler and is dropped.
class _WinMm {
  _WinMm._() {
    final lib = DynamicLibrary.open('winmm.dll');
    numDevs = lib.lookupFunction<Uint32 Function(), int Function()>(
      'midiInGetNumDevs',
    );
    getCaps = lib
        .lookupFunction<
          Uint32 Function(UintPtr, Pointer<Uint8>, Uint32),
          int Function(int, Pointer<Uint8>, int)
        >('midiInGetDevCapsW');
    open = lib.lookupFunction<_OpenC, _OpenD>('midiInOpen');
    start = lib.lookupFunction<_HandleC, _HandleD>('midiInStart');
    stop = lib.lookupFunction<_HandleC, _HandleD>('midiInStop');
    reset = lib.lookupFunction<_HandleC, _HandleD>('midiInReset');
    close = lib.lookupFunction<_HandleC, _HandleD>('midiInClose');
    _callback = NativeCallable<_MidiInProc>.listener(_onMessage)
      ..keepIsolateAlive = false;
  }

  static final instance = _WinMm._();

  late final int Function() numDevs;
  late final int Function(int, Pointer<Uint8>, int) getCaps;
  late final _OpenD open;
  late final _HandleD start, stop, reset, close;
  late final NativeCallable<_MidiInProc> _callback;

  /// Open handle -> where its messages go.
  final handlers = <int, void Function(int packed)>{};

  int get callbackAddress => _callback.nativeFunction.address;

  static void _onMessage(int handle, int msg, int context, int p1, int p2) {
    if (msg != _midiInData) return;
    instance.handlers[handle]?.call(p1 & 0xFFFFFFFF);
  }
}

class WinMmMidiInput implements MidiInput {
  WinMmMidiInput() : _w = _WinMm.instance;

  final _WinMm _w;

  @override
  List<MidiDevice> devices() {
    final n = _w.numDevs();
    if (n == 0) return const [];
    final caps = calloc<Uint8>(_midiInCapsSize);
    try {
      return [
        for (var i = 0; i < n; i++)
          if (_w.getCaps(i, caps, _midiInCapsSize) == _mmsyserrNoError)
            MidiDevice(i, _name(caps)),
      ];
    } finally {
      calloc.free(caps);
    }
  }

  static String _name(Pointer<Uint8> caps) {
    final chars = (caps + _midiInCapsNameOffset).cast<Uint16>();
    final units = <int>[];
    for (var i = 0; i < _midiInCapsNameChars; i++) {
      final c = chars[i];
      if (c == 0) break;
      units.add(c);
    }
    return String.fromCharCodes(units);
  }

  @override
  MidiConnection open(MidiDevice device, void Function(MidiNote note) onNote) {
    final out = calloc<IntPtr>();
    try {
      final r = _w.open(
        out,
        device.id,
        _w.callbackAddress,
        0,
        _callbackFunction,
      );
      if (r != _mmsyserrNoError) {
        throw StateError(
          r == _mmsyserrAllocated
              ? '${device.name} is in use by another application'
              : 'Could not open ${device.name} (MIDI error $r)',
        );
      }
      final handle = out.value;
      _w.handlers[handle] = (packed) {
        final note = parseMidiShortMessage(packed);
        if (note != null) onNote(note);
      };
      final s = _w.start(handle);
      if (s != _mmsyserrNoError) {
        _w.handlers.remove(handle);
        _w.close(handle);
        throw StateError('Could not start ${device.name} (MIDI error $s)');
      }
      return _Connection(_w, handle);
    } finally {
      calloc.free(out);
    }
  }
}

class _Connection implements MidiConnection {
  _Connection(this._w, this._handle);
  final _WinMm _w;
  final int _handle;
  var _closed = false;

  @override
  void close() {
    if (_closed) return;
    _closed = true;
    _w.handlers.remove(_handle);
    _w.stop(_handle);
    _w.reset(_handle);
    _w.close(_handle);
  }
}
