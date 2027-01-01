import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

const _blackSemitones = {1, 3, 6, 8, 10};

bool isBlackKey(int pitch) => _blackSemitones.contains(pitch % 12);

class PianoKey {
  const PianoKey(this.pitch, this.rect, {required this.black});
  final int pitch;
  final Rect rect;
  final bool black;
}

/// Where the keys of a piano from [start] to [end] (MIDI notes, inclusive)
/// sit in a box of [size]: white keys share the width, black keys are
/// centred on the seams and cover the top [blackHeight] of the height.
class PianoLayout {
  PianoLayout(
    this.start,
    this.end,
    Size size, {
    this.gap = 2,
    this.blackWidth = 0.7,
    this.blackHeight = 0.6,
  }) {
    final whitePitches = [
      for (var n = start; n <= end; n++)
        if (!isBlackKey(n)) n,
    ];
    final count = math.max(1, whitePitches.length);
    final w = (size.width - gap * (count - 1)) / count;
    final whiteIndex = <int, int>{};
    for (var i = 0; i < whitePitches.length; i++) {
      whiteIndex[whitePitches[i]] = i;
      whites.add(
        PianoKey(
          whitePitches[i],
          Rect.fromLTWH(i * (w + gap), 0, w, size.height),
          black: false,
        ),
      );
    }
    final bw = w * blackWidth;
    for (var n = start; n <= end; n++) {
      if (!isBlackKey(n)) continue;
      // A black key is drawn over the seam after the white key below it.
      final below = whiteIndex[n - 1];
      if (below == null) continue;
      final left = (below + 1) * w + below * gap + gap / 2 - bw / 2;
      blacks.add(
        PianoKey(
          n,
          Rect.fromLTWH(left, 0, bw, size.height * blackHeight),
          black: true,
        ),
      );
    }
  }

  final int start, end;
  final double gap, blackWidth, blackHeight;
  final whites = <PianoKey>[];
  final blacks = <PianoKey>[];

  /// The pitch under [p]; black keys win where they overlap a white one.
  int? hit(Offset p) {
    for (final k in blacks) {
      if (k.rect.contains(p)) return k.pitch;
    }
    for (final k in whites) {
      // The gap between two keys belongs to the left one, so a slide across
      // the piano never passes over dead space.
      final r = Rect.fromLTRB(
        k.rect.left,
        0,
        k.rect.right + gap,
        k.rect.bottom,
      );
      if (r.contains(p)) return k.pitch;
    }
    return null;
  }
}

/// An on-screen piano: press, slide across keys (a glissando releases the key
/// left and presses the one entered) and multi-touch. [held] lights the keys
/// that sound, whoever plays them.
class PianoKeyboard extends StatefulWidget {
  const PianoKeyboard({
    super.key,
    required this.start,
    required this.end,
    required this.held,
    required this.accent,
    required this.onNoteOn,
    required this.onNoteOff,
    this.labels = const {},
  });

  final int start, end;
  final ValueListenable<Set<int>> held;
  final Color accent;
  final ValueChanged<int> onNoteOn, onNoteOff;

  /// Key caps by MIDI note; without one, the C keys show their octave.
  final Map<int, String> labels;

  @override
  State<PianoKeyboard> createState() => _PianoKeyboardState();
}

class _PianoKeyboardState extends State<PianoKeyboard> {
  final _pointers = <int, int>{};
  PianoLayout? _layout;

  @override
  void dispose() {
    for (final pitch in _pointers.values) {
      widget.onNoteOff(pitch);
    }
    _pointers.clear();
    super.dispose();
  }

  void _down(PointerDownEvent e) {
    final pitch = _layout?.hit(e.localPosition);
    if (pitch == null) return;
    _pointers[e.pointer] = pitch;
    widget.onNoteOn(pitch);
  }

  void _move(PointerMoveEvent e) {
    final old = _pointers[e.pointer];
    if (old == null) return;
    final pitch = _layout?.hit(e.localPosition);
    if (pitch == null || pitch == old) return;
    widget.onNoteOff(old);
    _pointers[e.pointer] = pitch;
    widget.onNoteOn(pitch);
  }

  void _up(PointerEvent e) {
    final pitch = _pointers.remove(e.pointer);
    if (pitch != null) widget.onNoteOff(pitch);
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, box) {
        _layout = PianoLayout(
          widget.start,
          widget.end,
          Size(box.maxWidth, box.maxHeight),
        );
        return Listener(
          behavior: HitTestBehavior.opaque,
          onPointerDown: _down,
          onPointerMove: _move,
          onPointerUp: _up,
          onPointerCancel: _up,
          child: CustomPaint(
            size: Size(box.maxWidth, box.maxHeight),
            painter: _PianoPainter(
              _layout!,
              widget.held,
              widget.accent,
              widget.labels,
            ),
          ),
        );
      },
    );
  }
}

class _PianoPainter extends CustomPainter {
  _PianoPainter(this.layout, this.held, this.accent, this.labels)
    : super(repaint: held);

  final PianoLayout layout;
  final ValueListenable<Set<int>> held;
  final Color accent;
  final Map<int, String> labels;

  static const _white = Color(0xFFFAFAFA);
  static const _black = Color(0xFF000000);

  @override
  void paint(Canvas canvas, Size size) {
    final down = held.value;
    for (final k in layout.whites) {
      final on = down.contains(k.pitch);
      canvas.drawRRect(
        RRect.fromRectAndCorners(
          k.rect,
          bottomLeft: const Radius.circular(6),
          bottomRight: const Radius.circular(6),
        ),
        Paint()..color = on ? accent : _white,
      );
      final cap =
          labels[k.pitch] ??
          (labels.isEmpty && k.pitch % 12 == 0
              ? 'C${k.pitch ~/ 12 - 1}'
              : null);
      if (cap != null) {
        _text(
          canvas,
          cap,
          Offset(k.rect.center.dx, k.rect.bottom - 22),
          labels.isEmpty ? 11 : 20,
          _black.withValues(alpha: labels.isEmpty ? 0.4 : 0.85),
        );
      }
    }
    for (final k in layout.blacks) {
      final on = down.contains(k.pitch);
      canvas.drawRRect(
        RRect.fromRectAndCorners(
          k.rect,
          bottomLeft: const Radius.circular(6),
          bottomRight: const Radius.circular(6),
        ),
        Paint()..color = on ? accent : _black,
      );
      final cap = labels[k.pitch];
      if (cap != null) {
        _text(
          canvas,
          cap,
          Offset(k.rect.center.dx, k.rect.bottom - 22),
          20,
          on ? _black : _white,
        );
      }
    }
  }

  void _text(Canvas c, String s, Offset center, double size, Color color) {
    final tp = TextPainter(
      text: TextSpan(
        text: s,
        style: TextStyle(fontSize: size, color: color),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(c, center - Offset(tp.width / 2, tp.height / 2));
  }

  @override
  bool shouldRepaint(_PianoPainter old) =>
      old.layout.start != layout.start ||
      old.layout.end != layout.end ||
      old.accent != accent ||
      !mapEquals(old.labels, labels) ||
      old.layout.whites.length != layout.whites.length ||
      old.layout.whites.firstOrNull?.rect != layout.whites.firstOrNull?.rect;
}
