import 'dart:math' as math;
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';

import 'dsp/audio.dart';
import 'tts_controller.dart';

/// Inline waveform editor that picks a [minSeconds]..[maxSeconds] window of
/// the reference audio. Nothing is modified until [onApply].
class ReferenceTrimmer extends StatefulWidget {
  const ReferenceTrimmer({
    super.key,
    required this.controller,
    required this.audio,
    required this.onApply,
    required this.onCancel,
  });

  final TtsController controller;
  final PcmAudio audio;
  final void Function(double startSec, double endSec) onApply;
  final VoidCallback onCancel;

  @override
  State<ReferenceTrimmer> createState() => _ReferenceTrimmerState();
}

enum _Drag { none, start, end, move }

class _ReferenceTrimmerState extends State<ReferenceTrimmer> {
  static const _bins = 600;
  static const _grab = 14.0; // px each side of a handle that still grabs it

  late final Float32List _peaks;
  late double _total;
  late double _start;
  late double _end;
  _Drag _drag = _Drag.none;

  double get _maxLen => math.min(TtsController.maxReferenceSeconds, _total);
  double get _minLen => math.min(TtsController.minReferenceSeconds, _total);

  @override
  void initState() {
    super.initState();
    _total = widget.audio.seconds;
    _start = 0;
    _end = _maxLen;
    _peaks = waveformPeaks(widget.audio.samples, _bins);
    widget.controller.refPlayer.addListener(_onPlayer);
  }

  @override
  void dispose() {
    final c = widget.controller;
    c.refPlayer.removeListener(_onPlayer);
    c.stopReferencePreview();
    super.dispose();
  }

  void _onPlayer() {
    if (mounted) setState(() {});
  }

  bool get _playing => widget.controller.refPlayer.playing;

  Future<void> _togglePlay() async {
    final c = widget.controller;
    if (_playing) {
      await c.stopReferencePreview();
    } else {
      await c.previewReference(startSec: _start, endSec: _end);
    }
  }

  void _down(double x, double width) {
    final sx = _start / _total * width, ex = _end / _total * width;
    final ds = (x - sx).abs(), de = (x - ex).abs();
    if (math.min(ds, de) <= _grab) {
      _drag = ds <= de ? _Drag.start : _Drag.end;
    } else if (x > sx && x < ex) {
      _drag = _Drag.move;
    } else {
      // Outside the window: recentre it on the tap.
      final len = _end - _start;
      final mid = x / width * _total;
      _start = (mid - len / 2).clamp(0.0, _total - len);
      _end = _start + len;
      _drag = _Drag.move;
    }
    widget.controller.stopReferencePreview();
    setState(() {});
  }

  void _update(double dx, double width) {
    final d = dx / width * _total;
    setState(() {
      switch (_drag) {
        case _Drag.start:
          _start = (_start + d).clamp(
            math.max(0.0, _end - _maxLen),
            _end - _minLen,
          );
        case _Drag.end:
          _end = (_end + d).clamp(
            _start + _minLen,
            math.min(_total, _start + _maxLen),
          );
        case _Drag.move:
          final len = _end - _start;
          _start = (_start + d).clamp(0.0, _total - len);
          _end = _start + len;
        case _Drag.none:
          break;
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final p = widget.controller.refPlayer;
    final playhead = _playing
        ? _start + p.position.inMilliseconds / 1000
        : null;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        LayoutBuilder(
          builder: (context, box) {
            final w = box.maxWidth;
            return GestureDetector(
              behavior: HitTestBehavior.opaque,
              onPanDown: (d) => _down(d.localPosition.dx, w),
              onPanUpdate: (d) => _update(d.delta.dx, w),
              onPanEnd: (_) => _drag = _Drag.none,
              onPanCancel: () => _drag = _Drag.none,
              child: MouseRegion(
                cursor: SystemMouseCursors.resizeLeftRight,
                child: CustomPaint(
                  size: Size(w, 80),
                  painter: _WavePainter(
                    peaks: _peaks,
                    startFrac: _start / _total,
                    endFrac: _end / _total,
                    playFrac: playhead == null ? null : playhead / _total,
                    base: theme.colorScheme.outline,
                    accent: theme.colorScheme.primary,
                    shade: theme.colorScheme.surfaceContainerHighest.withValues(
                      alpha: 0.7,
                    ),
                  ),
                ),
              ),
            );
          },
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            IconButton(
              tooltip: _playing ? 'Stop' : 'Play selection',
              onPressed: _togglePlay,
              icon: Icon(_playing ? Icons.stop : Icons.play_arrow),
            ),
            Expanded(
              child: Text(
                '${_fmt(_start)} – ${_fmt(_end)} · ${(_end - _start).toStringAsFixed(1)} s '
                'of ${_total.toStringAsFixed(1)} s '
                '(max ${TtsController.maxReferenceSeconds.toStringAsFixed(0)} s)',
                style: theme.textTheme.bodySmall,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            TextButton(onPressed: widget.onCancel, child: const Text('Cancel')),
            const SizedBox(width: 8),
            FilledButton(
              onPressed: () => widget.onApply(_start, _end),
              child: const Text('Apply'),
            ),
          ],
        ),
      ],
    );
  }

  static String _fmt(double s) {
    final m = s ~/ 60;
    final r = s - m * 60;
    return '$m:${r.toStringAsFixed(1).padLeft(4, '0')}';
  }
}

class _WavePainter extends CustomPainter {
  _WavePainter({
    required this.peaks,
    required this.startFrac,
    required this.endFrac,
    required this.playFrac,
    required this.base,
    required this.accent,
    required this.shade,
  });

  final Float32List peaks;
  final double startFrac, endFrac;
  final double? playFrac;
  final Color base, accent, shade;

  @override
  void paint(Canvas canvas, Size size) {
    final mid = size.height / 2;
    final bw = size.width / peaks.length;
    final sx = startFrac * size.width, ex = endFrac * size.width;
    final paint = Paint()..strokeWidth = math.max(1, bw * 0.7);
    for (var i = 0; i < peaks.length; i++) {
      final x = (i + 0.5) * bw;
      // A 1 px floor keeps silence visible as a line.
      final h = math.max(1.0, peaks[i] * (size.height - 8) / 2);
      paint.color = x >= sx && x <= ex ? accent : base.withValues(alpha: 0.5);
      canvas.drawLine(Offset(x, mid - h), Offset(x, mid + h), paint);
    }
    final dim = Paint()..color = shade;
    canvas.drawRect(Rect.fromLTRB(0, 0, sx, size.height), dim);
    canvas.drawRect(Rect.fromLTRB(ex, 0, size.width, size.height), dim);

    final edge = Paint()
      ..color = accent
      ..strokeWidth = 2;
    canvas.drawLine(Offset(sx, 0), Offset(sx, size.height), edge);
    canvas.drawLine(Offset(ex, 0), Offset(ex, size.height), edge);
    final grip = Paint()..color = accent;
    for (final x in [sx, ex]) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(center: Offset(x, mid), width: 8, height: 28),
          const Radius.circular(4),
        ),
        grip,
      );
    }
    final pf = playFrac;
    if (pf != null) {
      final x = (pf * size.width).clamp(sx, ex);
      canvas.drawLine(
        Offset(x, 0),
        Offset(x, size.height),
        Paint()
          ..color = base
          ..strokeWidth = 1.5,
      );
    }
  }

  @override
  bool shouldRepaint(_WavePainter o) =>
      o.startFrac != startFrac ||
      o.endFrac != endFrac ||
      o.playFrac != playFrac ||
      o.accent != accent ||
      o.base != base;
}
