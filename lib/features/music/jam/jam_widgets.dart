import 'dart:math' as math;

import 'package:flutter/foundation.dart' show ValueListenable;
import 'package:flutter/scheduler.dart';
import 'package:material_ui/material_ui.dart';

import '../music_playback_controller.dart';

const _trackColor = Color(0xFF1A1A1D);
const _thumbHeight = 30.0, _thumbWidth = 64.0, _trackWidth = 40.0;

/// Chaos: one control for temperature and top-k. The fraction 0, 0.5 and 1
/// map to 0.5/10, 1.0/100 and 2.0/500, linearly in between.
(double, int) chaosFromFraction(double f) {
  double map(double lo, double mid, double hi) => f <= 0.5
      ? lo + (mid - lo) * (f / 0.5)
      : mid + (hi - mid) * ((f - 0.5) / 0.5);
  return (map(0.5, 1.0, 2.0), map(10, 100, 500).round());
}

/// A vertical slider with a fixed-size thumb that can carry text, in
/// Magenta RealTime Jam's look. [value] is 0..1 (bottom to top).
class JamSlider extends StatelessWidget {
  const JamSlider({
    super.key,
    required this.label,
    required this.value,
    required this.onChanged,
    this.onChangeStart,
    this.onChangeEnd,
    this.thumbText,
    this.accent,
  });

  final String label;
  final double value;
  final ValueChanged<double> onChanged;
  final VoidCallback? onChangeStart, onChangeEnd;
  final String? thumbText;
  final Color? accent;

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Expanded(
          child: SizedBox(
            width: _trackWidth + 24,
            child: LayoutBuilder(
              builder: (context, box) {
                final usable = box.maxHeight - _thumbHeight;
                double fraction(double dy) =>
                    (1 - (dy - _thumbHeight / 2) / usable).clamp(0.0, 1.0);
                final v = value.clamp(0.0, 1.0);
                // Raw pointer events: a gesture recognizer would wait out
                // its drag slop before the thumb moved.
                return Listener(
                  behavior: HitTestBehavior.opaque,
                  onPointerDown: (e) {
                    onChangeStart?.call();
                    onChanged(fraction(e.localPosition.dy));
                  },
                  onPointerMove: (e) => onChanged(fraction(e.localPosition.dy)),
                  onPointerUp: (_) => onChangeEnd?.call(),
                  onPointerCancel: (_) => onChangeEnd?.call(),
                  child: Stack(
                    alignment: Alignment.topCenter,
                    children: [
                      Container(
                        width: _trackWidth,
                        decoration: BoxDecoration(
                          color: _trackColor,
                          borderRadius: BorderRadius.circular(12),
                        ),
                      ),
                      Positioned(
                        top: (1 - v) * usable,
                        child: Container(
                          width: thumbText == null ? _trackWidth : _thumbWidth,
                          height: _thumbHeight,
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            color: Colors.white,
                            borderRadius: BorderRadius.circular(10),
                          ),
                          child: thumbText == null
                              ? null
                              : Text(
                                  thumbText!,
                                  style: TextStyle(
                                    color: accent ?? Colors.black,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                        ),
                      ),
                    ],
                  ),
                );
              },
            ),
          ),
        ),
        const SizedBox(height: 6),
        Text(label, style: const TextStyle(fontSize: 13)),
      ],
    );
  }
}

/// A slider that springs back to the middle when let go ("Chaos"): 20 % of
/// the remaining distance per frame, so it settles in about a quarter of a
/// second. [onChanged] gets the fraction 0..1 while dragging and while it
/// returns.
class ElasticSlider extends StatefulWidget {
  const ElasticSlider({
    super.key,
    required this.label,
    required this.onChanged,
    this.accent,
  });

  final String label;
  final ValueChanged<double> onChanged;
  final Color? accent;

  @override
  State<ElasticSlider> createState() => _ElasticSliderState();
}

class _ElasticSliderState extends State<ElasticSlider>
    with SingleTickerProviderStateMixin {
  late final Ticker _ticker = createTicker(_spring);
  var _fraction = 0.5;

  @override
  void dispose() {
    _ticker.dispose();
    super.dispose();
  }

  void _spring(Duration _) {
    final delta = 0.5 - _fraction;
    if (delta.abs() < 0.002) {
      _ticker.stop();
      setState(() => _fraction = 0.5);
    } else {
      setState(() => _fraction += delta * 0.2);
    }
    widget.onChanged(_fraction);
  }

  @override
  Widget build(BuildContext context) {
    return JamSlider(
      label: widget.label,
      value: _fraction,
      accent: widget.accent,
      onChangeStart: _ticker.stop,
      onChanged: (f) {
        setState(() => _fraction = f);
        widget.onChanged(f);
      },
      onChangeEnd: () {
        if (!_ticker.isActive) _ticker.start();
      },
    );
  }
}

/// Peak level of the left and right channel.
class LevelMeter extends StatelessWidget {
  const LevelMeter({super.key, required this.metrics});
  final ValueListenable<MusicMetrics> metrics;

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<MusicMetrics>(
      valueListenable: metrics,
      builder: (context, m, _) {
        Widget bar(double peak) {
          // Square root: the peak is linear amplitude, the ear is not.
          final level = math.sqrt(peak.clamp(0.0, 1.0));
          return Container(
            width: 45,
            height: 5,
            decoration: BoxDecoration(
              color: const Color(0xFF36373A),
              borderRadius: BorderRadius.circular(3),
            ),
            alignment: Alignment.centerLeft,
            child: FractionallySizedBox(
              widthFactor: level,
              child: Container(
                decoration: BoxDecoration(
                  color: level > 0.95 ? Colors.redAccent : Colors.white,
                  borderRadius: BorderRadius.circular(3),
                ),
              ),
            ),
          );
        }

        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [bar(m.peakL), const SizedBox(height: 4), bar(m.peakR)],
        );
      },
    );
  }
}
