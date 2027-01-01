import 'package:material_ui/material_ui.dart';

import 'package:flutter/foundation.dart';

import '../audio/music_audio.dart';
import '../music_playback_controller.dart';

/// Shows a warning after dropouts kept coming for [sustained] (as in
/// Magenta RealTime's TimingIndicator): a run ends when no new dropped frame
/// is seen within [grace]; the warning stays [hold], and is suppressed for
/// [cooldown] after the buffer size was changed.
class DropoutDetector {
  DropoutDetector({
    this.sustained = const Duration(seconds: 3),
    this.grace = const Duration(milliseconds: 400),
    this.hold = const Duration(seconds: 5),
    this.cooldown = const Duration(seconds: 5),
  });

  final Duration sustained, grace, hold, cooldown;

  int _lastFrames = 0;
  Duration? _runStart, _lastDropout, _warnUntil, _quietUntil;

  /// Call on every metrics sample; returns whether the warning is showing.
  bool update(Duration now, int droppedFrames, {required bool playing}) {
    if (!playing) {
      _runStart = null;
      _warnUntil = null;
      _lastFrames = droppedFrames;
      return false;
    }
    if (droppedFrames > _lastFrames) {
      final quiet = _quietUntil;
      if (quiet == null || now >= quiet) {
        final ld = _lastDropout;
        if (_runStart == null || ld == null || now - ld > grace) {
          _runStart = now;
        }
        _lastDropout = now;
        if (now - _runStart! >= sustained) {
          _warnUntil = now + hold;
          _runStart = null;
        }
      }
    } else if (droppedFrames < _lastFrames) {
      // Counter was reset (model reset).
      _runStart = null;
    }
    _lastFrames = droppedFrames;
    final w = _warnUntil;
    return w != null && now < w && (_quietUntil == null || now >= _quietUntil!);
  }

  void bufferChanged(Duration now) {
    _quietUntil = now + cooldown;
    _warnUntil = null;
    _runStart = null;
  }
}

/// Frame time as a share of the 40 ms budget, the buffer-size menu and the
/// dropout warning.
class TimingIndicator extends StatefulWidget {
  const TimingIndicator({
    super.key,
    required this.metrics,
    required this.bufferSize,
    required this.onBufferChanged,
  });

  final ValueListenable<MusicMetrics> metrics;
  final int bufferSize;
  final ValueChanged<int> onBufferChanged;

  @override
  State<TimingIndicator> createState() => _TimingIndicatorState();
}

class _TimingIndicatorState extends State<TimingIndicator> {
  final _detector = DropoutDetector();
  final _clock = Stopwatch()..start();
  var _warning = false;

  @override
  void initState() {
    super.initState();
    widget.metrics.addListener(_sample);
  }

  @override
  void dispose() {
    widget.metrics.removeListener(_sample);
    super.dispose();
  }

  void _sample() {
    final m = widget.metrics.value;
    final w = _detector.update(
      _clock.elapsed,
      m.underrunFrames,
      playing: m.phase == PlaybackPhase.playing,
    );
    if (w != _warning) setState(() => _warning = w);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return ValueListenableBuilder<MusicMetrics>(
      valueListenable: widget.metrics,
      builder: (context, m, _) {
        final pct = m.budgetPercent.round();
        final color = _warning || m.overBudget
            ? theme.colorScheme.error
            : theme.colorScheme.onSurfaceVariant;
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Tooltip(
              message: _warning
                  ? 'Inference time is high. Increase the buffer size to '
                        'avoid dropouts.'
                  : 'Frame time as a share of the 40 ms real-time budget',
              child: Row(
                children: [
                  if (_warning)
                    Icon(Icons.warning_amber, size: 18, color: color),
                  const SizedBox(width: 4),
                  Text(
                    m.frameMs <= 0 ? 'FRAME: –' : 'FRAME: $pct%',
                    style: theme.textTheme.labelLarge?.copyWith(color: color),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 12),
            Text('buffer', style: theme.textTheme.labelMedium),
            const SizedBox(width: 6),
            DropdownButton<int>(
              value: widget.bufferSize,
              isDense: true,
              underline: const SizedBox.shrink(),
              items: [
                for (final s in musicBufferSizes)
                  DropdownMenuItem(
                    value: s,
                    child: Text('${(s * 1000 / 48000).round()} ms'),
                  ),
              ],
              onChanged: (v) {
                if (v == null) return;
                _detector.bufferChanged(_clock.elapsed);
                setState(() => _warning = false);
                widget.onBufferChanged(v);
              },
            ),
            if (_warning) ...[
              const SizedBox(width: 12),
              Text(
                'Inference time is high. Increase the buffer size…',
                style: theme.textTheme.bodySmall?.copyWith(color: color),
              ),
            ],
          ],
        );
      },
    );
  }
}
