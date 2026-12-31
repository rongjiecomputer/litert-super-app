import 'dart:async';
import 'dart:math' as math;
import 'dart:ui';

// Ported from Magenta RealTime's Collider (PromptSurface.tsx, App.tsx),
// Apache-2.0, Copyright 2026 Google LLC.

const maxPrompts = 6;

const promptRadius = 20.0;
const listenerRadius = 25.0;
const minThrowSpeed = 250.0;
const maxThrowSpeed = 3000.0;
const movingHitboxScale = 4.0;
const boostSettleRate = 4.0;
const dragThresholdPx = 3.0;

/// A release only throws if the last drag sample is this fresh.
const throwFreshness = Duration(milliseconds: 40);

const falloff = 2.0;

/// Weights of [prompts] as heard from [listener]: inverse-square distance,
/// normalized to sum to 1; a prompt within 1 px takes everything.
List<double> calculateWeights(Offset listener, List<Offset> prompts) {
  if (prompts.isEmpty) return const [];
  final d = [for (final p in prompts) (p - listener).distance];
  final near = d.indexWhere((x) => x < 1);
  if (near != -1) {
    return [for (var i = 0; i < d.length; i++) i == near ? 1.0 : 0.0];
  }
  final raw = [for (final x in d) 1 / math.pow(x, falloff)];
  final sum = raw.fold(0.0, (a, b) => a + b);
  return [for (final r in raw) r / sum];
}

/// Engine slot for each prompt (-1 if none is free). Audio prompts keep the
/// slot they were assigned (their audio is bound to it); text prompts take
/// the remaining slots in order.
List<int> assignEngineSlots(List<({bool isAudio, int? audioSlot})> prompts) {
  final taken = {
    for (final p in prompts)
      if (p.isAudio && p.audioSlot != null) p.audioSlot!,
  };
  var next = 0;
  return [
    for (final p in prompts)
      if (p.isAudio && p.audioSlot != null)
        p.audioSlot!
      else
        () {
          while (next < maxPrompts && taken.contains(next)) {
            next++;
          }
          return next < maxPrompts ? next++ : -1;
        }(),
  ];
}

int findFreeAudioSlot(Iterable<int?> usedAudioSlots) {
  final used = usedAudioSlots.toSet();
  for (var s = 0; s < maxPrompts; s++) {
    if (!used.contains(s)) return s;
  }
  return -1;
}

/// Slider position 0..1 to physics speed: the squared curve gives slow
/// speeds most of the travel.
double sliderToSpeed(double t) => t * t * defaultPhysicsSpeed;
const defaultPhysicsSpeed = 0.5;

/// Vertices of an equilateral triangle (top, bottom-right, bottom-left)
/// filling [size] with [pad] above and below, and its centroid.
({List<Offset> prompts, Offset listener}) initialLayout(
  Size size, {
  double pad = 60,
  int count = 3,
}) {
  final cx = size.width / 2;
  final r = 2 * (size.height - 2 * pad) / 3;
  final cy = pad + r;
  const angles = [-math.pi / 2, math.pi / 6, 5 * math.pi / 6];
  return (
    prompts: [
      for (var i = 0; i < count; i++)
        Offset(
          cx + r * math.cos(angles[i % 3]),
          cy + r * math.sin(angles[i % 3]),
        ),
    ],
    listener: Offset(cx, cy),
  );
}

/// A prompt or the listener: position, velocity and the launch boost that
/// decays to the global speed.
class Ball {
  Ball(this.x, this.y, this.radius);

  double x, y;
  double vx = 0, vy = 0;
  double boost = 1;
  final double radius;

  /// Has a velocity from a throw or a collision.
  bool moving = false;

  Offset get pos => Offset(x, y);

  double get speed => math.sqrt(vx * vx + vy * vy);

  /// Hit-test radius: fast balls are easier to catch.
  double get hitRadius {
    final t = math.min(1.0, speed / maxThrowSpeed);
    return radius * (1 + (movingHitboxScale - 1) * t);
  }

  void stop() {
    vx = vy = 0;
    moving = false;
  }

  void launch(double vx, double vy) {
    this.vx = vx;
    this.vy = vy;
    boost = 1;
    moving = true;
  }
}

/// Moves [b] by [rawDt] seconds: the boost settles toward [globalSpeed],
/// then the ball is integrated and bounced off the walls of [bounds].
void advanceBall(Ball b, double rawDt, double globalSpeed, Rect bounds) {
  b.boost += (globalSpeed - b.boost) * math.min(1.0, rawDt * boostSettleRate);
  final dt = rawDt * b.boost;

  final speed = b.speed;
  if (speed > maxThrowSpeed) {
    final s = maxThrowSpeed / speed;
    b.vx *= s;
    b.vy *= s;
  }
  b.x += b.vx * dt;
  b.y += b.vy * dt;

  final r = b.radius;
  if (b.x < bounds.left + r) {
    b.x = 2 * (bounds.left + r) - b.x;
    b.vx = b.vx.abs();
  }
  if (b.x > bounds.right - r) {
    b.x = 2 * (bounds.right - r) - b.x;
    b.vx = -b.vx.abs();
  }
  if (b.y < bounds.top + r) {
    b.y = 2 * (bounds.top + r) - b.y;
    b.vy = b.vy.abs();
  }
  if (b.y > bounds.bottom - r) {
    b.y = 2 * (bounds.bottom - r) - b.y;
    b.vy = -b.vy.abs();
  }
}

/// Pairwise elastic collisions of equal-mass [balls]. A [dragged] ball is an
/// immovable wall of zero velocity; stationary balls that get hit start
/// moving.
void resolveCollisions(
  List<Ball> balls,
  Ball? dragged,
  double globalSpeed, {
}) {
  final n = balls.length;
  final x = [for (final b in balls) b.x], y = [for (final b in balls) b.y];
  final vx = [
    for (final b in balls) identical(b, dragged) || !b.moving ? 0.0 : b.vx,
  ];
  final vy = [
    for (final b in balls) identical(b, dragged) || !b.moving ? 0.0 : b.vy,
  ];
  for (var i = 0; i < n; i++) {
    for (var j = i + 1; j < n; j++) {
      final a = balls[i], b = balls[j];
      final dx = x[j] - x[i], dy = y[j] - y[i];
      final dist = math.sqrt(dx * dx + dy * dy);
      final minDist = a.radius + b.radius;
      if (dist >= minDist || dist < 0.001) continue;
      final nx = dx / dist, ny = dy / dist;
      final vRel = (vx[i] - vx[j]) * nx + (vy[i] - vy[j]) * ny;
      if (vRel <= 0) continue;
      final dragA = identical(a, dragged), dragB = identical(b, dragged);
      if (dragA) {
        vx[j] += vRel * nx;
        vy[j] += vRel * ny;
      } else if (dragB) {
        vx[i] -= vRel * nx;
        vy[i] -= vRel * ny;
      } else {
        vx[i] -= vRel * nx;
        vy[i] -= vRel * ny;
        vx[j] += vRel * nx;
        vy[j] += vRel * ny;
      }
      final overlap = minDist - dist;
      if (!dragA && !dragB) {
        x[i] -= nx * overlap * 0.5;
        y[i] -= ny * overlap * 0.5;
        x[j] += nx * overlap * 0.5;
        y[j] += ny * overlap * 0.5;
      } else if (dragA) {
        x[j] += nx * overlap;
        y[j] += ny * overlap;
      } else {
        x[i] -= nx * overlap;
        y[i] -= ny * overlap;
      }
    }
  }
  for (var i = 0; i < n; i++) {
    final b = balls[i];
    if (identical(b, dragged)) continue;
    if (b.moving) {
      b.x = x[i];
      b.y = y[i];
      b.vx = vx[i];
      b.vy = vy[i];
    } else if (vx[i] != 0 || vy[i] != 0) {
      b
        ..x = x[i]
        ..y = y[i]
        ..vx = vx[i]
        ..vy = vy[i]
        ..boost = globalSpeed
        ..moving = true;
    }
  }
}

/// One pointer sample of a drag, for the release velocity.
class DragSample {
  const DragSample(this.pos, this.time);
  final Offset pos;
  final Duration time;
}

/// Release velocity (px/s) of a drag from its last samples, or null if the
/// drag is stale or slower than [minThrowSpeed]. Uses the last sample against
/// the one two samples before it, like the original.
Offset? throwVelocity(List<DragSample> samples, Duration releaseTime) {
  if (samples.length < 2) return null;
  final last = samples.last;
  if (releaseTime - last.time >= throwFreshness) return null;
  final prev = samples[math.max(0, samples.length - 3)];
  final dt = (last.time - prev.time).inMicroseconds / 1e6;
  if (dt <= 0.005) return null;
  var v = (last.pos - prev.pos) / dt;
  final speed = v.distance;
  if (speed <= minThrowSpeed) return null;
  if (speed > maxThrowSpeed) v = v * (maxThrowSpeed / speed);
  return v;
}

/// Calls [fire] at most once per [interval]: immediately when idle (leading
/// edge), otherwise once more when the interval is over (trailing edge, so
/// the final state is always sent).
class Throttle {
  Throttle(this.interval, this.fire, {Duration Function()? now})
    : _now = now ?? _stopwatchClock();

  final Duration interval;
  final void Function() fire;
  final Duration Function() _now;
  Duration? _last;
  Timer? _timer;

  static Duration Function() _stopwatchClock() {
    final sw = Stopwatch()..start();
    return () => sw.elapsed;
  }

  bool get pending => _timer != null;

  void request() {
    if (_timer != null) return;
    final last = _last;
    final now = _now();
    if (last == null || now - last >= interval) {
      _last = now;
      fire();
    } else {
      _timer = Timer(interval - (now - last), () {
        _timer = null;
        _last = _now();
        fire();
      });
    }
  }

  void cancel() {
    _timer?.cancel();
    _timer = null;
  }
}
