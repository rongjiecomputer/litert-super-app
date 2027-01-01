import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/scheduler.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'collider_controller.dart';
import 'collider_math.dart';

// Visuals follow Magenta RealTime's Collider PromptSurface.tsx (Apache-2.0,
// Copyright 2026 Google LLC).

const _bg = Color(0xFF202124);
const _strokeWidth = 3.0;
const _labelFont = 13.0;
const _labelMaxWidth = 180.0;
const _dashLen = 5.0, _dashGap = 5.0;
const _volRingMax = 120.0, _volRingAlpha = 0.9;

/// Minimum time between animation steps while music plays.
@visibleForTesting
double colliderPlayingFrameSeconds = 0.030;
const _trashSize = 48.0, _trashHit = 72.0, _trashMargin = 16.0;

/// Cached label layouts, shared by the painter and the hit tests.
class _Labels {
  final _cache = <int, (String, TextPainter)>{};

  TextPainter of(ColliderPrompt p) {
    final cached = _cache[p.id];
    if (cached != null && cached.$1 == p.label) return cached.$2;
    final tp = TextPainter(
      text: TextSpan(
        text: p.label,
        style: TextStyle(
          color: Colors.white.withValues(alpha: p.isAudio ? 0.7 : 1),
          fontSize: _labelFont,
          fontStyle: p.isAudio ? FontStyle.italic : FontStyle.normal,
        ),
      ),
      textAlign: TextAlign.center,
      textDirection: TextDirection.ltr,
      maxLines: 3,
      ellipsis: '…',
    )..layout(maxWidth: _labelMaxWidth);
    _cache[p.id] = (p.label, tp);
    return tp;
  }

  Rect rectOf(ColliderPrompt p) {
    final tp = of(p);
    return Rect.fromLTWH(
      p.ball.x - tp.width / 2,
      p.ball.y - promptRadius - 6 - tp.height,
      tp.width,
      tp.height,
    ).inflate(4);
  }
}

class _Drag {
  _Drag(this.ball, this.prompt, this.offset, this.start);
  final Ball ball;
  final ColliderPrompt? prompt;
  final Offset offset, start;
  var didDrag = false;
  final samples = <DragSample>[];
}

/// The 2D prompt surface: balls, lines, rings, physics and pointer handling.
class ColliderSurface extends StatefulWidget {
  const ColliderSurface({super.key, required this.controller});
  final ColliderController controller;

  @override
  State<ColliderSurface> createState() => _ColliderSurfaceState();
}

class _ColliderSurfaceState extends State<ColliderSurface>
    with SingleTickerProviderStateMixin {
  ColliderController get c => widget.controller;
  late final Ticker _ticker;
  final _labels = _Labels();
  final _trash = ValueNotifier<({bool visible, bool over})>((
    visible: false,
    over: false,
  ));
  final _edit = TextEditingController();
  final _editFocus = FocusNode();
  final _clock = Stopwatch()..start();
  var _last = Duration.zero;
  _Drag? _drag;
  int? _pointer;
  ColliderPrompt? _labelTap;
  Offset? _labelTapAt;
  Duration? _lastBgTapTime;
  Offset? _lastBgTapPos;
  int? _editingShown;
  var _cancelEdit = false;
  Size _size = Size.zero;
  var _order = <int>[];

  @override
  void initState() {
    super.initState();
    _ticker = createTicker(_onTick)..start();
    c.addListener(_onController);
    _editFocus.addListener(() {
      if (!_editFocus.hasFocus) _commitEdit();
    });
  }

  @override
  void dispose() {
    c.removeListener(_onController);
    _ticker.dispose();
    _edit.dispose();
    _editFocus.dispose();
    _trash.dispose();
    super.dispose();
  }

  void _onController() {
    if (!mounted) return;
    if (c.editingId != _editingShown) {
      _editingShown = c.editingId;
      final pr = _editingShown == null ? null : c.promptById(_editingShown!);
      if (pr != null) {
        _edit.text = pr.text;
        if (c.selectAllOnEdit) {
          _edit.selection = TextSelection(
            baseOffset: 0,
            extentOffset: pr.text.length,
          );
        }
        _cancelEdit = false;
        WidgetsBinding.instance.addPostFrameCallback(
          (_) => mounted ? _editFocus.requestFocus() : null,
        );
      }
    }
    setState(() {});
  }

  void _commitEdit() {
    final id = c.editingId;
    if (id == null) return;
    if (!_cancelEdit) c.setText(id, _edit.text);
    c.endEdit();
  }

  void _onTick(Duration t) {
    final dt = (t - _last).inMicroseconds / 1e6;
    // While music plays, the GPU is shared with the model: animate at half
    // rate (dt accumulates, so the motion keeps its speed).
    if (c.playing && dt < colliderPlayingFrameSeconds) return;
    _last = t;
    final drag = _drag;
    final animating = c.step(
      dt,
      dragged: drag != null && drag.didDrag ? drag.ball : null,
    );
    if (animating) c.repaint.tick();
  }

  // ---- hit tests ---------------------------------------------------------------

  ({Ball ball, ColliderPrompt? prompt})? _hitBall(Offset pos) {
    ({Ball ball, ColliderPrompt? prompt})? best;
    var bestScore = double.infinity;
    void test(Ball b, ColliderPrompt? p) {
      final d = (b.pos - pos).distance;
      final r = b.moving ? b.hitRadius : b.radius;
      if (d <= r && d / r < bestScore) {
        bestScore = d / r;
        best = (ball: b, prompt: p);
      }
    }

    for (final p in c.prompts) {
      test(p.ball, p);
    }
    test(c.listener, null);
    return best;
  }

  Rect get _trashRect => Rect.fromCenter(
    center: Offset(
      _size.width - _trashMargin - _trashSize / 2,
      _size.height / 2,
    ),
    width: _trashHit,
    height: _trashHit,
  );

  // ---- pointer ---------------------------------------------------------------------

  void _down(PointerDownEvent e) {
    if (_pointer != null || e.buttons != kPrimaryButton) return;
    // Taking focus away from a label editor commits it.
    Focus.maybeOf(context)?.requestFocus();
    final pos = e.localPosition;
    final hit = _hitBall(pos);
    if (hit != null) {
      _pointer = e.pointer;
      final pr = hit.prompt;
      if (pr == null || pr.id != c.selectedId) c.select(null);
      hit.ball.stop();
      _drag = _Drag(hit.ball, pr, pos - hit.ball.pos, pos)
        ..samples.add(DragSample(hit.ball.pos, e.timeStamp));
      if (pr != null) {
        Future<void>.delayed(const Duration(milliseconds: 200), () {
          final d = _drag;
          if (mounted && d != null && identical(d.prompt, pr)) {
            _trash.value = (visible: true, over: _trash.value.over);
          }
        });
      }
      return;
    }
    for (final p in c.prompts) {
      if (!p.isAudio && _labels.rectOf(p).contains(pos)) {
        _pointer = e.pointer;
        _labelTap = p;
        _labelTapAt = pos;
        return;
      }
    }
    _pointer = e.pointer;
    c.select(null);
    _labelTapAt = pos;
  }

  void _move(PointerMoveEvent e) {
    if (e.pointer != _pointer) return;
    final d = _drag;
    if (d == null) return;
    final pos = e.localPosition;
    if (!d.didDrag && (pos - d.start).distance < dragThresholdPx) return;
    d.didDrag = true;
    if (d.prompt != null) {
      _trash.value = (
        visible: _trash.value.visible,
        over: _trashRect.contains(pos),
      );
    }
    c.moveBall(d.ball, pos - d.offset);
    d.samples.add(DragSample(d.ball.pos, e.timeStamp));
    if (d.samples.length > 5) d.samples.removeAt(0);
  }

  void _up(PointerUpEvent e) {
    if (e.pointer != _pointer) return;
    _pointer = null;
    final d = _drag;
    final pos = e.localPosition;
    _drag = null;
    final overTrash = _trash.value.over;
    _trash.value = (visible: false, over: false);
    if (d != null) {
      final pr = d.prompt;
      if (d.didDrag && pr != null && overTrash) {
        c.deletePrompt(pr.id);
        return;
      }
      if (!d.didDrag && pr != null) c.select(pr.id);
      if (d.didDrag) {
        c.releaseBall(d.ball, throwVelocity(d.samples, e.timeStamp));
      }
      return;
    }
    final tap = _labelTap;
    _labelTap = null;
    final at = _labelTapAt;
    if (at == null || (pos - at).distance > 6) return;
    if (tap != null) {
      c.beginEdit(tap.id);
      return;
    }
    final prevT = _lastBgTapTime, prevP = _lastBgTapPos;
    if (prevT != null &&
        prevP != null &&
        e.timeStamp - prevT < const Duration(milliseconds: 350) &&
        (pos - prevP).distance < 24) {
      _lastBgTapTime = null;
      c.addPrompt(pos);
    } else {
      _lastBgTapTime = e.timeStamp;
      _lastBgTapPos = pos;
    }
  }

  void _cancel(PointerCancelEvent e) {
    if (e.pointer != _pointer) return;
    _pointer = null;
    final d = _drag;
    _drag = null;
    _labelTap = null;
    _trash.value = (visible: false, over: false);
    if (d != null && d.didDrag) c.releaseBall(d.ball, null);
  }

  void _hover(PointerHoverEvent e) {
    if (_drag != null) return;
    final pos = e.localPosition;
    final entries = <(int, double)>[
      for (final p in c.prompts) (p.id, (p.ball.pos - pos).distanceSquared),
      (-1, (c.listener.pos - pos).distanceSquared),
    ]..sort((a, b) => b.$2.compareTo(a.$2));
    final order = [for (final e in entries) e.$1];
    if (order.length != _order.length ||
        !List.generate(
          order.length,
          (i) => order[i] == _order[i],
        ).every((x) => x)) {
      _order = order;
      c.repaint.tick();
    }
  }

  // ---- build -----------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, box) {
        final size = Size(box.maxWidth, box.maxHeight);
        if (size != _size) {
          _size = size;
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted) c.attach(size);
          });
        }
        final editing = c.editingId == null ? null : c.promptById(c.editingId!);
        return ClipRect(
          child: Container(
            color: _bg,
            child: Stack(
              children: [
                Positioned.fill(
                  child: MouseRegion(
                    onHover: _hover,
                    child: Listener(
                      behavior: HitTestBehavior.opaque,
                      onPointerDown: _down,
                      onPointerMove: _move,
                      onPointerUp: _up,
                      onPointerCancel: _cancel,
                      child: RepaintBoundary(
                        child: CustomPaint(
                          painter: _SurfacePainter(
                            c,
                            _labels,
                            _trash,
                            _clock,
                            () => _order,
                            editing?.id,
                          ),
                          size: Size.infinite,
                        ),
                      ),
                    ),
                  ),
                ),
                if (editing != null) _editor(editing, size),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _editor(ColliderPrompt p, Size size) {
    const w = _labelMaxWidth;
    final left = (p.ball.x - w / 2).clamp(
      4.0,
      math.max(4.0, size.width - w - 4),
    );
    final top = math.max(4.0, p.ball.y - promptRadius - 6 - 40);
    return Positioned(
      left: left.toDouble(),
      top: top,
      width: w,
      child: Focus(
        onKeyEvent: (_, e) {
          if (e is KeyDownEvent && e.logicalKey == LogicalKeyboardKey.escape) {
            _cancelEdit = true;
            _editFocus.unfocus();
            return KeyEventResult.handled;
          }
          return KeyEventResult.ignored;
        },
        child: TextField(
          controller: _edit,
          focusNode: _editFocus,
          maxLength: 1000,
          maxLines: 1,
          textAlign: TextAlign.center,
          textInputAction: TextInputAction.done,
          onSubmitted: (_) => _editFocus.unfocus(),
          style: const TextStyle(color: Colors.white, fontSize: _labelFont),
          cursorColor: Colors.white,
          decoration: InputDecoration(
            counterText: '',
            isDense: true,
            filled: true,
            fillColor: Colors.white.withValues(alpha: 0.12),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(8),
              borderSide: BorderSide.none,
            ),
          ),
        ),
      ),
    );
  }
}

class _SurfacePainter extends CustomPainter {
  _SurfacePainter(
    this.c,
    this.labels,
    this.trash,
    this.clock,
    this.order,
    this.editingId,
  ) : super(repaint: Listenable.merge([c.repaint, trash]));

  final ColliderController c;
  final _Labels labels;
  final ValueNotifier<({bool visible, bool over})> trash;
  final Stopwatch clock;
  final List<int> Function() order;
  final int? editingId;

  Color _color(ColliderPrompt p) =>
      Color(colliderColors[p.colorIndex % colliderColors.length]);

  @override
  void paint(Canvas canvas, Size size) {
    final prompts = c.prompts;
    final w = c.weights;
    final lpos = c.listener.pos;

    // Influence lines and volume rings.
    for (var i = 0; i < prompts.length; i++) {
      final p = prompts[i];
      final paint = Paint()
        ..color = _color(p).withValues(alpha: w[i])
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1;
      _dashed(canvas, lpos, p.ball.pos, p.dashOffset, paint);
    }
    for (var i = 0; i < prompts.length; i++) {
      final p = prompts[i];
      final base = promptRadius + (_volRingMax - promptRadius) * c.level;
      final r = promptRadius + (base - promptRadius) * w[i];
      canvas.drawCircle(
        p.ball.pos,
        r,
        Paint()..color = _color(p).withValues(alpha: w[i] * _volRingAlpha),
      );
    }

    // Balls, farthest from the cursor first so the nearest is on top.
    final keys = <int>[
      ...order().where((k) => k == -1 || c.promptById(k) != null),
    ];
    for (final p in prompts) {
      if (!keys.contains(p.id)) keys.add(p.id);
    }
    if (!keys.contains(-1)) keys.add(-1);
    for (final k in keys) {
      if (k == -1) {
        canvas.drawCircle(lpos, listenerRadius, Paint()..color = Colors.white);
        continue;
      }
      final p = c.promptById(k)!;
      _prompt(canvas, p, w[prompts.indexOf(p)]);
    }

    _trashZone(canvas, size);
  }

  void _prompt(Canvas canvas, ColliderPrompt p, double w) {
    final pos = p.ball.pos;
    final color = _color(p);
    if (p.id == c.selectedId) {
      canvas.drawCircle(
        pos,
        promptRadius + 4,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1,
      );
    }
    if (p.loading) {
      final rr = promptRadius + 4;
      final a = clock.elapsedMilliseconds / 1000 * 2 * math.pi * 1.2;
      canvas.drawArc(
        Rect.fromCircle(center: pos, radius: rr),
        a,
        2 * math.pi * 0.2,
        false,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2
          ..strokeCap = StrokeCap.round,
      );
    }
    if (p.error) {
      canvas.drawCircle(
        pos,
        promptRadius + 4,
        Paint()
          ..color = const Color(0xFFFF5252)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2,
      );
    }
    canvas.drawCircle(pos, promptRadius, Paint()..color = _bg);
    canvas.drawCircle(
      pos,
      promptRadius - _strokeWidth / 2,
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = _strokeWidth,
    );
    if (w > 0.001) {
      final r = promptRadius - 3;
      final rect = Rect.fromCircle(center: pos, radius: r);
      final fill = Paint()..color = color;
      if (w >= 0.999) {
        canvas.drawCircle(pos, r, fill);
      } else {
        canvas.drawArc(rect, -math.pi / 2, w * 2 * math.pi, true, fill);
      }
    }
    if (p.id != editingId) {
      final tp = labels.of(p);
      tp.paint(
        canvas,
        Offset(pos.dx - tp.width / 2, pos.dy - promptRadius - 6 - tp.height),
      );
    }
  }

  void _dashed(Canvas canvas, Offset a, Offset b, double offset, Paint paint) {
    final len = (b - a).distance;
    if (len < 1) return;
    final dir = (b - a) / len;
    const period = _dashLen + _dashGap;
    var s = -(offset % period);
    while (s < len) {
      final s0 = math.max(0.0, s), s1 = math.min(len, s + _dashLen);
      if (s1 > s0) canvas.drawLine(a + dir * s0, a + dir * s1, paint);
      s += period;
    }
  }

  void _trashZone(Canvas canvas, Size size) {
    final t = trash.value;
    if (!t.visible) return;
    final center = Offset(
      size.width - _trashMargin - _trashSize / 2,
      size.height / 2,
    );
    canvas.drawCircle(
      center,
      _trashSize / 2 * (t.over ? 1.4 : 1),
      Paint()
        ..color = t.over ? const Color(0xFFDC2626) : const Color(0xFF36373A),
    );
    final icon = TextPainter(
      text: TextSpan(
        text: String.fromCharCode(Icons.delete_outline.codePoint),
        style: TextStyle(
          fontFamily: Icons.delete_outline.fontFamily,
          package: Icons.delete_outline.fontPackage,
          fontSize: 22,
          color: Colors.white70,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    icon.paint(canvas, center - Offset(icon.width / 2, icon.height / 2));
  }

  @override
  bool shouldRepaint(_SurfacePainter old) => old.editingId != editingId;
}
