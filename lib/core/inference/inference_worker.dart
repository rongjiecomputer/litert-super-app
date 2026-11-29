import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import '../litert/compiled_graph.dart';
import '../metrics/run_metrics.dart';
import '../models/model_spec.dart';
import 'inference_options.dart';
import 'model_runner.dart';

/// Work executed inside the inference isolate, next to the loaded model.
///
/// Subclasses must only hold sendable fields (primitives, lists, typed data,
/// plain objects); they are copied to the worker isolate. Use cases add
/// their own tasks; the worker itself stays generic.
abstract class WorkerTask<R> {
  const WorkerTask();
  Future<R> run(WorkerContext ctx);
}

/// A multi-graph pipeline (e.g. a TTS engine) owned by the worker isolate.
///
/// Use cases whose models don't fit [ModelRunner]'s single float32
/// input/output shape load one of these instead; only one engine (or one
/// runner) is resident at a time.
abstract class WorkerEngine {
  void close();
}

/// State visible to tasks inside the worker isolate.
class WorkerContext {
  WorkerContext._(this._send);

  final void Function(Object progress) _send;
  ModelRunner? runner;
  ModelSpec? spec;
  WorkerEngine? engine;
  bool _cancelRequested = false;

  /// Scratch space that survives between tasks (e.g. last result to save).
  final Map<String, Object?> scratch = {};

  bool get isCancelled => _cancelRequested;

  void progress(Object payload) => _send(payload);

  ModelRunner requireRunner() =>
      runner ?? (throw StateError('No model loaded in worker'));

  /// Returns the loaded engine of type [T] or throws.
  T requireEngine<T extends WorkerEngine>() {
    final e = engine;
    if (e is T) return e;
    throw StateError('No ${T.toString()} loaded in worker');
  }

  /// Closes whatever model or engine is resident, then the LiteRT
  /// environment if no graph is left open.
  void unloadAll() {
    runner?.close();
    runner = null;
    spec = null;
    engine?.close();
    engine = null;
    CompiledGraph.releaseEnvironment();
  }

  /// Lets queued messages (notably cancel requests) through, then throws
  /// [WorkerCancelled] if cancellation was requested. Long synchronous
  /// loops should call this between steps.
  Future<void> checkpoint() async {
    await Future<void>.delayed(Duration.zero);
    if (_cancelRequested) throw const WorkerCancelled();
  }
}

/// Loads (or reloads) the model and runs one warm-up inference.
class LoadModelTask extends WorkerTask<LoadInfo> {
  const LoadModelTask(this.modelPath, this.spec, this.options);

  final String modelPath;
  final ModelSpec spec;
  final InferenceOptions options;

  @override
  Future<LoadInfo> run(WorkerContext ctx) async {
    ctx.unloadAll();
    final rssBefore = ProcessInfo.currentRss;
    final sw = Stopwatch()..start();
    ModelRunner? runner;
    final double loadMs, warmupMs;
    try {
      runner = ModelRunner.load(modelPath, spec, options);
      loadMs = sw.elapsedMicroseconds / 1000;
      sw
        ..reset()
        ..start();
      // First inference pays for lazy allocation / shader compilation.
      runner.run(Float32List(spec.inputElements));
      warmupMs = sw.elapsedMicroseconds / 1000;
    } catch (_) {
      runner?.close();
      ctx.unloadAll();
      rethrow;
    }
    ctx.runner = runner;
    ctx.spec = spec;
    return LoadInfo(
      optionsSummary: options.summary,
      runtimeLabel: runner.runtimeLabel,
      requested: runner.requestedAccelerators,
      actual: runner.actualAccelerators,
      didFallback: runner.didFallback,
      fullyAccelerated: runner.fullyAccelerated,
      loadMs: loadMs,
      warmupMs: warmupMs,
      rssDeltaBytes: ProcessInfo.currentRss - rssBefore,
      fallbackReason: runner.fallbackReason,
    );
  }
}

class UnloadModelTask extends WorkerTask<void> {
  const UnloadModelTask();
  @override
  Future<void> run(WorkerContext ctx) async => ctx.unloadAll();
}

class WorkerCancelled implements Exception {
  const WorkerCancelled();
  @override
  String toString() => 'Cancelled';
}

/// Main-isolate handle to a long-lived background isolate that owns the
/// loaded LiteRT model. Keeps the UI responsive while inference blocks.
///
/// Use cases share one worker ([shared]) through [WorkerClient]s, so the
/// process holds at most one resident model and one LiteRT environment (one
/// GPU device) however many use cases have been opened.
class InferenceWorker {
  InferenceWorker._(this._isolate, this._toWorker, this._fromWorker);

  final Isolate _isolate;
  final SendPort _toWorker;
  final ReceivePort _fromWorker;
  final _pending = <int, _Pending>{};
  var _nextId = 0;
  var _disposed = false;
  Completer<void>? _disposeAck;

  static Future<InferenceWorker>? _shared;
  static InferenceWorker? _sharedWorker;

  /// The app-wide worker, spawned on first use.
  static Future<InferenceWorker> shared() => _shared ??= () async {
    try {
      return _sharedWorker = await spawn();
    } catch (_) {
      _shared = null;
      rethrow;
    }
  }();

  static Future<InferenceWorker> spawn() async {
    final rp = ReceivePort();
    final ready = Completer<SendPort>();
    InferenceWorker? self;
    rp.listen((m) {
      if (m is SendPort && !ready.isCompleted) {
        ready.complete(m);
      } else {
        self?._onMessage(m);
      }
    });
    final isolate = await Isolate.spawn(
      _workerMain,
      rp.sendPort,
      debugName: 'litert-worker',
    );
    return self = InferenceWorker._(isolate, await ready.future, rp);
  }

  /// A handle for one use case; see [WorkerClient].
  WorkerClient client(
    String label, {
    void Function(WorkerClient by)? onEvicted,
  }) => WorkerClient._(this, label, onEvicted);

  Future<R> run<R>(
    WorkerTask<R> task, {
    void Function(Object progress)? onProgress,
  }) => _submit(task, onProgress, null);

  /// Requests cooperative cancellation of every queued or running task.
  void cancel() => _cancelIds(_pending.keys.toList());

  /// Cancels outstanding tasks, then unloads the model once the running
  /// task has returned (never under it), and stops the isolate.
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    if (identical(_sharedWorker, this)) {
      _shared = null;
      _sharedWorker = null;
    }
    final ack = _disposeAck = Completer<void>();
    _toWorker.send(_DisposeMsg(_pending.keys.toList()));
    await ack.future.timeout(const Duration(seconds: 10), onTimeout: () {});
    _isolate.kill(priority: Isolate.immediate);
    _fromWorker.close();
    for (final p in _pending.values) {
      p.completer.completeError(StateError('Worker disposed'));
    }
    _pending.clear();
    for (final l in _waiting) {
      l.granted.completeError(StateError('Worker disposed'));
    }
    _waiting.clear();
  }

  // ---- Clients: residency and turn-taking ----------------------------------

  /// The client whose model is (or is being) loaded in the worker.
  WorkerClient? _resident;
  var _loadGeneration = 0;
  _Lease? _holder;
  final _waiting = <_Lease>[];

  void _setResident(WorkerClient? c, WorkerClient by) {
    final previous = _resident;
    _resident = c;
    if (previous != null && previous != c && previous != by) {
      previous._onEvicted?.call(by);
    }
  }

  Future<T> _exclusive<T>(
    WorkerClient c,
    Future<T> Function() body,
    void Function(WorkerClient holder)? onWait,
  ) async {
    if (_disposed) throw StateError('Worker disposed');
    final lease = _Lease(c);
    final holder = _holder;
    if (holder == null) {
      _holder = lease;
    } else {
      _waiting.add(lease);
      onWait?.call(holder.client);
      await lease.granted.future;
    }
    try {
      return await body();
    } finally {
      _holder = null;
      if (_waiting.isNotEmpty) {
        final next = _holder = _waiting.removeAt(0);
        next.granted.complete();
      }
    }
  }

  void _cancel(WorkerClient c) {
    for (final l in _waiting.where((l) => l.client == c).toList()) {
      _waiting.remove(l);
      l.granted.completeError(const WorkerCancelled());
    }
    final h = _holder;
    if (h != null && h.client == c) h.cancelled = true;
    _cancelIds([
      for (final e in _pending.entries)
        if (e.value.client == c) e.key,
    ]);
  }

  void _cancelIds(List<int> ids) {
    if (!_disposed && ids.isNotEmpty) _toWorker.send(_CancelMsg(ids));
  }

  Future<R> _submit<R>(
    WorkerTask<R> task,
    void Function(Object progress)? onProgress,
    WorkerClient? client,
  ) {
    if (_disposed) return Future.error(StateError('Worker disposed'));
    final h = _holder;
    // A cancelled job must not start new work between its tasks: the
    // isolate only sees cancel requests for tasks already sent.
    if (client != null && h != null && h.client == client && h.cancelled) {
      return Future.error(const WorkerCancelled());
    }
    final id = _nextId++;
    final p = _Pending(onProgress, client);
    _pending[id] = p;
    _toWorker.send(_TaskMsg(id, task));
    return p.completer.future.then((v) => v as R);
  }

  void _onMessage(Object? m) {
    switch (m) {
      case _ProgressMsg(:final id, :final payload):
        _pending[id]?.onProgress?.call(payload);
      case _DoneMsg(:final id, :final result):
        _pending.remove(id)?.completer.complete(result);
      case _FailedMsg(:final id, :final error, :final stack, :final cancelled):
        _pending
            .remove(id)
            ?.completer
            .completeError(
              cancelled ? const WorkerCancelled() : _RemoteError(error),
              StackTrace.fromString(stack),
            );
      case _DisposedMsg():
        _disposeAck?.complete();
    }
  }
}

/// One use case's handle on a shared [InferenceWorker].
///
/// Clients take turns: [exclusive] holds the worker for a whole job (load
/// if needed, then run), so another client can't swap its model in between.
/// [load] replaces whatever model is resident, but only once the job that
/// may be using it has finished (tasks run in order inside the worker), and
/// tells the previous client through `onEvicted`.
class WorkerClient {
  WorkerClient._(this._worker, this.label, this._onEvicted);

  final InferenceWorker _worker;

  /// Shown to other clients while they wait for this one.
  final String label;
  final void Function(WorkerClient by)? _onEvicted;

  /// Whether this client's model is the one loaded in the worker.
  bool get isResident => _worker._resident == this;

  /// Runs [body] once every earlier job (of any client) has finished, and
  /// keeps other clients' jobs waiting until it returns. [onWait] is called
  /// if the worker is busy. Must not be nested.
  Future<T> exclusive<T>(
    Future<T> Function() body, {
    void Function(WorkerClient holder)? onWait,
  }) => _worker._exclusive(this, body, onWait);

  Future<R> run<R>(
    WorkerTask<R> task, {
    void Function(Object progress)? onProgress,
  }) => _worker._submit(task, onProgress, this);

  /// Runs a task that unloads the resident model and loads this client's
  /// (e.g. [LoadModelTask]).
  Future<R> load<R>(WorkerTask<R> task) async {
    final generation = ++_worker._loadGeneration;
    _worker._setResident(null, this);
    final r = await run(task);
    if (_worker._loadGeneration == generation) _worker._setResident(this, this);
    return r;
  }

  /// Frees this client's model, if it is the resident one.
  Future<void> unload() async {
    if (!isResident) return;
    _worker._setResident(null, this);
    await run(const UnloadModelTask());
  }

  /// Cancels this client's running task, or its job waiting for its turn.
  void cancel() => _worker._cancel(this);

  /// Cancels this client's work and frees its model.
  void close() {
    cancel();
    unload().ignore();
  }
}

class _Lease {
  _Lease(this.client);
  final WorkerClient client;
  final granted = Completer<void>();
  var cancelled = false;
}

class _Pending {
  _Pending(this.onProgress, this.client);
  final completer = Completer<Object?>();
  final void Function(Object progress)? onProgress;
  final WorkerClient? client;
}

class _RemoteError implements Exception {
  _RemoteError(this.message);
  final String message;
  @override
  String toString() => message;
}

// ---- Wire protocol ---------------------------------------------------------

class _TaskMsg {
  const _TaskMsg(this.id, this.task);
  final int id;
  final WorkerTask<Object?> task;
}

class _CancelMsg {
  const _CancelMsg(this.ids);
  final List<int> ids;
}

class _DisposeMsg {
  const _DisposeMsg(this.cancelIds);
  final List<int> cancelIds;
}

class _DisposedMsg {
  const _DisposedMsg();
}

class _ProgressMsg {
  const _ProgressMsg(this.id, this.payload);
  final int id;
  final Object payload;
}

class _DoneMsg {
  const _DoneMsg(this.id, this.result);
  final int id;
  final Object? result;
}

class _FailedMsg {
  const _FailedMsg(this.id, this.error, this.stack, this.cancelled);
  final int id;
  final String error;
  final String stack;
  final bool cancelled;
}

// ---- Worker isolate --------------------------------------------------------

void _workerMain(SendPort out) {
  final inbox = ReceivePort();
  out.send(inbox.sendPort);
  var currentId = -1;
  // Ids cancelled before they started (ids are sent and run in order).
  final cancelled = <int>{};
  final ctx = WorkerContext._((p) => out.send(_ProgressMsg(currentId, p)));
  var queue = Future<void>.value();

  void cancel(List<int> ids) {
    for (final id in ids) {
      if (id == currentId) {
        ctx._cancelRequested = true;
      } else if (id > currentId) {
        cancelled.add(id);
      }
    }
  }

  inbox.listen((m) {
    switch (m) {
      case _CancelMsg(:final ids):
        cancel(ids);
      case _DisposeMsg(:final cancelIds):
        cancel(cancelIds);
        // Queued behind the running task: unloading under it would free
        // tensors it is still writing to.
        queue = queue.then((_) {
          ctx.unloadAll();
          out.send(const _DisposedMsg());
          inbox.close();
        });
      case _TaskMsg(:final id, :final task):
        queue = queue.then((_) async {
          currentId = id;
          ctx._cancelRequested = cancelled.remove(id);
          cancelled.removeWhere((i) => i < id);
          try {
            if (ctx._cancelRequested) throw const WorkerCancelled();
            final result = await task.run(ctx);
            out.send(_DoneMsg(id, result));
          } catch (e, st) {
            out.send(_FailedMsg(id, '$e', '$st', e is WorkerCancelled));
          }
        });
    }
  });
}
