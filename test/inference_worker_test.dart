import 'package:ai_litert/core/inference/inference_worker.dart';
import 'package:flutter_test/flutter_test.dart';

/// Stands in for a model load: records which client's "model" is resident.
class _FakeLoad extends WorkerTask<String> {
  const _FakeLoad(this.name);
  final String name;

  @override
  Future<String> run(WorkerContext ctx) async {
    ctx.scratch['model'] = name;
    return name;
  }
}

/// Runs [steps] cooperative steps, then reports the resident "model".
class _Work extends WorkerTask<String?> {
  const _Work(this.steps);
  final int steps;

  @override
  Future<String?> run(WorkerContext ctx) async {
    for (var i = 0; i < steps; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 5));
      await ctx.checkpoint();
    }
    return ctx.scratch['model'] as String?;
  }
}

void main() {
  late InferenceWorker worker;

  setUp(() async => worker = await InferenceWorker.spawn());
  tearDown(() => worker.dispose());

  test('loading evicts the previous client and notifies it', () async {
    final evictedBy = <String>[];
    final a = worker.client('A', onEvicted: (by) => evictedBy.add(by.label));
    final b = worker.client('B');

    await a.load(const _FakeLoad('a'));
    expect(a.isResident, isTrue);

    await a.load(const _FakeLoad('a2'));
    expect(evictedBy, isEmpty, reason: 'reloading your own model');

    await b.load(const _FakeLoad('b'));
    expect(b.isResident, isTrue);
    expect(a.isResident, isFalse);
    expect(evictedBy, ['B']);
  });

  test('a job waits for the running job before swapping models', () async {
    final a = worker.client('A');
    final b = worker.client('B');
    final events = <String>[];
    String? waitedFor;

    final jobA = a.exclusive(() async {
      await a.load(const _FakeLoad('a'));
      events.add('A uses ${await a.run(const _Work(20))}');
    });
    final jobB = b.exclusive(
      () async {
        events.add('B starts');
        await b.load(const _FakeLoad('b'));
        events.add('B uses ${await b.run(const _Work(1))}');
      },
      onWait: (holder) => waitedFor = holder.label,
    );
    await Future.wait([jobA, jobB]);

    expect(waitedFor, 'A');
    expect(events, ['A uses a', 'B starts', 'B uses b']);
  });

  test('cancelling a waiting job leaves the running one alone', () async {
    final a = worker.client('A');
    final b = worker.client('B');

    final jobA = a.exclusive(() => a.run(const _Work(20)));
    final jobB = b.exclusive(() => b.run(const _Work(1)));
    await Future<void>.delayed(const Duration(milliseconds: 20));
    b.cancel();

    await expectLater(jobB, throwsA(isA<WorkerCancelled>()));
    expect(await jobA, isNull);
  });

  test('cancel only stops the calling client\'s task', () async {
    final a = worker.client('A');
    final b = worker.client('B');

    final runA = a.run(const _Work(10));
    final runB = b.run(const _Work(10));
    await Future<void>.delayed(const Duration(milliseconds: 10));
    b.cancel();

    expect(await runA, isNull);
    await expectLater(runB, throwsA(isA<WorkerCancelled>()));
  });

  test('a cancelled job cannot start more tasks', () async {
    final a = worker.client('A');
    var secondRan = false;

    final job = a.exclusive(() async {
      await a.run(const _Work(1));
      a.cancel();
      await a.run(const _Work(1));
      secondRan = true;
    });

    await expectLater(job, throwsA(isA<WorkerCancelled>()));
    expect(secondRan, isFalse);
  });

  test('dispose lets the running task stop before unloading', () async {
    final run = expectLater(
      worker.run(const _Work(1000)),
      throwsA(isA<WorkerCancelled>()),
    );
    await Future<void>.delayed(const Duration(milliseconds: 20));
    await worker.dispose();
    await run;
  });
}
