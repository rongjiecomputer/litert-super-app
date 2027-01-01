import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:path/path.dart' as p;

import '../../../core/inference/inference_options.dart';
import '../../../core/inference/inference_worker.dart';
import '../../../core/litert/compiled_graph.dart';
import '../musiccoca/musiccoca.dart';
import 'conditioning.dart';
import 'sampler.dart';

/// One frame is 40 ms of 48 kHz stereo.
const mrtFrameSamples = 1920;
const mrtSampleRate = 48000;

/// How a frame's 12 RVQ codes are produced.
enum MrtGeneratorMode {
  /// temporal graph, then the depth graph 12 times with host sampling.
  split,

  /// temporal graph, then one `depth_frame` graph (12 levels and sampling
  /// inside, fed host Gumbel noise).
  depthFrame,

  /// One graph per frame with sampling inside (needs host Gumbel noise).
  fused,
}

/// Weight format of the generator graphs; the decoder is always fp32.
enum MrtPrecision {
  fp32(''),

  /// Dynamic-range int8 (`*_dyn8.tflite`): about 4x smaller, runs fully on
  /// WebGPU.
  dyn8('_dyn8');

  const MrtPrecision(this.suffix);
  final String suffix;

  String file(String name) =>
      suffix.isEmpty ? name : name.replaceFirst('.tflite', '$suffix.tflite');
}

/// Files of one converted model; names are the export defaults.
class MrtModelPaths {
  const MrtModelPaths({
    required this.dir,
    required this.musicCocaDir,
    this.temporal = 'mrt2_small_temporal_b1.tflite',
    this.depth = 'mrt2_small_depth_b1.tflite',
    this.depthFrame = 'mrt2_small_depth_frame_b1.tflite',
    this.fused = 'mrt2_small_fused_b1.tflite',
    this.decoder = 'spectrostream_decoder_step_v3.tflite',
  });

  final String dir, musicCocaDir;
  final String temporal, depth, depthFrame, fused, decoder;

  /// Final install location of the converted models.
  static String get defaultDir {
    final home =
        Platform.environment['USERPROFILE'] ?? Platform.environment['HOME']!;
    return p.join(home, '.litert-lm', 'models', 'mrt2-small');
  }

  factory MrtModelPaths.installed() => MrtModelPaths(
    dir: defaultDir,
    musicCocaDir: p.join(defaultDir, 'musiccoca'),
  );
}

/// Where each graph runs and which graph arrangement is used. Defaults are the
/// fastest set measured on a 3 GB GTX 1050 (WebGPU): the fused frame graph in
/// dynamic-range int8 and the decoder on the GPU, about 32 ms/frame
/// (`depth_frame` about 34, split fp32 about 111).
class MrtOptions {
  const MrtOptions({
    this.mode = MrtGeneratorMode.fused,
    this.temporal = AcceleratorKind.gpu,
    this.depth = AcceleratorKind.cpu,
    this.depthFrame = AcceleratorKind.gpu,
    this.fused = AcceleratorKind.gpu,
    this.decoder = AcceleratorKind.gpu,
    this.precision = MrtPrecision.dyn8,
    this.fp16 = false,
    this.cpuThreads = 8,
    // GPU puts only MusicCoca.defaultGpuGraphs (text and music encoders) on
    // the GPU: a CPU text encode (~700 ms) outlasts even the 8192-frame ring.
    this.musicCoca = const InferenceOptions(accelerator: AcceleratorKind.gpu),
  });

  final MrtGeneratorMode mode;
  final AcceleratorKind temporal, depth, depthFrame, fused, decoder;
  final MrtPrecision precision;
  final bool fp16;
  final int cpuThreads;
  final InferenceOptions musicCoca;

  MrtOptions copyWith({
    MrtGeneratorMode? mode,
    AcceleratorKind? temporal,
    AcceleratorKind? depth,
    AcceleratorKind? depthFrame,
    AcceleratorKind? fused,
    AcceleratorKind? decoder,
    MrtPrecision? precision,
  }) => MrtOptions(
    mode: mode ?? this.mode,
    temporal: temporal ?? this.temporal,
    depth: depth ?? this.depth,
    depthFrame: depthFrame ?? this.depthFrame,
    fused: fused ?? this.fused,
    decoder: decoder ?? this.decoder,
    precision: precision ?? this.precision,
    fp16: fp16,
    cpuThreads: cpuThreads,
    musicCoca: musicCoca,
  );

  String get summary => switch (mode) {
    MrtGeneratorMode.split =>
      'split ${precision.name} temporal ${temporal.label} / '
          'depth ${depth.label} / decoder ${decoder.label}',
    MrtGeneratorMode.depthFrame =>
      'depth_frame ${precision.name} temporal ${temporal.label} / '
          'depth_frame ${depthFrame.label} / decoder ${decoder.label}',
    MrtGeneratorMode.fused =>
      'fused ${precision.name} ${fused.label} / decoder ${decoder.label}',
  };
}

/// Wall time of the last generated frame by stage.
class MrtFrameTiming {
  double temporalMs = 0, depthMs = 0, sampleMs = 0, decoderMs = 0, totalMs = 0;
}

/// Magenta RealTime 2 generation: conditioning, generator graphs, sampling
/// and the SpectroStream decoder, plus the resident MusicCoCa for prompts.
/// Lives in the inference worker isolate; one copy of every graph.
///
/// Call [generateFrame] once per 40 ms of audio. The decoder emits each code
/// frame's audio one call late, so the first call after [reset] returns
/// null.
class MrtEngine implements WorkerEngine {
  MrtEngine._(this.options, this.musicCoca, this._generator, this._decoder);

  final MrtOptions options;
  final MusicCoca musicCoca;
  final _Generator _generator;
  final _Decoder _decoder;

  MrtSettings settings = const MrtSettings();
  final NoteTracker notes = NoteTracker();

  /// Raw MusicCoCa tokens (0..1023) of the current style.
  Int32List styleTokens = Int32List.fromList(_defaultStyle);

  /// Piano; same default as the reference engine before the first prompt.
  static const _defaultStyle = [
    325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782, //
  ];

  var _seed = 0;
  late SeededRng _rng = SeededRng(_seed);
  final _cond = Int32List(mrtCondLength);
  final _gumbel = Float32List(mrtLevels * mrtCodebook);
  final _scratch = Float32List(mrtCodebook);
  var _discardNext = true;
  var frames = 0;

  /// Codes (0..1023 per level) of the last generated frame.
  final lastCodes = Int32List(mrtLevels);
  final timing = MrtFrameTiming();

  int get seed => _seed;

  /// Restarts the noise stream from [value]; takes effect immediately.
  set seed(int value) {
    _seed = value;
    _rng = SeededRng(value);
  }

  static MrtEngine load(
    MrtModelPaths paths,
    MrtOptions options, {
    MusicCoca? musicCoca,
  }) {
    _Generator? gen;
    _Decoder? dec;
    MusicCoca? mc = musicCoca;
    try {
      gen = switch (options.mode) {
        MrtGeneratorMode.split => _SplitGenerator.open(paths, options),
        MrtGeneratorMode.depthFrame => _DepthFrameGenerator.open(
          paths,
          options,
        ),
        MrtGeneratorMode.fused => _FusedGenerator.open(paths, options),
      };
      dec = _Decoder.open(paths, options);
      mc ??= MusicCoca.load(paths.musicCocaDir, options.musicCoca);
      return MrtEngine._(options, mc, gen, dec);
    } catch (_) {
      gen?.close();
      dec?.close();
      if (musicCoca == null) mc?.close();
      CompiledGraph.releaseEnvironment();
      rethrow;
    }
  }

  /// Where each graph runs, e.g. `temporal: GPU (WebGPU) 600/602`.
  Map<String, String> get accelerators => {
    ..._generator.accelerators,
    'decoder': _decoder.accelerator,
  };

  /// Encodes [slots] with MusicCoCa and makes them the current style.
  MusicCocaResult setPrompts(
    List<PromptSlot> slots, {
    void Function(int slot, PromptStatus status)? onStatus,
  }) {
    final r = musicCoca.resolve(slots, onStatus: onStatus);
    styleTokens = r.tokens;
    return r;
  }

  /// Clears all generation state: history, decoder, notes and the noise
  /// stream (restarted from [seed], so a reset replays the same music).
  void reset() {
    _generator.reset();
    _decoder.reset();
    notes.clear();
    _rng = SeededRng(_seed);
    _discardNext = true;
    frames = 0;
  }

  /// Runs two frames so lazy allocation and shader compilation happen now,
  /// then resets.
  void warmUp() {
    generateFrame();
    generateFrame();
    reset();
  }

  /// Makes [raw] (12 codes, 0..1023) the previous frame of the next
  /// [generateFrame] instead of what was sampled: for measuring a graph
  /// variant against reference codes without the two drifting apart.
  void forceCodes(Int32List raw) => _generator.forcePrevious(raw);

  /// Split mode only: calls [onLogits] with each level's 1024 depth logits
  /// (before sampling) and, when [frame] is given, uses its 12 raw codes as
  /// the in-frame prefix instead of the sampled ones. For comparing graph
  /// variants on identical inputs.
  void probeLogits({
    void Function(int level, Float32List logits)? onLogits,
    Int32List? frame,
  }) => _generator.probe(onLogits, frame);

  /// Generates the next frame. Returns 2 x 1920 floats, planar (left, then
  /// right), clipped to [-1, 1]; null for the decoder's latency frame.
  Float32List? generateFrame() {
    final total = Stopwatch()..start();
    populateCondition(
      _cond,
      musicCoca: styleTokens,
      evaluate: notes.evaluateAndUpdate,
      settings: settings,
    );
    _rng.fillGumbel(_gumbel);
    final s = settings;
    final cfg = [s.cfgStyle, s.cfgNotes, s.cfgDrums];
    _generator.generate(
      _cond,
      cfg,
      _gumbel,
      s.temperature,
      s.topK,
      _scratch,
      lastCodes,
      timing,
    );
    final sw = Stopwatch()..start();
    final audio = _decoder.decode(lastCodes);
    timing.decoderMs = sw.elapsedMicroseconds / 1000;
    timing.totalMs = total.elapsedMicroseconds / 1000;
    frames++;
    if (_discardNext) {
      _discardNext = false;
      return null;
    }
    return audio;
  }

  @override
  void close() {
    _generator.close();
    _decoder.close();
    musicCoca.close();
    CompiledGraph.releaseEnvironment();
  }
}

GraphConfig _config(MrtOptions o, AcceleratorKind kind) => GraphConfig(
  gpu: kind == AcceleratorKind.gpu,
  fp16: o.fp16 && kind == AcceleratorKind.gpu,
  cpuThreads: o.cpuThreads,
);

/// Pairs (output, input) that carry state between invokes. Pairs whose two
/// sides got different memory kinds (small tensors can be host memory on one
/// side only) cannot swap buffers and are returned for host copying.
List<(String, String)> _bindOnDevice(
  GraphSignature sig,
  List<(String, String)> pairs,
) {
  final linked = [
    for (final (o, i) in pairs)
      if (sig.output(o).isStaged == sig.input(i).isStaged) (o, i),
  ];
  if (linked.isNotEmpty) sig.bindState(linked);
  return [
    for (final pr in pairs)
      if (!linked.contains(pr)) pr,
  ];
}

void _copyThroughHost(GraphSignature sig, List<(String, String)> pairs) {
  for (final (o, i) in pairs) {
    sig.input(i).setTo(sig.output(o).asFloat32View());
  }
}

const _temporalState = [
  ('output_1', 'args_3'),
  ('output_2', 'args_4'),
  ('output_3', 'args_5'),
  ('output_4', 'args_6'),
];

/// Writes the temporal-graph inputs shared by the split and fused graphs.
void _writeFrameInputs(
  GraphSignature sig,
  Int32List cond,
  List<double> cfg,
  Int32List prev,
) {
  sig.input('args_0').asInt32View().setAll(0, cond);
  final c = sig.input('args_1').asFloat32View();
  for (var i = 0; i < 3; i++) {
    c[i] = cfg[i];
  }
  sig.input('args_2').asInt32View().setAll(0, prev);
}

const _window = 41;
const _maskNeg = -30000.0;

/// Passes the additive attention mask for the history window: slot j is live
/// once `seen` past frames cover it. Built on the host because WebGPU runs
/// the scalar compare/clamp ops on the CPU.
void _writeHistory(GraphSignature sig, int seen) {
  final t = sig.input('args_7').asFloat32View();
  final live = seen < _window ? seen : _window;
  for (var j = 0; j < t.length; j++) {
    t[j] = j >= _window - live ? 0.0 : _maskNeg;
  }
}

abstract class _Generator {
  Map<String, String> get accelerators;

  /// Writes the 12 raw codes of the next frame to [codes].
  void generate(
    Int32List cond,
    List<double> cfg,
    Float32List gumbel,
    double temperature,
    int topK,
    Float32List scratch,
    Int32List codes,
    MrtFrameTiming timing,
  );

  void reset();

  /// Replaces the codes fed back as the previous frame (teacher forcing).
  void forcePrevious(Int32List raw);

  void probe(void Function(int, Float32List)? onLogits, Int32List? frame);

  void close();
}

/// Reset only has to restart the valid-history count: every K/V slot older
/// than the frames seen is masked in-graph (additive -30000 before the
/// softmax), so stale cache contents, including ones living on the device
/// where the host cannot reach them, contribute exactly zero.
///
/// Common to the split and depth_frame modes; the fused graph embeds the same
/// inputs and state.
class _Temporal {
  _Temporal._(this.graph, this.sig, this._manual);

  final CompiledGraph graph;
  final GraphSignature sig;
  final List<(String, String)> _manual;
  final prev = Int32List(mrtLevels);
  var _seen = 0;

  static _Temporal open(String path, GraphConfig config) {
    final g = CompiledGraph.open(path, config);
    try {
      final s = g.signature();
      return _Temporal._(g, s, _bindOnDevice(s, _temporalState));
    } catch (_) {
      g.close();
      rethrow;
    }
  }

  /// Runs one temporal step and returns the 1024-wide depth context.
  Float32List step(Int32List cond, List<double> cfg) {
    _writeFrameInputs(sig, cond, cfg, prev);
    _writeHistory(sig, _seen++);
    sig.invoke();
    _copyThroughHost(sig, _manual);
    return sig.output('output_0').asFloat32View();
  }

  void reset() {
    prev.fillRange(0, mrtLevels, 0);
    _seen = 0;
  }

  void force(Int32List raw) {
    for (var l = 0; l < mrtLevels; l++) {
      prev[l] = raw[l] + mrtCodeOffset + l * mrtCodebook;
    }
  }
}

class _SplitGenerator implements _Generator {
  _SplitGenerator._(this._t, this._dg, this._d) {
    _dManual = _bindOnDevice(_d, [
      ('output_1', 'args_4'),
      ('output_2', 'args_5'),
    ]);
  }

  final _Temporal _t;
  final CompiledGraph _dg;
  final GraphSignature _d;
  late final List<(String, String)> _dManual;
  void Function(int, Float32List)? _onLogits;
  Int32List? _frameOverride;

  @override
  void probe(void Function(int, Float32List)? onLogits, Int32List? frame) {
    _onLogits = onLogits;
    _frameOverride = frame;
  }

  static _SplitGenerator open(MrtModelPaths paths, MrtOptions o) {
    _Temporal? t;
    CompiledGraph? dg;
    try {
      t = _Temporal.open(
        p.join(paths.dir, o.precision.file(paths.temporal)),
        _config(o, o.temporal),
      );
      dg = CompiledGraph.open(
        p.join(paths.dir, o.precision.file(paths.depth)),
        _config(o, o.depth),
      );
      return _SplitGenerator._(t, dg, dg.signature());
    } catch (_) {
      t?.graph.close();
      dg?.close();
      rethrow;
    }
  }

  @override
  Map<String, String> get accelerators => {
    'temporal': _t.graph.acceleratorLabel,
    'depth': _dg.acceleratorLabel,
  };

  @override
  void generate(
    Int32List cond,
    List<double> cfg,
    Float32List gumbel,
    double temperature,
    int topK,
    Float32List scratch,
    Int32List codes,
    MrtFrameTiming timing,
  ) {
    var sw = Stopwatch()..start();
    final context = _t.step(cond, cfg);
    timing.temporalMs = sw.elapsedMicroseconds / 1000;

    var depthUs = 0, sampleUs = 0;
    _d.input('args_0').asFloat32View().setAll(0, context);
    final prevCode = _d.input('args_1').asInt32View();
    final onehot = _d.input('args_2').asFloat32View();
    final causal = _d.input('args_3').asFloat32View();
    final logits = _d.output('output_0').asFloat32View();
    var last = 0;
    for (var l = 0; l < mrtLevels; l++) {
      sw = Stopwatch()..start();
      prevCode[0] = last;
      for (var j = 0; j < mrtLevels; j++) {
        onehot[j] = j == l ? 1.0 : 0.0;
        causal[j] = j <= l ? 0.0 : _maskNeg;
      }
      _d.invoke();
      _copyThroughHost(_d, _dManual);
      depthUs += sw.elapsedMicroseconds;
      sw = Stopwatch()..start();
      final sampled = sampleLevel(
        logits,
        gumbel,
        l * mrtCodebook,
        temperature,
        topK,
        scratch,
      );
      sampleUs += sw.elapsedMicroseconds;
      _onLogits?.call(l, logits);
      final idx = _frameOverride?[l] ?? sampled;
      codes[l] = idx;
      last = idx + mrtCodeOffset + l * mrtCodebook;
      _t.prev[l] = last;
    }
    timing.depthMs = depthUs / 1000;
    timing.sampleMs = sampleUs / 1000;
  }

  @override
  void reset() => _t.reset();

  @override
  void forcePrevious(Int32List raw) => _t.force(raw);

  @override
  void close() {
    _t.graph.close();
    _dg.close();
  }
}

/// Temporal graph plus one graph for all 12 depth levels and the sampling
/// (top-k and Gumbel-max inside, fed host noise).
class _DepthFrameGenerator implements _Generator {
  _DepthFrameGenerator._(this._t, this._dg, this._d);

  final _Temporal _t;
  final CompiledGraph _dg;
  final GraphSignature _d;

  static _DepthFrameGenerator open(MrtModelPaths paths, MrtOptions o) {
    _Temporal? t;
    CompiledGraph? dg;
    try {
      t = _Temporal.open(
        p.join(paths.dir, o.precision.file(paths.temporal)),
        _config(o, o.temporal),
      );
      dg = CompiledGraph.open(
        p.join(paths.dir, o.precision.file(paths.depthFrame)),
        _config(o, o.depthFrame),
      );
      return _DepthFrameGenerator._(t, dg, dg.signature());
    } catch (_) {
      t?.graph.close();
      dg?.close();
      rethrow;
    }
  }

  @override
  Map<String, String> get accelerators => {
    'temporal': _t.graph.acceleratorLabel,
    'depth_frame': _dg.acceleratorLabel,
  };

  @override
  void generate(
    Int32List cond,
    List<double> cfg,
    Float32List gumbel,
    double temperature,
    int topK,
    Float32List scratch,
    Int32List codes,
    MrtFrameTiming timing,
  ) {
    var sw = Stopwatch()..start();
    final context = _t.step(cond, cfg);
    timing.temporalMs = sw.elapsedMicroseconds / 1000;
    sw = Stopwatch()..start();
    _d.input('args_0').asFloat32View().setAll(0, context);
    final c = _d.input('args_1').asFloat32View();
    for (var i = 0; i < 3; i++) {
      c[i] = cfg[i];
    }
    _d.input('args_2').asFloat32View().setAll(0, gumbel);
    _d.input('args_3').asFloat32View()[0] = temperature;
    _d.input('args_4').asFloat32View()[0] = topK.toDouble();
    _d.invoke();
    final out = _d.output('output_0').asInt32View();
    for (var l = 0; l < mrtLevels; l++) {
      codes[l] = out[l];
      _t.prev[l] = out[l] + mrtCodeOffset + l * mrtCodebook;
    }
    timing
      ..depthMs = sw.elapsedMicroseconds / 1000
      ..sampleMs = 0;
  }

  @override
  void reset() => _t.reset();

  @override
  void probe(void Function(int, Float32List)? onLogits, Int32List? frame) {
    if (onLogits != null || frame != null) {
      throw UnsupportedError('logit probing needs split mode');
    }
  }

  @override
  void forcePrevious(Int32List raw) => _t.force(raw);

  @override
  void close() {
    _t.graph.close();
    _dg.close();
  }
}

class _FusedGenerator implements _Generator {
  _FusedGenerator._(this._g, this._s, this._manual);

  final CompiledGraph _g;
  final GraphSignature _s;
  final List<(String, String)> _manual;
  final _prev = Int32List(mrtLevels);
  var _seen = 0;

  static _FusedGenerator open(MrtModelPaths paths, MrtOptions o) {
    final g = CompiledGraph.open(
      p.join(paths.dir, o.precision.file(paths.fused)),
      _config(o, o.fused),
    );
    try {
      final s = g.signature();
      return _FusedGenerator._(g, s, _bindOnDevice(s, _temporalState));
    } catch (_) {
      g.close();
      rethrow;
    }
  }

  @override
  Map<String, String> get accelerators => {'fused': _g.acceleratorLabel};

  @override
  void generate(
    Int32List cond,
    List<double> cfg,
    Float32List gumbel,
    double temperature,
    int topK,
    Float32List scratch,
    Int32List codes,
    MrtFrameTiming timing,
  ) {
    final sw = Stopwatch()..start();
    _writeFrameInputs(_s, cond, cfg, _prev);
    _writeHistory(_s, _seen++);
    _s.input('args_8').asFloat32View().setAll(0, gumbel);
    _s.input('args_9').asFloat32View()[0] = temperature;
    _s.input('args_10').asFloat32View()[0] = topK.toDouble();
    _s.invoke();
    _copyThroughHost(_s, _manual);
    final out = _s.output('output_0').asInt32View();
    for (var l = 0; l < mrtLevels; l++) {
      _prev[l] = out[l];
      codes[l] = out[l] - mrtCodeOffset - l * mrtCodebook;
    }
    timing
      ..temporalMs = sw.elapsedMicroseconds / 1000
      ..depthMs = 0
      ..sampleMs = 0;
  }

  @override
  void reset() {
    _prev.fillRange(0, mrtLevels, 0);
    _seen = 0;
  }

  @override
  void probe(void Function(int, Float32List)? onLogits, Int32List? frame) {
    if (onLogits != null || frame != null) {
      throw UnsupportedError('logit probing needs split mode');
    }
  }

  @override
  void forcePrevious(Int32List raw) {
    for (var l = 0; l < mrtLevels; l++) {
      _prev[l] = raw[l] + mrtCodeOffset + l * mrtCodebook;
    }
  }

  @override
  void close() => _g.close();
}

/// SpectroStream decoder step. State pairs whose two sides share a memory
/// kind stay on the device ([bindState] swaps buffers); the rest go through
/// the host. A reset needs real zeros (the convolution states are not
/// masked), which [GraphSignature.zeroInputs] re-uploads.
class _Decoder {
  _Decoder._(this._g, this._s) {
    final pairs = [
      for (var i = 0; i < _stateCount; i++)
        ('output_${i + 1}', 'args_${i + 2}'),
    ];
    _inputs = [for (final (_, i) in pairs) i];
    _manual = _bindOnDevice(_s, pairs);
  }

  static const _stateCount = 18;
  final CompiledGraph _g;
  final GraphSignature _s;
  late final List<String> _inputs;
  late final List<(String, String)> _manual;
  var _valid = 0.0;

  static _Decoder open(MrtModelPaths paths, MrtOptions o) {
    final g = CompiledGraph.open(
      p.join(paths.dir, paths.decoder),
      _config(o, o.decoder),
    );
    try {
      return _Decoder._(g, g.signature());
    } catch (_) {
      g.close();
      rethrow;
    }
  }

  String get accelerator => _g.acceleratorLabel;

  void reset() {
    _s.zeroInputs(_inputs);
    _valid = 0;
  }

  /// [codes] are per-level indices 0..1023. Returns a fresh planar buffer.
  Float32List decode(Int32List codes) {
    _s.input('args_0').asInt32View().setAll(0, codes);
    _s.input('args_1').asFloat32View()[0] = _valid;
    _s.invoke();
    _copyThroughHost(_s, _manual);
    _valid = 1;
    return Float32List.fromList(_s.output('output_0').asFloat32View());
  }

  void close() => _g.close();
}

extension MrtTimingStats on List<double> {
  double median() {
    if (isEmpty) return double.nan;
    final s = [...this]..sort();
    return s[math.min(s.length - 1, s.length ~/ 2)];
  }
}
