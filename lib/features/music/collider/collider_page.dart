import 'dart:async';
import 'dart:math' as math;

import 'package:file_selector/file_selector.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path/path.dart' as p;

import '../../../app/services.dart';
import '../../../core/inference/inference_worker.dart';
import '../engine/mrt_engine.dart';
import '../music_playback_controller.dart';
import 'collider_controller.dart';
import 'collider_load_task.dart';
import 'collider_math.dart';
import 'collider_storage.dart';
import 'collider_surface.dart';
import 'prompt_suggestions.dart';
import 'timing_indicator.dart';

const _audioTypes = XTypeGroup(
  label: 'Audio',
  extensions: [
    'wav',
    'mp3',
    'm4a',
    'flac',
    'ogg',
    'opus',
    'aac',
    'webm',
    'mp4',
  ],
);
const _wavType = XTypeGroup(label: 'WAV', extensions: ['wav']);

const colliderCredits = 'Magenta RealTime by Google DeepMind (CC-BY 4.0)';

class ColliderPage extends StatefulWidget {
  const ColliderPage({super.key});

  @override
  State<ColliderPage> createState() => _ColliderPageState();
}

class _ColliderPageState extends State<ColliderPage> {
  late final MusicPlaybackController music;
  late final ColliderController c;
  late final ColliderModelLocation location;
  late final MrtOptions _options;
  late List<String> missing;
  final _scaffold = GlobalKey<ScaffoldState>();
  StreamSubscription<String>? _notices;
  final _recClock = Stopwatch();
  Timer? _recTimer;

  @override
  void initState() {
    super.initState();
    final s = AppServices.instance;
    location = ColliderModelLocation.resolve();
    _options = location.options();
    missing = location.missing(_options);
    music = MusicPlaybackController(
      paths: location.paths,
      label: 'Collider',
      options: _options,
      loadTaskFactory: () => ColliderLoadTask(
        location.paths,
        _options,
        p.join(s.paths.cache, 'music', 'musiccoca_text.bin'),
        allSuggestions,
      ),
      onEvicted: () => c.onEvicted(),
    );
    c = ColliderController(
      music: music,
      storage: SettingsColliderStorage(s.settings),
      decodeAudio: ffmpegAudioPromptDecoder(s.settings.ffmpegPath),
    );
    _notices = c.notices.listen(_snack);
    if (missing.isEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _load());
    } else {
      // The shell keeps this page alive, so a download finished on the Models
      // page must be noticed here instead of only at the next app start.
      s.models.addListener(_modelsChanged);
    }
  }

  void _modelsChanged() {
    if (!mounted || missing.isEmpty) return;
    final now = location.missing(_options);
    if (now.length == missing.length) return;
    setState(() => missing = now);
    if (now.isEmpty) {
      AppServices.instance.models.removeListener(_modelsChanged);
      _load();
    }
  }

  @override
  void dispose() {
    AppServices.instance.models.removeListener(_modelsChanged);
    _notices?.cancel();
    _recTimer?.cancel();
    c.dispose();
    music.dispose();
    super.dispose();
  }

  void _snack(String m) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(m)));
  }

  Future<void> _load() async {
    try {
      await c.load();
    } catch (_) {
      // music.error is shown in the status banner.
    }
    if (mounted) setState(() {});
  }

  // ---- keyboard -----------------------------------------------------------------

  KeyEventResult _key(FocusNode node, KeyEvent e) {
    if (e is! KeyDownEvent) return KeyEventResult.ignored;
    final ctx = FocusManager.instance.primaryFocus?.context;
    if (ctx != null &&
        (ctx.widget is EditableText ||
            ctx.findAncestorWidgetOfExactType<EditableText>() != null)) {
      return KeyEventResult.ignored;
    }
    final k = e.logicalKey;
    if (k == LogicalKeyboardKey.space) {
      if (music.isLoaded && !music.rendering.value) c.togglePlay();
      return KeyEventResult.handled;
    }
    if ((k == LogicalKeyboardKey.delete || k == LogicalKeyboardKey.backspace) &&
        c.selectedId != null) {
      c.deletePrompt(c.selectedId!);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  // ---- actions --------------------------------------------------------------------

  Future<void> _uploadAudio() async {
    final f = await openFile(acceptedTypeGroups: const [_audioTypes]);
    if (f != null) await c.addAudioPrompt(f.path);
  }

  String _stamp() {
    final n = DateTime.now();
    String two(int v) => v.toString().padLeft(2, '0');
    return '${n.year}${two(n.month)}${two(n.day)}-${two(n.hour)}${two(n.minute)}${two(n.second)}';
  }

  Future<void> _toggleRecord() async {
    if (music.recording.value) {
      _recTimer?.cancel();
      _recClock.stop();
      final r = await c.stopRecording();
      if (r != null) {
        _snack(
          r.error != null
              ? 'Recording failed: ${r.error}'
              : 'Saved ${p.basename(r.path ?? '')} '
                    '(${(r.frames / mrtSampleRate).toStringAsFixed(1)} s)',
        );
      }
      return;
    }
    final loc = await getSaveLocation(
      suggestedName: 'collider-${_stamp()}.wav',
      acceptedTypeGroups: const [_wavType],
    );
    if (loc == null) return;
    try {
      await c.startRecording(loc.path);
      _recClock
        ..reset()
        ..start();
      _recTimer = Timer.periodic(
        const Duration(seconds: 1),
        (_) => mounted ? setState(() {}) : null,
      );
    } catch (e) {
      _snack('Could not start recording: $e');
    }
  }

  Future<void> _render() async {
    final msg = await showDialog<String>(
      context: context,
      barrierDismissible: false,
      builder: (_) =>
          _RenderDialog(c: c, suggested: 'collider-${_stamp()}.wav'),
    );
    if (msg != null) _snack(msg);
  }

  // ---- build ------------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    return Focus(
      autofocus: true,
      onKeyEvent: _key,
      child: Scaffold(
        key: _scaffold,
        endDrawer: _SettingsDrawer(c: c),
        body: ListenableBuilder(
          listenable: Listenable.merge([
            c,
            music.state,
            music.recording,
            music.rendering,
          ]),
          builder: (context, _) => Column(
            children: [
              _topBar(context),
              _status(context),
              Expanded(child: ColliderSurface(controller: c)),
              _bottomBar(context),
            ],
          ),
        ),
      ),
    );
  }

  Widget _topBar(BuildContext context) {
    final theme = Theme.of(context);
    final st = music.state.value;
    final ready = music.isLoaded && !music.rendering.value;
    final playing = st == MusicSessionState.playing;
    final s = c.settings;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 6),
      child: Wrap(
        spacing: 12,
        runSpacing: 6,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          Icon(Icons.bubble_chart, color: theme.colorScheme.primary),
          Text('Collider', style: theme.textTheme.titleLarge),
          FilledButton.icon(
            onPressed: ready ? c.togglePlay : null,
            icon: Icon(playing ? Icons.pause : Icons.play_arrow),
            label: Text(playing ? 'Pause' : 'Play'),
          ),
          IconButton(
            tooltip: 'Reset model',
            onPressed: ready ? c.reset : null,
            icon: const Icon(Icons.restart_alt),
          ),
          SizedBox(
            width: 220,
            child: Row(
              children: [
                const Icon(Icons.volume_up, size: 20),
                Expanded(
                  child: Slider(
                    min: -60,
                    max: 0,
                    value: s.volumeDb,
                    onChanged: (v) => c.updateSettings(s.copyWith(volumeDb: v)),
                  ),
                ),
                SizedBox(
                  width: 52,
                  child: Text(
                    s.volumeDb <= -60 ? '−∞ dB' : '${s.volumeDb.round()} dB',
                    style: theme.textTheme.labelMedium,
                  ),
                ),
              ],
            ),
          ),
          if (music.recording.value)
            OutlinedButton.icon(
              onPressed: _toggleRecord,
              style: OutlinedButton.styleFrom(
                foregroundColor: theme.colorScheme.error,
              ),
              icon: const Icon(Icons.stop_circle_outlined),
              label: Text('REC ${_fmt(_recClock.elapsed)}'),
            )
          else
            OutlinedButton.icon(
              onPressed: ready && music.audio != null ? _toggleRecord : null,
              icon: const Icon(Icons.fiber_manual_record, color: Colors.red),
              label: const Text('Record'),
            ),
          OutlinedButton.icon(
            onPressed: ready && !music.recording.value ? _render : null,
            icon: const Icon(Icons.movie_creation_outlined),
            label: const Text('Render…'),
          ),
          IconButton(
            tooltip: 'Settings',
            onPressed: () => _scaffold.currentState?.openEndDrawer(),
            icon: const Icon(Icons.settings_outlined),
          ),
        ],
      ),
    );
  }

  String _fmt(Duration d) =>
      '${d.inMinutes}:${(d.inSeconds % 60).toString().padLeft(2, '0')}';

  Widget _status(BuildContext context) {
    final theme = Theme.of(context);
    final st = music.state.value;
    Widget card(Widget child) => Card(
      elevation: 0,
      color: theme.colorScheme.secondaryContainer,
      margin: const EdgeInsets.fromLTRB(16, 0, 16, 8),
      child: Padding(padding: const EdgeInsets.all(12), child: child),
    );
    if (missing.isNotEmpty && st == MusicSessionState.unloaded) {
      return card(
        Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Magenta RealTime model files are missing',
              style: theme.textTheme.titleSmall,
            ),
            const SizedBox(height: 4),
            for (final f in missing)
              SelectableText(f, style: theme.textTheme.bodySmall),
            const SizedBox(height: 6),
            Text(
              'Download "Magenta RealTime 2 small" from the Models page.',
              style: theme.textTheme.bodySmall,
            ),
          ],
        ),
      );
    }
    if (st == MusicSessionState.loading) {
      return card(
        const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Loading the model…'),
            SizedBox(height: 6),
            LinearProgressIndicator(),
          ],
        ),
      );
    }
    if (st == MusicSessionState.error) {
      return card(
        Row(
          children: [
            Expanded(child: Text(music.error ?? 'Error')),
            TextButton(onPressed: _load, child: const Text('Retry')),
          ],
        ),
      );
    }
    if (st == MusicSessionState.unloaded && missing.isEmpty) {
      return card(
        Row(
          children: [
            Expanded(
              child: Text(
                c.evicted
                    ? 'Another use case is using the model.'
                    : 'The model is not loaded.',
              ),
            ),
            FilledButton(onPressed: _load, child: const Text('Load model')),
          ],
        ),
      );
    }
    if (music.rendering.value) {
      return card(const Text('Rendering… live playback is paused.'));
    }
    return const SizedBox.shrink();
  }

  Widget _bottomBar(BuildContext context) {
    final theme = Theme.of(context);
    final s = c.settings;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 6, 16, 10),
      child: Wrap(
        spacing: 12,
        runSpacing: 6,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          TimingIndicator(
            metrics: music.metrics,
            bufferSize: s.bufferSize,
            onBufferChanged: (v) => c.updateSettings(s.copyWith(bufferSize: v)),
          ),
          if (c.hasThrown)
            SizedBox(
              width: 200,
              child: Row(
                children: [
                  const Icon(Icons.speed, size: 20),
                  Expanded(
                    child: Slider(
                      value: s.sliderPos,
                      onChanged: (v) =>
                          c.updateSettings(s.copyWith(sliderPos: v)),
                    ),
                  ),
                ],
              ),
            ),
          FilterChip(
            label: const Text('Collisions'),
            selected: s.collisions,
            onSelected: (v) => c.updateSettings(s.copyWith(collisions: v)),
          ),
          OutlinedButton.icon(
            onPressed: c.atPromptLimit ? null : _uploadAudio,
            icon: const Icon(Icons.audio_file_outlined),
            label: const Text('Upload audio prompt'),
          ),
          IconButton.filled(
            tooltip: 'Add prompt',
            onPressed: c.addPromptRandom,
            icon: const Icon(Icons.add),
          ),
          if (c.showLimitHint)
            Text(
              '$maxPrompts prompts is the maximum',
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
              ),
            ),
        ],
      ),
    );
  }
}

class _SettingsDrawer extends StatefulWidget {
  const _SettingsDrawer({required this.c});
  final ColliderController c;

  @override
  State<_SettingsDrawer> createState() => _SettingsDrawerState();
}

class _SettingsDrawerState extends State<_SettingsDrawer> {
  late final _seed = TextEditingController(text: '${widget.c.settings.seed}');
  final _seedFocus = FocusNode();

  @override
  void initState() {
    super.initState();
    _seedFocus.addListener(() {
      if (!_seedFocus.hasFocus) _commitSeed();
    });
  }

  @override
  void dispose() {
    _seed.dispose();
    _seedFocus.dispose();
    super.dispose();
  }

  void _commitSeed() {
    final v = int.tryParse(_seed.text.trim());
    final c = widget.c;
    if (v == null || v < 0 || v > 0xFFFFFFFF) {
      _seed.text = '${c.settings.seed}';
      return;
    }
    c.updateSettings(c.settings.copyWith(seed: v));
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final c = widget.c;
    return Drawer(
      width: 360,
      child: SafeArea(
        child: ListenableBuilder(
          listenable: c,
          builder: (context, _) {
            final s = c.settings;
            return Column(
              children: [
                Expanded(
                  child: ListView(
                    padding: const EdgeInsets.all(20),
                    children: [
                      Text('Settings', style: theme.textTheme.titleLarge),
                      const SizedBox(height: 16),
                      Text('Temperature  ${s.temperature.toStringAsFixed(2)}'),
                      Slider(
                        min: 0,
                        max: 3,
                        divisions: 300,
                        value: s.temperature,
                        onChanged: (v) => c.updateSettings(
                          s.copyWith(temperature: (v * 100).round() / 100),
                        ),
                      ),
                      Text('Top-K  ${s.topK}'),
                      Slider(
                        min: 1,
                        max: 1024,
                        divisions: 1023,
                        value: s.topK.toDouble(),
                        onChanged: (v) =>
                            c.updateSettings(s.copyWith(topK: v.round())),
                      ),
                      SwitchListTile(
                        contentPadding: EdgeInsets.zero,
                        title: const Text('No drums'),
                        value: s.drumless,
                        onChanged: (v) =>
                            c.updateSettings(s.copyWith(drumless: v)),
                      ),
                      const SizedBox(height: 8),
                      TextField(
                        controller: _seed,
                        focusNode: _seedFocus,
                        keyboardType: TextInputType.number,
                        inputFormatters: [
                          FilteringTextInputFormatter.digitsOnly,
                          LengthLimitingTextInputFormatter(10),
                        ],
                        onSubmitted: (_) => _commitSeed(),
                        decoration: InputDecoration(
                          labelText: 'Seed',
                          helperText:
                              'Same prompts and seed give the same music '
                              'after a reset.',
                          suffixIcon: IconButton(
                            tooltip: 'Random seed',
                            icon: const Icon(Icons.casino_outlined),
                            onPressed: () {
                              final v = math.Random().nextInt(1 << 31);
                              _seed.text = '$v';
                              c.updateSettings(s.copyWith(seed: v));
                            },
                          ),
                        ),
                      ),
                      const SizedBox(height: 16),
                      Align(
                        alignment: Alignment.centerLeft,
                        child: OutlinedButton(
                          onPressed: () {
                            c.restoreDefaults();
                            _seed.text = '${c.settings.seed}';
                          },
                          child: const Text('Restore defaults'),
                        ),
                      ),
                    ],
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    colliderCredits,
                    style: theme.textTheme.bodySmall,
                    textAlign: TextAlign.center,
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

class _RenderDialog extends StatefulWidget {
  const _RenderDialog({required this.c, required this.suggested});
  final ColliderController c;
  final String suggested;

  @override
  State<_RenderDialog> createState() => _RenderDialogState();
}

class _RenderDialogState extends State<_RenderDialog> {
  final _seconds = TextEditingController(text: '30');
  final _path = TextEditingController();
  var _running = false;
  var _done = 0, _total = 1;
  String? _error;

  @override
  void dispose() {
    _seconds.dispose();
    _path.dispose();
    super.dispose();
  }

  Future<void> _browse() async {
    final loc = await getSaveLocation(
      suggestedName: widget.suggested,
      acceptedTypeGroups: const [_wavType],
    );
    if (loc != null) setState(() => _path.text = loc.path);
  }

  Future<void> _start() async {
    final secs = double.tryParse(_seconds.text.trim());
    if (secs == null || secs < 1 || secs > 3600) {
      setState(() => _error = 'Duration must be 1 to 3600 seconds');
      return;
    }
    if (_path.text.trim().isEmpty) {
      setState(() => _error = 'Choose an output file');
      return;
    }
    setState(() {
      _running = true;
      _error = null;
    });
    try {
      final st = await widget.c.renderToWav(
        _path.text.trim(),
        secs,
        onProgress: (d, t) {
          if (mounted) {
            setState(() {
              _done = d;
              _total = t;
            });
          }
        },
      );
      if (mounted) {
        Navigator.pop(
          context,
          'Rendered ${secs.round()} s to ${p.basename(_path.text)} in '
          '${(st.wallMs / 1000).toStringAsFixed(1)} s '
          '(${st.realtimeFactor.toStringAsFixed(2)}x real time)',
        );
      }
    } on WorkerCancelled {
      if (mounted) Navigator.pop(context, 'Render cancelled');
    } catch (e) {
      if (mounted) {
        setState(() {
          _running = false;
          _error = '$e';
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Render to WAV'),
      content: SizedBox(
        width: 420,
        child: _running
            ? Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Rendering from the current prompts, settings and seed. '
                    'Live playback is paused.',
                  ),
                  const SizedBox(height: 12),
                  LinearProgressIndicator(value: _done / _total),
                ],
              )
            : Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  TextField(
                    controller: _seconds,
                    keyboardType: TextInputType.number,
                    decoration: const InputDecoration(
                      labelText: 'Duration (seconds)',
                    ),
                  ),
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: _path,
                          decoration: const InputDecoration(
                            labelText: 'Output file (.wav)',
                          ),
                        ),
                      ),
                      IconButton(
                        onPressed: _browse,
                        icon: const Icon(Icons.folder_open),
                      ),
                    ],
                  ),
                  if (_error != null)
                    Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: Text(
                        _error!,
                        style: TextStyle(
                          color: Theme.of(context).colorScheme.error,
                        ),
                      ),
                    ),
                ],
              ),
      ),
      actions: [
        if (_running)
          TextButton(
            onPressed: widget.c.cancelRender,
            child: const Text('Cancel'),
          )
        else ...[
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Close'),
          ),
          FilledButton(onPressed: _start, child: const Text('Render')),
        ],
      ],
    );
  }
}
