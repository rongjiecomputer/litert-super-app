import 'dart:async';
import 'dart:math' as math;

import 'package:file_selector/file_selector.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path/path.dart' as p;

import '../../../app/services.dart';
import '../collider/collider_load_task.dart';
import '../collider/collider_storage.dart';
import '../collider/prompt_suggestions.dart';
import '../collider/timing_indicator.dart';
import '../engine/mrt_engine.dart';
import '../music_playback_controller.dart';
import '../music_ui.dart';
import 'jam_controller.dart';
import 'jam_keys.dart';
import 'jam_storage.dart';
import 'jam_widgets.dart';
import 'midi_input.dart';
import 'piano_keyboard.dart';

class JamPage extends StatefulWidget {
  const JamPage({super.key});

  @override
  State<JamPage> createState() => _JamPageState();
}

class _JamPageState extends State<JamPage> with WidgetsBindingObserver {
  late final MusicPlaybackController music;
  late final JamController c;
  late final ColliderModelLocation location;
  late final MrtOptions _options;
  late List<String> missing;
  final _scaffold = GlobalKey<ScaffoldState>();
  final _focus = FocusNode(debugLabel: 'jam');
  final _textFocus = FocusNode(debugLabel: 'jam prompt');
  final _textCtl = TextEditingController();
  StreamSubscription<String>? _notices;
  final _recClock = Stopwatch();
  Timer? _recTimer;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final s = AppServices.instance;
    location = ColliderModelLocation.resolve();
    _options = location.options();
    missing = location.missing(_options);
    music = MusicPlaybackController(
      paths: location.paths,
      label: 'Jam',
      options: _options,
      loadTaskFactory: () => ColliderLoadTask(
        location.paths,
        _options,
        p.join(s.paths.cache, 'music', 'musiccoca_text.bin'),
        // Every preset the rocker can reach, so flipping through them never
        // waits for the text encoder.
        [
          ...promptSuggestions,
          for (final t in instrumentSuggestions) jamPromptText(t, solo: true),
        ],
      ),
      onEvicted: () => c.onEvicted(),
    );
    c = JamController(
      music: music,
      storage: SettingsJamStorage(s.settings),
      decodeAudio: ffmpegAudioPromptDecoder(s.settings.ffmpegPath),
      midi: createMidiInput(),
    );
    _textCtl.text = c.shownText;
    c.addListener(_syncText);
    _textFocus.addListener(() {
      if (!_textFocus.hasFocus) c.submitText();
    });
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
    WidgetsBinding.instance.removeObserver(this);
    AppServices.instance.models.removeListener(_modelsChanged);
    _notices?.cancel();
    _recTimer?.cancel();
    c.removeListener(_syncText);
    c.dispose();
    music.dispose();
    _textCtl.dispose();
    _textFocus.dispose();
    _focus.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // A key-up that happens while another window has focus never arrives.
    if (state != AppLifecycleState.resumed) c.releaseKeys();
  }

  void _syncText() {
    final t = c.shownText;
    if (_textCtl.text != t) {
      _textCtl.value = TextEditingValue(
        text: t,
        selection: TextSelection.collapsed(offset: t.length),
      );
    }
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

  // ---- keyboard -------------------------------------------------------------------

  KeyEventResult _key(FocusNode node, KeyEvent e) {
    // A page the shell keeps alive but hides has its tickers off.
    if (!TickerMode.valuesOf(context).enabled) return KeyEventResult.ignored;
    final k = e.physicalKey;
    // Releases are always honoured: the key may have gone down before the
    // prompt box took the focus.
    if (e is KeyUpEvent) {
      return c.keyUp(k) ? KeyEventResult.handled : KeyEventResult.ignored;
    }
    final ctx = FocusManager.instance.primaryFocus?.context;
    if (ctx != null &&
        (ctx.widget is EditableText ||
            ctx.findAncestorWidgetOfExactType<EditableText>() != null)) {
      return KeyEventResult.ignored;
    }
    final hw = HardwareKeyboard.instance;
    if (hw.isControlPressed || hw.isMetaPressed || hw.isAltPressed) {
      return KeyEventResult.ignored;
    }
    if (e.logicalKey == LogicalKeyboardKey.space) {
      if (e is KeyDownEvent && music.isLoaded && !music.rendering.value) {
        c.togglePlay();
      }
      return KeyEventResult.handled;
    }
    if (e is KeyRepeatEvent) {
      // Held keys must not retrigger notes or hop octaves.
      return c.computerKeyboard &&
              (qwertyKeys.containsKey(k) ||
                  k == PhysicalKeyboardKey.keyZ ||
                  k == PhysicalKeyboardKey.keyX)
          ? KeyEventResult.handled
          : KeyEventResult.ignored;
    }
    return c.keyDown(k) ? KeyEventResult.handled : KeyEventResult.ignored;
  }

  // ---- actions ----------------------------------------------------------------------

  Future<void> _uploadAudio() async {
    final f = await openFile(acceptedTypeGroups: const [audioTypes]);
    if (f != null) await c.loadAudioPrompt(f.path);
  }

  Future<void> _toggleRecord() async {
    if (music.recording.value) {
      _recTimer?.cancel();
      _recClock.stop();
      final r = await music.stopRecording();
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
      suggestedName: 'jam-${fileStamp()}.wav',
      acceptedTypeGroups: const [wavType],
    );
    if (loc == null) return;
    try {
      await music.startRecording(loc.path);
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

  // ---- build ---------------------------------------------------------------------------

  Color? _themeAccent;
  ThemeData? _theme;

  /// The page is dark whatever the app theme is; the prompt's colour is the
  /// accent. Cached because the scheme is costly to derive and the page
  /// rebuilds on every slider tick.
  ThemeData _themeFor(Color accent) {
    if (_themeAccent != accent || _theme == null) {
      _themeAccent = accent;
      _theme = Theme.of(context).copyWith(
        brightness: Brightness.dark,
        colorScheme: ColorScheme.fromSeed(
          seedColor: accent,
          brightness: Brightness.dark,
        ),
      );
    }
    return _theme!;
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: Listenable.merge([
        c,
        music.state,
        music.recording,
        music.rendering,
      ]),
      builder: (context, _) {
        final accent = Color(c.colorValue);
        final theme = _themeFor(accent);
        return Theme(
          data: theme,
          child: Focus(
            autofocus: true,
            focusNode: _focus,
            onKeyEvent: _key,
            onFocusChange: (f) {
              if (!f) c.releaseKeys();
            },
            child: Scaffold(
              key: _scaffold,
              backgroundColor: Colors.black,
              endDrawer: _SettingsDrawer(c: c),
              body: Column(
                children: [
                  MusicStatusCard(
                    state: music.state.value,
                    missing: missing,
                    error: music.error,
                    evicted: c.evicted,
                    rendering: music.rendering.value,
                    onLoad: _load,
                  ),
                  Expanded(child: _upper(context, accent)),
                  _pianoArea(context, accent),
                  _bottomBar(context),
                ],
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _upper(BuildContext context, Color accent) {
    return AnimatedContainer(
      duration: const Duration(milliseconds: 300),
      color: accent,
      padding: const EdgeInsets.fromLTRB(24, 18, 24, 18),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SizedBox(width: 150, child: _leftControls(accent)),
          const SizedBox(width: 16),
          Expanded(child: _promptBox(accent)),
          const SizedBox(width: 16),
          SizedBox(width: 190, child: _rightControls(accent)),
        ],
      ),
    );
  }

  Widget _leftControls(Color accent) {
    final s = c.settings;
    Widget tab(String label, bool solo) {
      final on = c.solo == solo;
      return Expanded(
        child: GestureDetector(
          onTap: () => c.setSolo(solo),
          child: Container(
            height: 34,
            alignment: Alignment.center,
            decoration: BoxDecoration(
              color: on ? Colors.white : Colors.transparent,
              borderRadius: BorderRadius.circular(17),
            ),
            child: Text(
              label,
              style: TextStyle(
                fontWeight: FontWeight.w600,
                color: on ? accent : Colors.white,
              ),
            ),
          ),
        ),
      );
    }

    return Column(
      children: [
        Container(
          padding: const EdgeInsets.all(3),
          decoration: BoxDecoration(
            color: const Color(0xFF1A1A1D),
            borderRadius: BorderRadius.circular(20),
          ),
          child: Row(children: [tab('Jam', false), tab('Solo', true)]),
        ),
        const SizedBox(height: 16),
        Expanded(
          child: Row(
            children: [
              Expanded(
                child: ElasticSlider(
                  label: 'Chaos',
                  accent: accent,
                  onChanged: (f) {
                    final (t, k) = chaosFromFraction(f);
                    c.setChaos(t, k);
                  },
                ),
              ),
              Expanded(
                child: JamSlider(
                  label: 'Volume',
                  value: (s.volumeDb + 60) / 60,
                  onChanged: (v) => c.updateSettings(
                    s.copyWith(
                      volumeDb: double.parse((v * 60 - 60).toStringAsFixed(1)),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _promptBox(Color accent) {
    return Stack(
      alignment: Alignment.center,
      children: [
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 22),
          child: Container(
            padding: const EdgeInsets.fromLTRB(44, 20, 20, 16),
            decoration: BoxDecoration(
              color: const Color(0xFF131314),
              borderRadius: BorderRadius.circular(28),
              border: c.isAudioPrompt
                  ? Border.all(color: accent, width: 2)
                  : null,
            ),
            child: Stack(
              children: [
                Align(
                  alignment: Alignment.center,
                  child: Padding(
                    padding: const EdgeInsets.only(bottom: 34),
                    child: TextField(
                      controller: _textCtl,
                      focusNode: _textFocus,
                      readOnly: c.isAudioPrompt,
                      minLines: 1,
                      maxLines: 6,
                      cursorColor: accent,
                      style: TextStyle(
                        color: accent,
                        fontSize: 36,
                        height: 1.25,
                      ),
                      decoration: const InputDecoration(
                        border: InputBorder.none,
                        isCollapsed: true,
                        hintText: 'Type a prompt or upload an audio file.',
                        hintStyle: TextStyle(color: Color(0x40FFFFFF)),
                      ),
                      onChanged: c.setText,
                      onSubmitted: (_) {
                        c.submitText();
                        _focus.requestFocus();
                      },
                      onTapOutside: (_) {
                        if (_textFocus.hasFocus) {
                          _textFocus.unfocus();
                          _focus.requestFocus();
                        }
                      },
                    ),
                  ),
                ),
                if (c.busy)
                  Positioned(
                    left: -30,
                    top: 0,
                    child: SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: accent,
                      ),
                    ),
                  ),
                Positioned(
                  right: 0,
                  bottom: 0,
                  child: c.isAudioPrompt
                      ? IconButton(
                          tooltip: 'Remove audio file',
                          onPressed: c.clearAudioPrompt,
                          icon: const Icon(Icons.close),
                        )
                      : IconButton(
                          tooltip: 'Upload an audio prompt',
                          onPressed: _uploadAudio,
                          icon: const Icon(Icons.upload_file),
                        ),
                ),
              ],
            ),
          ),
        ),
        Align(
          alignment: Alignment.centerLeft,
          child: _rocker(Icons.arrow_back, 'Previous preset', -1),
        ),
        Align(
          alignment: Alignment.centerRight,
          child: _rocker(Icons.arrow_forward, 'Next preset', 1),
        ),
      ],
    );
  }

  Widget _rocker(IconData icon, String tip, int dir) => IconButton.filled(
    tooltip: tip,
    style: IconButton.styleFrom(
      backgroundColor: const Color(0xFF1A1A1D),
      foregroundColor: Colors.white,
      fixedSize: const Size(44, 44),
    ),
    onPressed: () => c.rock(dir),
    icon: Icon(icon),
  );

  Widget _rightControls(Color accent) {
    final s = c.settings;
    final ready = music.isLoaded && !music.rendering.value;
    String fmt(double v) =>
        v == 0 || v == 5 ? v.toStringAsFixed(0) : v.toStringAsFixed(1);
    return Column(
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceEvenly,
          children: [
            IconButton.filled(
              tooltip: 'Reset model state',
              style: IconButton.styleFrom(
                backgroundColor: const Color(0xFF1A1A1D),
                foregroundColor: Colors.white,
              ),
              onPressed: ready ? c.reset : null,
              icon: const Icon(Icons.refresh),
            ),
            IconButton.filled(
              tooltip: c.playing ? 'Pause (Space)' : 'Play (Space)',
              style: IconButton.styleFrom(
                backgroundColor: Colors.white,
                foregroundColor: Colors.black,
                fixedSize: const Size(56, 56),
              ),
              onPressed: ready ? c.togglePlay : null,
              icon: Icon(c.playing ? Icons.pause : Icons.play_arrow, size: 32),
            ),
            IconButton.filled(
              tooltip: 'Settings',
              style: IconButton.styleFrom(
                backgroundColor: const Color(0xFF1A1A1D),
                foregroundColor: Colors.white,
              ),
              onPressed: () => _scaffold.currentState?.openEndDrawer(),
              icon: const Icon(Icons.tune),
            ),
          ],
        ),
        const SizedBox(height: 16),
        const Text('Strength', style: TextStyle(fontWeight: FontWeight.w600)),
        const SizedBox(height: 8),
        Expanded(
          child: Row(
            children: [
              Expanded(
                child: JamSlider(
                  label: 'Notes',
                  value: s.cfgNotes / 5,
                  thumbText: fmt(s.cfgNotes),
                  accent: accent,
                  onChanged: (v) => c.updateSettings(
                    s.copyWith(cfgNotes: (v * 50).round() / 10),
                  ),
                ),
              ),
              Expanded(
                child: JamSlider(
                  label: 'Style',
                  value: s.cfgStyle / 5,
                  thumbText: fmt(s.cfgStyle),
                  accent: accent,
                  onChanged: (v) => c.updateSettings(
                    s.copyWith(cfgStyle: (v * 50).round() / 10),
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _pianoArea(BuildContext context, Color accent) {
    final (start, end) = c.pianoRange;
    final keys = c.computerKeyboard;
    final labels = keys
        ? {
            for (final e in qwertyLabels.entries)
              if (c.baseNote + e.key < 128) c.baseNote + e.key: e.value,
          }
        : const <int, String>{};
    return Container(
      height: 240,
      color: Colors.black,
      padding: const EdgeInsets.only(top: 10),
      child: Stack(
        children: [
          Positioned.fill(
            child: PianoKeyboard(
              start: start,
              end: end,
              held: c.held,
              accent: accent,
              labels: labels,
              onNoteOn: c.noteOn,
              onNoteOff: c.noteOff,
            ),
          ),
          if (keys)
            Positioned(
              top: 0,
              right: 0,
              child: Container(
                color: Colors.black,
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    IconButton(
                      tooltip: 'Octave down (Z)',
                      onPressed: c.canOctaveDown
                          ? () => c.shiftOctave(-1)
                          : null,
                      icon: const Icon(Icons.chevron_left),
                    ),
                    SizedBox(
                      width: 36,
                      child: Text(
                        octaveLabel(c.baseNote),
                        textAlign: TextAlign.center,
                        style: const TextStyle(fontWeight: FontWeight.w600),
                      ),
                    ),
                    IconButton(
                      tooltip: 'Octave up (X)',
                      onPressed: c.canOctaveUp ? () => c.shiftOctave(1) : null,
                      icon: const Icon(Icons.chevron_right),
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _bottomBar(BuildContext context) {
    final s = c.settings;
    final theme = Theme.of(context);
    return Container(
      height: 64,
      color: Colors.black,
      padding: const EdgeInsets.symmetric(horizontal: 16),
      child: Row(
        children: [
          _midiMenu(context),
          const SizedBox(width: 8),
          if (music.recording.value)
            OutlinedButton.icon(
              onPressed: _toggleRecord,
              style: OutlinedButton.styleFrom(
                foregroundColor: theme.colorScheme.error,
              ),
              icon: const Icon(Icons.stop_circle_outlined),
              label: Text('REC ${formatClock(_recClock.elapsed)}'),
            )
          else
            OutlinedButton.icon(
              onPressed: music.isLoaded && !music.rendering.value
                  ? _toggleRecord
                  : null,
              icon: const Icon(Icons.fiber_manual_record, color: Colors.red),
              label: const Text('Record'),
            ),
          const Spacer(),
          TimingIndicator(
            metrics: music.metrics,
            bufferSize: s.bufferSize,
            onBufferChanged: (v) => c.updateSettings(s.copyWith(bufferSize: v)),
          ),
          const SizedBox(width: 16),
          LevelMeter(metrics: music.metrics),
        ],
      ),
    );
  }

  Widget _midiMenu(BuildContext context) {
    const keyboard = '';
    return PopupMenuButton<String>(
      tooltip: 'Note input',
      onOpened: c.refreshMidi,
      onSelected: (name) => c.selectMidi(name == keyboard ? null : name),
      itemBuilder: (_) => [
        CheckedPopupMenuItem(
          value: keyboard,
          checked: c.computerKeyboard,
          child: const Text('Computer keyboard'),
        ),
        for (final d in c.midiDevices)
          CheckedPopupMenuItem(
            value: d.name,
            checked: c.midiName == d.name,
            child: Text(d.name),
          ),
        if (c.midiDevices.isEmpty)
          const PopupMenuItem(enabled: false, child: Text('No MIDI devices')),
      ],
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.piano, size: 20),
            const SizedBox(width: 8),
            Text(c.midiName ?? 'Computer keyboard'),
            const Icon(Icons.arrow_drop_up),
          ],
        ),
      ),
    );
  }
}

class _SettingsDrawer extends StatefulWidget {
  const _SettingsDrawer({required this.c});
  final JamController c;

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
                        title: const Text('Auto-Strum'),
                        subtitle: const Text(
                          'Tell the model when a key goes down, so it plays '
                          'the note or a strum right then.',
                        ),
                        value: s.autoStrum,
                        onChanged: (v) =>
                            c.updateSettings(s.copyWith(autoStrum: v)),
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
                              'Same prompt, notes and seed give the same '
                              'music after a reset.',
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
                    musicCredits,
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
