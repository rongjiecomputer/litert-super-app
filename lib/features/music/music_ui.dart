import 'package:file_selector/file_selector.dart';
import 'package:material_ui/material_ui.dart';

import 'music_playback_controller.dart';

/// Pieces the music pages (Jam, Collider) have in common.

const audioTypes = XTypeGroup(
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
const wavType = XTypeGroup(label: 'WAV', extensions: ['wav']);

const musicCredits = 'Magenta RealTime by Google DeepMind (CC-BY 4.0)';

/// `20270101-093000`, for default file names.
String fileStamp([DateTime? now]) {
  final n = now ?? DateTime.now();
  String two(int v) => v.toString().padLeft(2, '0');
  return '${n.year}${two(n.month)}${two(n.day)}-'
      '${two(n.hour)}${two(n.minute)}${two(n.second)}';
}

/// `2:05`.
String formatClock(Duration d) =>
    '${d.inMinutes}:${(d.inSeconds % 60).toString().padLeft(2, '0')}';

/// The banner above a music page: missing model files, loading, an error, an
/// unloaded model (another use case took it, or it was never loaded) or a
/// running render. Nothing when the session is fine.
class MusicStatusCard extends StatelessWidget {
  const MusicStatusCard({
    super.key,
    required this.state,
    required this.missing,
    required this.onLoad,
    this.error,
    this.evicted = false,
    this.rendering = false,
  });

  final MusicSessionState state;

  /// Required model files that are not there (absolute paths).
  final List<String> missing;
  final String? error;
  final bool evicted, rendering;
  final VoidCallback onLoad;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    Widget card(Widget child) => Card(
      elevation: 0,
      color: theme.colorScheme.secondaryContainer,
      margin: const EdgeInsets.fromLTRB(16, 0, 16, 8),
      child: Padding(padding: const EdgeInsets.all(12), child: child),
    );
    if (missing.isNotEmpty && state == MusicSessionState.unloaded) {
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
    if (state == MusicSessionState.loading) {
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
    if (state == MusicSessionState.error) {
      return card(
        Row(
          children: [
            Expanded(child: Text(error ?? 'Error')),
            TextButton(onPressed: onLoad, child: const Text('Retry')),
          ],
        ),
      );
    }
    if (state == MusicSessionState.unloaded && missing.isEmpty) {
      return card(
        Row(
          children: [
            Expanded(
              child: Text(
                evicted
                    ? 'Another use case is using the model.'
                    : 'The model is not loaded.',
              ),
            ),
            FilledButton(onPressed: onLoad, child: const Text('Load model')),
          ],
        ),
      );
    }
    if (rendering) {
      return card(const Text('Rendering… live playback is paused.'));
    }
    return const SizedBox.shrink();
  }
}
