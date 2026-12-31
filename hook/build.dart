// Compiles the native sources into code assets:
//  - `litert_custom_ops` from native/bidirectional_lstm.c (see
//    lib/core/litert/custom_ops.dart)
//  - `mrt_audio` from native/mrt_audio.c + vendored miniaudio, the real-time
//    audio output of the music engine (see lib/features/music/audio/).
import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';

Future<void> main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) return;
    await CBuilder.library(
      name: 'litert_custom_ops',
      assetName: 'core/litert/custom_ops_native.dart',
      sources: ['native/bidirectional_lstm.c'],
    ).run(input: input, output: output);

    final os = input.config.code.targetOS;
    await CBuilder.library(
      name: 'mrt_audio',
      assetName: 'features/music/audio/mrt_audio_native.dart',
      sources: ['native/mrt_audio.c'],
      includes: ['third_party/miniaudio'],
      defines: {
        // WASAPI shared mode only; skips probing every other Windows backend.
        if (os == OS.windows) 'MA_ENABLE_ONLY_SPECIFIC_BACKENDS': null,
        if (os == OS.windows) 'MA_ENABLE_WASAPI': null,
      },
      frameworks: os == OS.macOS
          ? ['CoreFoundation', 'CoreAudio', 'AudioToolbox']
          : [],
      libraries: os == OS.linux || os == OS.android ? ['dl', 'm', 'pthread'] : [],
    ).run(input: input, output: output);
  });
}
