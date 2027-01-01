import 'package:ai_litert/features/music/jam/jam_widgets.dart';
import 'package:ai_litert/features/music/jam/piano_keyboard.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('PianoKeyboard', () {
    Future<(List<String>, ValueNotifier<Set<int>>)> pump(
      WidgetTester tester,
    ) async {
      final log = <String>[];
      final held = ValueNotifier<Set<int>>({});
      await tester.pumpWidget(
        MaterialApp(
          home: Center(
            child: SizedBox(
              width: 800,
              height: 200,
              child: PianoKeyboard(
                start: 60,
                end: 72,
                held: held,
                accent: Colors.pink,
                onNoteOn: (p) => log.add('on $p'),
                onNoteOff: (p) => log.add('off $p'),
              ),
            ),
          ),
        ),
      );
      return (log, held);
    }

    testWidgets('press and release a white key', (tester) async {
      final (log, _) = await pump(tester);
      final top = tester.getTopLeft(find.byType(PianoKeyboard));
      // 8 white keys of 100 px: the second one is D4.
      final g = await tester.startGesture(top + const Offset(150, 180));
      expect(log, ['on 62']);
      await g.up();
      expect(log, ['on 62', 'off 62']);
    });

    testWidgets('sliding across keys is a glissando', (tester) async {
      final (log, _) = await pump(tester);
      final top = tester.getTopLeft(find.byType(PianoKeyboard));
      final g = await tester.startGesture(top + const Offset(50, 180));
      await g.moveTo(top + const Offset(150, 180));
      await g.moveTo(top + const Offset(160, 180)); // same key: nothing
      await g.moveTo(top + const Offset(250, 180));
      await g.up();
      expect(log, ['on 60', 'off 60', 'on 62', 'off 62', 'on 64', 'off 64']);
    });

    testWidgets('two fingers play two notes', (tester) async {
      final (log, _) = await pump(tester);
      final top = tester.getTopLeft(find.byType(PianoKeyboard));
      final a = await tester.startGesture(
        top + const Offset(50, 180),
        pointer: 1,
      );
      final b = await tester.startGesture(
        top + const Offset(450, 180),
        pointer: 2,
      );
      await a.up();
      await b.up();
      expect(log, ['on 60', 'on 67', 'off 60', 'off 67']);
    });

    testWidgets('a black key wins in the top part', (tester) async {
      final (log, _) = await pump(tester);
      final top = tester.getTopLeft(find.byType(PianoKeyboard));
      final g = await tester.startGesture(top + const Offset(99, 30));
      await g.up();
      expect(log.first, 'on 61');
    });

    testWidgets('removing the piano releases a key held down', (tester) async {
      final (log, _) = await pump(tester);
      final top = tester.getTopLeft(find.byType(PianoKeyboard));
      await tester.startGesture(top + const Offset(50, 180));
      await tester.pumpWidget(const SizedBox());
      expect(log, ['on 60', 'off 60']);
    });
  });

  group('sliders', () {
    testWidgets('ElasticSlider follows the drag and springs back to 0.5', (
      tester,
    ) async {
      final values = <double>[];
      await tester.pumpWidget(
        MaterialApp(
          home: Center(
            child: SizedBox(
              width: 100,
              height: 300,
              child: ElasticSlider(label: 'Chaos', onChanged: values.add),
            ),
          ),
        ),
      );
      final top = tester.getTopLeft(find.byType(ElasticSlider));
      final g = await tester.startGesture(top + const Offset(50, 10));
      await tester.pump();
      expect(values.last, greaterThan(0.9), reason: 'top of the track');
      await g.up();
      await tester.pump(const Duration(milliseconds: 16));
      for (var i = 0; i < 60; i++) {
        await tester.pump(const Duration(milliseconds: 16));
      }
      expect(values.last, 0.5);
      // It settled: no further callbacks.
      final n = values.length;
      await tester.pump(const Duration(seconds: 1));
      expect(values.length, n);
    });

    testWidgets('JamSlider maps position to value, bottom is 0', (
      tester,
    ) async {
      var v = -1.0;
      await tester.pumpWidget(
        MaterialApp(
          home: Center(
            child: SizedBox(
              width: 100,
              height: 300,
              child: JamSlider(
                label: 'Volume',
                value: 0.5,
                onChanged: (x) => v = x,
              ),
            ),
          ),
        ),
      );
      final top = tester.getTopLeft(find.byType(JamSlider));
      final g = await tester.startGesture(top + const Offset(50, 290));
      await g.up();
      await tester.pump();
      expect(v, lessThan(0.05));
    });
  });
}
