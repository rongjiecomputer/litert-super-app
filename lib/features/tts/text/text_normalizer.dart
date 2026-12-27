/// Language-aware TTS text normalization: spells out numbers, dates, times,
/// money, units and math symbols in the target language.
///
/// Qwen3-TTS reads language-neutral tokens (digits, `%`, `$`) in the language
/// of its voice prompt, so an English line spoken by a voice cloned from
/// Japanese audio reads "3" as さん even with English selected. Spelling them
/// out in the target language removes the ambiguity.
library;

enum TextLang { en, zh, ja, ko }

abstract final class TextNormalizer {
  /// Qwen3 language name (`english`, …) → normalizer language; null for
  /// `auto` and for languages without a normalizer.
  static TextLang? forQwenLanguage(String? name) =>
      switch (name?.toLowerCase()) {
        'english' => TextLang.en,
        'chinese' => TextLang.zh,
        'japanese' => TextLang.ja,
        'korean' => TextLang.ko,
        _ => null,
      };

  /// [text] normalized for a Qwen3 language name; unchanged when that
  /// language has no normalizer (including `auto` and null).
  static String forQwen(String text, String? language) {
    final lang = forQwenLanguage(language);
    return lang == null ? text : normalize(text, lang);
  }

  /// Guesses a Qwen3 language name from the script of [text] (any kana →
  /// Japanese, so kanji-heavy Japanese isn't taken for Chinese).
  static String guessQwenLanguage(String text) {
    var kana = 0, hangul = 0, han = 0, cyrillic = 0;
    for (final r in text.runes) {
      if (r >= 0x3041 && r <= 0x30FA) {
        kana++;
      } else if (r >= 0xAC00 && r <= 0xD7A3 || r >= 0x1100 && r <= 0x11FF) {
        hangul++;
      } else if (r >= 0x4E00 && r <= 0x9FFF || r >= 0x3400 && r <= 0x4DBF) {
        han++;
      } else if (r >= 0x0400 && r <= 0x04FF) {
        cyrillic++;
      }
    }
    if (kana > 0) return 'japanese';
    if (hangul > 0) return 'korean';
    if (han > 0) return 'chinese';
    if (cyrillic > 0) return 'russian';
    final lower = text.toLowerCase();
    bool any(String chars) => chars.split('').any(lower.contains);
    if (any('ñ¿¡')) return 'spanish';
    if (any('ßäöü')) return 'german';
    if (any('ãõ')) return 'portuguese';
    if (any('çœèêëîïûàâ')) return 'french';
    return 'english';
  }

  static String normalize(String text, TextLang lang) {
    final sp = switch (lang) {
      TextLang.en => _En(),
      TextLang.zh => _Zh(_looksTraditional(text)),
      TextLang.ja => _Ja(),
      TextLang.ko => _Ko(),
    };
    return _run(foldWidth(text), sp);
  }

  /// Full-width digits, Latin letters and math/currency symbols → ASCII; CJK
  /// punctuation is kept, except `：．，` inside numbers (7：30, 3．14).
  static String foldWidth(String s) {
    final sb = StringBuffer();
    for (final r in s.runes) {
      if (r >= 0xFF10 && r <= 0xFF19 ||
          r >= 0xFF21 && r <= 0xFF3A ||
          r >= 0xFF41 && r <= 0xFF5A) {
        sb.writeCharCode(r - 0xFEE0);
      } else {
        sb.write(_wideSymbols[r] ?? String.fromCharCode(r));
      }
    }
    return sb
        .toString()
        .replaceAllMapped(RegExp(r'(?<=\d)([：．])(?=\d)'), (m) {
          return m[1] == '：' ? ':' : '.';
        })
        .replaceAll(RegExp(r'(?<=\d)，(?=\d{3}(?!\d))'), ',');
  }

  static const _wideSymbols = {
    0xFF03: '#', 0xFF04: r'$', 0xFF05: '%', 0xFF06: '&', 0xFF0A: '*', //
    0xFF0B: '+', 0xFF0D: '-', 0xFF0F: '/', 0xFF1D: '=', 0xFF20: '@',
    0xFFE1: '£', 0xFFE5: '¥', 0xFFE6: '₩', 0x2212: '-',
  };

  static bool _looksTraditional(String text) =>
      text.runes.any((r) => _tradOnly.contains(String.fromCharCode(r)));

  static const _tradOnly =
      '這說個們來為會時國後對點萬兩與開關長門問間電話讀學體號歲錢臺灣樣還過裡'
      '實現發經頭見條區張隻輛層場節週歡聽寫買賣車東機氣飛龍鳥魚馬語謝請記讓認識';

  static const _num = r'(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)';
  static final _unitAlt =
      (_unitKeys.toList()..sort((a, b) => b.length.compareTo(a.length)))
          .map(RegExp.escape)
          .join('|');

  static const _unitKeys = {
    'km/h', 'mph', 'km', 'cm', 'mm', 'm', 'kg', 'mg', 'g', 'ml', 'mL', //
    'L', 'l', '°C', '°F', '℃', '℉', '°', 'TB', 'GB', 'MB', 'KB', 'GHz',
    'MHz', 'Hz', 'fps', 'ms', 'kW', 'W', 'V', 'mAh', 'x', '×',
  };
  static const _unitAlias = {
    '℃': '°C', '℉': '°F', 'mL': 'ml', 'l': 'L', '×': 'x', //
  };

  static String _run(String t, _Speller sp) {
    const cur = r'[$€£¥₩]';

    // Dates: Y-M-D (also with / or .), then slash dates whose day is > 12 so
    // M/D vs D/M is unambiguous (03/04 is left for the fraction rule).
    t = t.replaceAllMapped(
      RegExp(r'(?<!\d)(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?!\d|\.\d)'),
      (m) {
        final y = int.parse(m[1]!), mo = int.parse(m[3]!);
        final d = int.parse(m[4]!);
        return _validDate(mo, d) ? sp.date(y, mo, d) : m[0]!;
      },
    );
    t = t.replaceAllMapped(
      RegExp(r'(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])'),
      (m) {
        final a = int.parse(m[1]!), b = int.parse(m[2]!);
        final y = m[3] == null ? null : int.parse(m[3]!);
        final (mo, d) = a <= 12 && b > 12
            ? (a, b)
            : (b <= 12 && a > 12 ? (b, a) : (0, 0));
        return _validDate(mo, d) ? sp.date(y, mo, d) : m[0]!;
      },
    );
    // Version numbers and IPs: 1.2.3 → one point two point three.
    t = t.replaceAllMapped(
      RegExp(r'(?<![\d.])\d+(?:\.\d+){2,}(?!\.?\d)'),
      (m) =>
          '${sp.gap}${m[0]!.split('.').map(sp.number).join(sp.dot)}${sp.gap}',
    );
    // Times, with optional am/pm; then bare hours with am/pm (7pm).
    t = t.replaceAllMapped(
      RegExp(
        r'(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])'
        r'(?:\s?([AaPp])(?:\.[Mm]\.|[Mm])(?![A-Za-z]))?',
      ),
      (m) {
        final h = int.parse(m[1]!), mi = int.parse(m[2]!);
        final s = m[3] == null ? null : int.parse(m[3]!);
        if (h > 24 || mi > 59 || (s ?? 0) > 59) return m[0]!;
        return sp.time(h, mi, s, m[4]?.toLowerCase());
      },
    );
    t = t.replaceAllMapped(
      RegExp(r'(?<![\d:.,])(\d{1,2})\s?([AaPp])(?:\.[Mm]\.|[Mm])(?![A-Za-z])'),
      (m) {
        final h = int.parse(m[1]!);
        if (h < 1 || h > 12) return m[0]!;
        return sp.time(h, 0, null, m[2]!.toLowerCase());
      },
    );
    // Phone-shaped dash groups (3+ groups, or a group with a leading 0) are
    // read digit by digit; other `a-b` pairs are left for the range rule.
    t = t.replaceAllMapped(RegExp(r'(?<![\d-])\d+(?:-\d+)+(?![\d-])'), (m) {
      final groups = m[0]!.split('-');
      final phone =
          groups.length >= 3 ||
          groups.any((g) => g.length > 1 && g.startsWith('0'));
      return phone ? groups.map(sp.digitRun).join(sp.groupSep) : m[0]!;
    });
    // Money, with an optional range and magnitude ($5-10, $1.5M).
    t = t.replaceAllMapped(
      RegExp(
        '($cur)\\s?($_num)(?:\\s?[-~〜～–]\\s?$cur?($_num))?'
        r'(?:\s?(k|K|m|M|B|bn|thousand|million|billion|trillion)(?![A-Za-z]))?',
      ),
      (m) => sp.money(m[1]!, m[2]!, m[3], m[4]),
    );
    // Ranges: `~` with optional spaces, `-` only without (`5 - 3` stays
    // a subtraction). A trailing % or unit applies to both ends.
    t = t.replaceAllMapped(
      RegExp(
        '(?<![\\d.,A-Za-z])($_num)(?:\\s?[~〜～]\\s?|[-–])($_num)(?!\\d)'
        '(?:( ?)(%|$_unitAlt)(?![A-Za-z0-9]))?',
      ),
      (m) {
        var unit = m[4];
        var tail = '';
        if (unit == 'x' && m[3]!.isNotEmpty) {
          tail = '${m[3]}$unit';
          unit = null;
        }
        final key = unit == null ? null : (_unitAlias[unit] ?? unit);
        final next = key == null ? _after(m) : sp.nextFor(key);
        final r = sp.range(
          sp.number(m[1]!, next: next),
          sp.number(m[2]!, next: next),
        );
        return (key == null ? r : sp.wrap(key, r)) + tail;
      },
    );
    t = t.replaceAllMapped(
      RegExp(r'(?<=\d)\s*([+×÷*=±])\s*(?=-?\d)'),
      (m) => sp.math[m[1]] ?? m[0]!,
    );
    t = t.replaceAllMapped(
      RegExp(r'(?<=\d)\s+[-–]\s+(?=\d)'),
      (m) => sp.math['-'] ?? m[0]!,
    );
    // Any other `-` right before a digit is a minus sign.
    t = t.replaceAllMapped(
      RegExp(r'(?<![A-Za-z0-9.])-(?=\d)'),
      (_) => sp.minus,
    );
    t = t.replaceAllMapped(
      RegExp('($_num)\\s?%'),
      (m) => sp.wrap('%', sp.number(m[1]!, next: sp.nextFor('%'))),
    );
    t = t.replaceAllMapped(
      RegExp('(?<![\\d.,A-Za-z])($_num)( ?)($_unitAlt)(?![A-Za-z0-9])'),
      (m) {
        final unit = m[3]!;
        if ((unit == 'x' || unit == '×') && m[2]!.isNotEmpty) return m[0]!;
        final key = _unitAlias[unit] ?? unit;
        final n = sp.number(m[1]!, next: sp.nextFor(key));
        return sp.wrap(key, n, one: m[1] == '1');
      },
    );
    t = t.replaceAllMapped(
      RegExp(r'(?<![\d/.,])(\d{1,3})/(\d{1,3})(?![\d/])'),
      (m) {
        final a = int.parse(m[1]!), b = int.parse(m[2]!);
        return b == 0 ? m[0]! : sp.fraction(a, b);
      },
    );
    t = sp.beforeNumbers(t);
    // Long digit runs (phone numbers, IDs) and leading-zero numbers are read
    // digit by digit; 1,234,567, 12345.6 and round amounts (10000円, ending
    // in 000) stay quantities.
    t = t.replaceAllMapped(
      RegExp(r'(?<![\d.,])(?:\d{5,}|0\d+)(?!\d|[.,]\d)'),
      (m) => !m[0]!.startsWith('0') && m[0]!.endsWith('000')
          ? m[0]!
          : sp.digitRun(m[0]!),
    );
    t = t.replaceAllMapped(RegExp(_num), (m) {
      final prev = m.start > 0 ? m.input[m.start - 1] : '';
      return sp.number(m[0]!, prev: prev, next: _after(m));
    });
    return sp.finish(t);
  }

  static String _after(Match m) => m.input.substring(
    m.end,
    m.end + 4 > m.input.length ? m.input.length : m.end + 4,
  );

  static bool _validDate(int m, int d) =>
      m >= 1 && m <= 12 && d >= 1 && d <= _monthDays[m - 1];
  static const _monthDays = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
}

/// Spells digits as quantities (or ID-like digit runs) in one language.
abstract class _Speller {
  String cardinal(int n, {String prev = '', String next = ''});

  /// One digit inside a decimal fraction.
  String decimalDigit(int d);

  /// One digit inside a digit run (phone numbers, IDs).
  String runDigit(int d) => decimalDigit(d);
  String get digitJoin => '';

  /// Padding around words inserted next to letters (English only; spaces
  /// are collapsed in [finish]).
  String get gap => '';
  String get point;
  String get dot => point;
  String get groupSep;
  String get minus;
  Map<String, String> get math;

  /// Unit/currency/percent templates: `{n}` is replaced by the number.
  Map<String, String> get templates;

  String range(String a, String b);
  String fraction(int a, int b);
  String date(int? y, int m, int d);
  String time(int h, int m, int? s, String? ampm);

  String digitRun(String s) =>
      s.split('').map((c) => runDigit(int.parse(c))).join(digitJoin);

  String number(String s, {String prev = '', String next = ''}) {
    final c = s.replaceAll(',', '');
    final dot = c.indexOf('.');
    final ip = dot < 0 ? c : c.substring(0, dot);
    final frac = dot < 0
        ? ''
        : c
              .substring(dot + 1)
              .split('')
              .map((d) => decimalDigit(int.parse(d)))
              .join(digitJoin);
    if (ip.length > 15) {
      return digitRun(ip) + (dot < 0 ? '' : '$point$frac');
    }
    if (dot < 0 && ip.length > 1 && ip.startsWith('0')) return digitRun(ip);
    if (dot >= 0) return '${cardinal(int.parse(ip))}$point$frac';
    return cardinal(int.parse(ip), prev: prev, next: next);
  }

  /// Text that follows `{n}` in [key]'s template (counter-word context).
  String nextFor(String key) {
    final t = templates[key];
    return t == null ? '' : t.substring(t.indexOf('{n}') + 3);
  }

  String wrap(String key, String n, {bool one = false}) =>
      templates[key]?.replaceFirst('{n}', n) ?? n;

  String money(String sym, String a, String? b, String? magnitude) {
    final next = nextFor(sym);
    String amount(String x) {
      if (magnitude == null) return number(x, next: next);
      final scaled = _scale(x, _magnitudes[magnitude]!);
      return scaled == null
          ? '${number(x, next: next)}$magnitude'
          : cardinal(scaled, next: next);
    }

    return wrap(sym, b == null ? amount(a) : range(amount(a), amount(b)));
  }

  String beforeNumbers(String t) => t;

  String finish(String t) => t
      .replaceAll(RegExp(r'[^\S\n]+'), ' ')
      .replaceAll(RegExp(r' *\n *'), '\n')
      .trim();

  static const _magnitudes = {
    'k': 3, 'K': 3, 'thousand': 3, 'm': 6, 'M': 6, 'million': 6, //
    'B': 9, 'bn': 9, 'billion': 9, 'trillion': 12,
  };

  /// [x] × 10^[exp] as an exact integer, or null if it isn't one.
  static int? _scale(String x, int exp) {
    final c = x.replaceAll(',', '');
    final dot = c.indexOf('.');
    final ip = dot < 0 ? c : c.substring(0, dot);
    final frac = dot < 0 ? '' : c.substring(dot + 1);
    if (frac.length > exp || ip.length + exp > 15) return null;
    return int.parse(ip + frac.padRight(exp, '0'));
  }
}

// ---- English -----------------------------------------------------------------

class _En extends _Speller {
  @override
  String cardinal(int n, {String prev = '', String next = ''}) =>
      EnglishNumbers.cardinal(n);
  @override
  String decimalDigit(int d) => EnglishNumbers.ones[d];
  @override
  String get digitJoin => ' ';
  @override
  String get gap => ' ';
  @override
  String get point => ' point ';
  @override
  String get groupSep => ', ';
  @override
  String get minus => 'minus ';
  @override
  Map<String, String> get math => const {
    '+': ' plus ', '×': ' times ', '*': ' times ', '÷': ' divided by ', //
    '=': ' equals ', '±': ' plus or minus ', '-': ' minus ',
  };
  @override
  Map<String, String> get templates => const {};

  static const _units = {
    '%': ('percent', 'percent'),
    'km/h': ('kilometer per hour', 'kilometers per hour'),
    'mph': ('mile per hour', 'miles per hour'),
    'km': ('kilometer', 'kilometers'),
    'cm': ('centimeter', 'centimeters'),
    'mm': ('millimeter', 'millimeters'),
    'm': ('meter', 'meters'),
    'kg': ('kilogram', 'kilograms'),
    'mg': ('milligram', 'milligrams'),
    'g': ('gram', 'grams'),
    'ml': ('milliliter', 'milliliters'),
    'L': ('liter', 'liters'),
    '°C': ('degree Celsius', 'degrees Celsius'),
    '°F': ('degree Fahrenheit', 'degrees Fahrenheit'),
    '°': ('degree', 'degrees'),
    'TB': ('terabyte', 'terabytes'),
    'GB': ('gigabyte', 'gigabytes'),
    'MB': ('megabyte', 'megabytes'),
    'KB': ('kilobyte', 'kilobytes'),
    'GHz': ('gigahertz', 'gigahertz'),
    'MHz': ('megahertz', 'megahertz'),
    'Hz': ('hertz', 'hertz'),
    'fps': ('frame per second', 'frames per second'),
    'ms': ('millisecond', 'milliseconds'),
    'kW': ('kilowatt', 'kilowatts'),
    'W': ('watt', 'watts'),
    'V': ('volt', 'volts'),
    'mAh': ('milliamp hour', 'milliamp hours'),
    'x': ('times', 'times'),
    r'$': ('dollar', 'dollars'),
    '€': ('euro', 'euros'),
    '£': ('pound', 'pounds'),
    '¥': ('yen', 'yen'),
    '₩': ('won', 'won'),
  };
  static const _subunits = {
    r'$': ('cent', 'cents'),
    '€': ('cent', 'cents'),
    '£': ('penny', 'pence'),
  };
  static const _magnitudeWords = {
    'k': 'thousand', 'K': 'thousand', 'm': 'million', 'M': 'million', //
    'B': 'billion', 'bn': 'billion',
  };

  @override
  String wrap(String key, String n, {bool one = false}) {
    final u = _units[key];
    return u == null ? n : '$n ${one ? u.$1 : u.$2}';
  }

  @override
  String money(String sym, String a, String? b, String? magnitude) {
    if (magnitude != null || b != null) {
      var n = b == null ? number(a) : range(number(a), number(b));
      if (magnitude != null) n += ' ${_magnitudeWords[magnitude] ?? magnitude}';
      return wrap(sym, n);
    }
    final c = a.replaceAll(',', '');
    final dot = c.indexOf('.');
    final sub = _subunits[sym];
    if (dot >= 0 && sub != null && c.length - dot - 1 <= 2) {
      final whole = int.parse(dot == 0 ? '0' : c.substring(0, dot));
      final cents = int.parse(c.substring(dot + 1).padRight(2, '0'));
      final w = wrap(sym, cardinal(whole), one: whole == 1);
      if (cents == 0) return w;
      return '$w and ${cardinal(cents)} ${cents == 1 ? sub.$1 : sub.$2}';
    }
    return wrap(sym, number(a), one: c == '1');
  }

  @override
  String range(String a, String b) => '$a to $b';

  @override
  String fraction(int a, int b) {
    if (a == 24 && b == 7) return 'twenty four seven';
    final String den;
    if (b == 2) {
      den = a == 1 ? 'half' : 'halves';
    } else if (b == 4) {
      den = a == 1 ? 'quarter' : 'quarters';
    } else if (b >= 3 && b <= 10) {
      den = EnglishNumbers.ordinal(b) + (a == 1 ? '' : 's');
    } else {
      return '${cardinal(a)} over ${cardinal(b)}';
    }
    return '${cardinal(a)} $den';
  }

  static const _months = [
    'January', 'February', 'March', 'April', 'May', 'June', 'July', //
    'August', 'September', 'October', 'November', 'December',
  ];

  @override
  String date(int? y, int m, int d) =>
      '${_months[m - 1]} ${EnglishNumbers.ordinal(d)}'
      '${y == null ? '' : ', ${EnglishNumbers.year(y)}'}';

  @override
  String time(int h, int m, int? s, String? ampm) {
    final sb = StringBuffer(cardinal(h));
    if (m == 0) {
      if (s == null && ampm == null) sb.write(" o'clock");
    } else {
      sb.write(m < 10 ? ' oh ${cardinal(m)}' : ' ${cardinal(m)}');
    }
    if (s != null && s > 0) {
      sb.write(' and ${cardinal(s)} second${s == 1 ? '' : 's'}');
    }
    if (ampm != null) sb.write(ampm == 'a' ? ' a m' : ' p m');
    return sb.toString();
  }

  @override
  String beforeNumbers(String t) {
    t = t.replaceAllMapped(
      RegExp(r'\b(\d+)(st|nd|rd|th)\b', caseSensitive: false),
      (m) =>
          m[1]!.length > 15 ? m[0]! : EnglishNumbers.ordinal(int.parse(m[1]!)),
    );
    // Decades: 1990s → nineteen nineties, 80s → eighties.
    t = t.replaceAllMapped(RegExp(r'\b(\d{3}0|[2-9]0)s\b'), (m) {
      final n = int.parse(m[1]!);
      final w = m[1]!.length == 4 ? EnglishNumbers.year(n) : cardinal(n);
      return w.endsWith('y') ? '${w.substring(0, w.length - 1)}ies' : '${w}s';
    });
    t = t.replaceAllMapped(
      RegExp(r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])'),
      (_) => ' ',
    );
    return t.replaceAllMapped(
      RegExp(r'\b(1[1-9]|20)\d\d\b(?![.,]\d)'),
      (m) => EnglishNumbers.year(int.parse(m[0]!)),
    );
  }

  static const _symbols = {
    '&': ' and ', '%': ' percent ', '@': ' at ', '#': ' number ', //
    '+': ' plus ', '=': ' equals ', '°': ' degrees ', '€': ' euros ',
    '£': ' pounds ', '℃': ' degrees Celsius ', '℉': ' degrees Fahrenheit ',
  };

  @override
  String finish(String t) {
    for (final e in _symbols.entries) {
      t = t.replaceAll(e.key, e.value);
    }
    return super
        .finish(t)
        .replaceAllMapped(RegExp(r' +([.,!?;:…])'), (m) => m[1]!);
  }
}

/// English number words (shared with Kokoro's G2P).
abstract final class EnglishNumbers {
  static String cardinal(int n) {
    if (n == 0) return 'zero';
    if (n < 0) return 'minus ${cardinal(-n)}';
    final parts = <String>[];
    var rem = n;
    for (final (value, name) in _scales) {
      if (rem >= value) {
        parts.add('${_three(rem ~/ value)} $name');
        rem %= value;
      }
    }
    if (rem > 0) parts.add(_three(rem));
    return parts.join(' ');
  }

  static String ordinal(int n) {
    final words = cardinal(n).split(' ');
    final last = words.removeLast();
    final ord =
        _ordinalWords[last] ??
        (last.endsWith('y')
            ? '${last.substring(0, last.length - 1)}ieth'
            : '${last}th');
    return [...words, ord].join(' ');
  }

  /// Years 1100–2099 read as pairs (1984 → nineteen eighty four).
  static String year(int y) {
    if (y < 1100 || y > 2099) return cardinal(y);
    final hi = y ~/ 100, lo = y % 100;
    if (hi == 20 && lo < 10) return cardinal(y);
    return '${cardinal(hi)} ${lo == 0
        ? 'hundred'
        : lo < 10
        ? 'oh ${cardinal(lo)}'
        : cardinal(lo)}';
  }

  /// Decimal string (`3.14`, `1,234`) → words.
  static String spoken(String s) => _En().number(s);

  static String _three(int n) {
    final h = n ~/ 100, t = n % 100;
    final parts = <String>[];
    if (h > 0) parts.add('${ones[h]} hundred');
    if (t >= 1 && t <= 19) {
      parts.add(ones[t]);
    } else if (t >= 20) {
      parts.add(
        t % 10 == 0 ? _tens[t ~/ 10] : '${_tens[t ~/ 10]} ${ones[t % 10]}',
      );
    }
    return parts.join(' ');
  }

  static const ones = [
    'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', //
    'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen',
    'sixteen', 'seventeen', 'eighteen', 'nineteen',
  ];
  static const _tens = [
    '', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', //
    'eighty', 'ninety',
  ];
  static const _scales = [
    (1000000000000, 'trillion'),
    (1000000000, 'billion'),
    (1000000, 'million'),
    (1000, 'thousand'),
  ];
  static const _ordinalWords = {
    'one': 'first', 'two': 'second', 'three': 'third', 'five': 'fifth', //
    'eight': 'eighth', 'nine': 'ninth', 'twelve': 'twelfth',
  };
}

// ---- Japanese ----------------------------------------------------------------

const _cjkDigits = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// Numbers are written in kanji, not kana, so the model still applies counter
/// sound changes (三本 → さんぼん, 六百 → ろっぴゃく).
class _Ja extends _Speller {
  @override
  String cardinal(int n, {String prev = '', String next = ''}) {
    if (n == 0) return '零';
    const units = ['', '万', '億', '兆'];
    final secs = _sections(n);
    final sb = StringBuffer();
    for (var i = secs.length - 1; i >= 0; i--) {
      if (secs[i] == 0) continue;
      sb
        ..write(_section(secs[i], lowest: i == 0))
        ..write(units[i]);
    }
    return sb.toString();
  }

  /// 1000 is 千 on its own but 一千 before 万/億 (一千万).
  static String _section(int v, {required bool lowest}) {
    final sb = StringBuffer();
    for (final (p, u) in const [(1000, '千'), (100, '百'), (10, '十')]) {
      final d = v ~/ p % 10;
      if (d == 0) continue;
      if (d > 1 || (p == 1000 && !lowest)) sb.write(_cjkDigits[d]);
      sb.write(u);
    }
    sb.write(_cjkDigits[v % 10]);
    return sb.toString();
  }

  @override
  String decimalDigit(int d) => d == 0 ? '零' : _cjkDigits[d];
  @override
  String runDigit(int d) => d == 0 ? 'ゼロ' : _cjkDigits[d];
  @override
  String get point => '点';
  @override
  String get groupSep => '、';
  @override
  String get minus => 'マイナス';
  @override
  Map<String, String> get math => const {
    '+': 'プラス', '×': 'かける', '*': 'かける', '÷': '割る', //
    '=': 'イコール', '±': 'プラスマイナス', '-': '引く',
  };
  @override
  Map<String, String> get templates => const {
    '%': '{n}パーセント', 'km/h': '時速{n}キロメートル', 'mph': '時速{n}マイル', //
    'km': '{n}キロメートル', 'cm': '{n}センチメートル', 'mm': '{n}ミリメートル',
    'm': '{n}メートル', 'kg': '{n}キログラム', 'mg': '{n}ミリグラム',
    'g': '{n}グラム', 'ml': '{n}ミリリットル', 'L': '{n}リットル',
    '°C': '摂氏{n}度', '°F': '華氏{n}度', '°': '{n}度', 'TB': '{n}テラバイト',
    'GB': '{n}ギガバイト', 'MB': '{n}メガバイト', 'KB': '{n}キロバイト',
    'GHz': '{n}ギガヘルツ', 'MHz': '{n}メガヘルツ', 'Hz': '{n}ヘルツ',
    'fps': '{n}エフピーエス', 'ms': '{n}ミリ秒', 'kW': '{n}キロワット',
    'W': '{n}ワット', 'V': '{n}ボルト', 'mAh': '{n}ミリアンペアアワー',
    'x': '{n}倍', r'$': '{n}ドル', '€': '{n}ユーロ', '£': '{n}ポンド',
    '¥': '{n}円', '₩': '{n}ウォン',
  };
  @override
  String range(String a, String b) => '$aから$b';
  @override
  String fraction(int a, int b) => '${cardinal(b)}分の${cardinal(a)}';
  @override
  String date(int? y, int m, int d) =>
      '${y == null ? '' : '${cardinal(y)}年'}${cardinal(m)}月${cardinal(d)}日';
  @override
  String time(int h, int m, int? s, String? ampm) =>
      '${ampm == null ? '' : (ampm == 'a' ? '午前' : '午後')}${cardinal(h)}時'
      '${m > 0 ? '${cardinal(m)}分' : ''}'
      '${s != null && s > 0 ? '${cardinal(s)}秒' : ''}';

  @override
  String finish(String t) =>
      super.finish(t.replaceAll('&', 'アンド').replaceAll('℃', '度'));
}

// ---- Chinese -----------------------------------------------------------------

class _Zh extends _Speller {
  _Zh(this.trad);

  /// Write 萬/億/兩/點/負 when the input is Traditional Chinese.
  final bool trad;

  String _t(String s) {
    if (!trad) return s;
    final sb = StringBuffer();
    for (final r in s.runes) {
      final c = String.fromCharCode(r);
      sb.write(_toTrad[c] ?? c);
    }
    return sb.toString();
  }

  static const _toTrad = {
    '万': '萬', '亿': '億', '两': '兩', '点': '點', '负': '負', '华': '華', //
    '摄': '攝', '时': '時', '兹': '茲', '帧': '幀', '欧': '歐', '镑': '鎊',
    '韩': '韓', '于': '於', '减': '減',
  };

  @override
  String cardinal(int n, {String prev = '', String next = ''}) {
    if (n == 2 && prev != '第' && _isMeasure(next)) return _t('两');
    return _t(_cardinal(n));
  }

  static String _cardinal(int n) {
    if (n == 0) return '零';
    const units = ['', '万', '亿', '万亿'];
    final secs = _sections(n);
    final sb = StringBuffer();
    var gap = false;
    for (var i = secs.length - 1; i >= 0; i--) {
      final v = secs[i];
      if (v == 0) {
        gap = sb.isNotEmpty;
        continue;
      }
      if (sb.isNotEmpty && (gap || v < 1000)) sb.write('零');
      sb
        ..write(_section(v))
        ..write(units[i]);
      gap = false;
    }
    var s = sb.toString();
    if (s.startsWith('一十')) s = s.substring(1);
    // A leading 2 before 千/万/亿 is 两 (两千, 两万); 二百 stays.
    if (RegExp('^二[千万亿]').hasMatch(s)) s = '两${s.substring(1)}';
    return s;
  }

  static String _section(int v) {
    final sb = StringBuffer();
    var zero = false;
    for (final (p, u) in const [(1000, '千'), (100, '百'), (10, '十'), (1, '')]) {
      final d = v ~/ p % 10;
      if (d == 0) {
        zero = sb.isNotEmpty;
        continue;
      }
      if (zero) sb.write('零');
      zero = false;
      sb.write('${_cjkDigits[d]}$u');
    }
    return sb.toString();
  }

  static bool _isMeasure(String next) {
    final n = next.trimLeft();
    if (n.startsWith('年级') || n.startsWith('年級')) return false;
    return _measureWords.any(n.startsWith);
  }

  static const _measureWords = [
    '小时', '小時', '分钟', '分鐘', '公里', '公斤', '星期', '礼拜', '禮拜', //
    '个', '個', '位', '只', '隻', '本', '张', '張', '条', '條', '件', '次',
    '天', '年', '岁', '歲', '斤', '米', '人', '名', '种', '種', '家', '台',
    '臺', '部', '辆', '輛', '杯', '碗', '瓶', '块', '塊', '元', '头', '頭',
    '双', '雙', '对', '對', '周', '週', '秒', '倍', '层', '層', '套', '份',
    '场', '場', '首', '篇', '句', '门', '門', '匹', '架', '艘', '颗', '顆',
    '粒', '片', '根', '支', '枝', '把', '道', '座', '间', '間', '所', '节',
    '節', '遍', '趟', '下', '口', '点', '點', '分', '度', '克', '升', '毫',
    '英', '美', '欧', '歐', '韩', '韓', '每', '摄', '攝', '华', '華', '千',
    '瓦', '伏', '帧', '幀', '吉', '兆', '赫', '太',
  ];

  @override
  String decimalDigit(int d) => d == 0 ? '零' : _cjkDigits[d];

  /// Phone numbers and IDs read 1 as 幺 (yāo) so it can't be heard as 7.
  @override
  String runDigit(int d) => d == 1 ? '幺' : decimalDigit(d);
  @override
  String get point => _t('点');
  @override
  String get groupSep => '，';
  @override
  String get minus => _t('负');
  @override
  Map<String, String> get math => {
    '+': '加', '×': '乘以', '*': '乘以', '÷': '除以', //
    '=': _t('等于'), '±': _t('正负'), '-': _t('减'),
  };
  @override
  Map<String, String> get templates =>
      _templates.map((k, v) => MapEntry(k, _t(v)));
  static const _templates = {
    '%': '百分之{n}', 'km/h': '每小时{n}公里', 'mph': '每小时{n}英里', //
    'km': '{n}公里', 'cm': '{n}厘米', 'mm': '{n}毫米', 'm': '{n}米',
    'kg': '{n}公斤', 'mg': '{n}毫克', 'g': '{n}克', 'ml': '{n}毫升',
    'L': '{n}升', '°C': '摄氏{n}度', '°F': '华氏{n}度', '°': '{n}度',
    'TB': '{n}TB', 'GB': '{n}GB', 'MB': '{n}MB', 'KB': '{n}KB',
    'GHz': '{n}吉赫兹', 'MHz': '{n}兆赫兹', 'Hz': '{n}赫兹', 'fps': '{n}帧每秒',
    'ms': '{n}毫秒', 'kW': '{n}千瓦', 'W': '{n}瓦', 'V': '{n}伏',
    'mAh': '{n}毫安时', 'x': '{n}倍', r'$': '{n}美元', '€': '{n}欧元',
    '£': '{n}英镑', '¥': '{n}元', '₩': '{n}韩元',
  };

  @override
  String range(String a, String b) => '$a到$b';
  @override
  String fraction(int a, int b) => '${cardinal(b)}分之${cardinal(a)}';

  String _year(int y) =>
      y.toString().split('').map((c) => decimalDigit(int.parse(c))).join();

  @override
  String date(int? y, int m, int d) =>
      '${y == null ? '' : '${_year(y)}年'}${cardinal(m)}月${cardinal(d)}日';

  @override
  String time(int h, int m, int? s, String? ampm) {
    final sb = StringBuffer();
    if (ampm != null) sb.write(ampm == 'a' ? '上午' : '下午');
    sb.write('${cardinal(h, next: '点')}${_t('点')}');
    if (m > 0) sb.write('${m < 10 ? '零' : ''}${cardinal(m)}分');
    if (s != null && s > 0) sb.write('${cardinal(s)}秒');
    return sb.toString();
  }

  @override
  String beforeNumbers(String t) => t.replaceAllMapped(
    RegExp(r'(?<![\d.,])(\d{4})(?=年(?!级|級))'),
    (m) => _year(int.parse(m[1]!)),
  );

  @override
  String finish(String t) =>
      super.finish(t.replaceAll('&', '和').replaceAll('℃', _t('摄氏度')));
}

// ---- Korean ------------------------------------------------------------------

class _Ko extends _Speller {
  static const _digits = ['', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구'];
  static const _natTens = [
    '', '열', '스물', '서른', '마흔', '쉰', '예순', '일흔', '여든', '아흔', //
  ];
  static const _natOnes = [
    '', '한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉', //
  ];

  /// Counters that take native Korean numbers (세 개, 두 명, 세 시).
  static const _counters = [
    '개', '명', '시', '살', '마리', '잔', '권', '병', '벌', '켤레', '송이', //
    '그루', '장', '곳', '군데', '사람', '배', '번', '달', '가지', '줄', '통',
    '그릇', '쌍', '척',
  ];

  /// Words that start like a counter but take Sino-Korean numbers.
  static const _sinoWords = ['개월', '개국', '달러', '시즌', '번지', '시리즈'];

  /// Native counter form, 1–99 (한, 두, 스무, 스물한).
  static String native(int n) =>
      n == 20 ? '스무' : '${_natTens[n ~/ 10]}${_natOnes[n % 10]}';

  static String sino(int n) {
    if (n == 0) return '영';
    const units = ['', '만', '억', '조'];
    final secs = _sections(n);
    final parts = <String>[];
    for (var i = secs.length - 1; i >= 0; i--) {
      final v = secs[i];
      if (v == 0) continue;
      parts.add('${v == 1 && i == 1 ? '' : _section(v)}${units[i]}');
    }
    return parts.join(' ');
  }

  static String _section(int v) {
    final sb = StringBuffer();
    for (final (p, u) in const [(1000, '천'), (100, '백'), (10, '십')]) {
      final d = v ~/ p % 10;
      if (d == 0) continue;
      if (d > 1) sb.write(_digits[d]);
      sb.write(u);
    }
    sb.write(_digits[v % 10]);
    return sb.toString();
  }

  @override
  String cardinal(int n, {String prev = '', String next = ''}) {
    final nx = next.trimLeft();
    if (n >= 1 &&
        n <= 99 &&
        !_sinoWords.any(nx.startsWith) &&
        _counters.any(nx.startsWith)) {
      return native(n);
    }
    if (nx.startsWith('월')) return month(n);
    return sino(n);
  }

  /// 6월 and 10월 drop their final consonant (유월, 시월).
  static String month(int m) => switch (m) {
    6 => '유',
    10 => '시',
    _ => sino(m),
  };

  @override
  String decimalDigit(int d) => d == 0 ? '영' : _digits[d];
  @override
  String runDigit(int d) => d == 0 ? '공' : _digits[d];
  @override
  String get point => ' 점 ';
  @override
  String get groupSep => ' ';
  @override
  String get minus => '마이너스 ';
  @override
  Map<String, String> get math => const {
    '+': ' 더하기 ', '×': ' 곱하기 ', '*': ' 곱하기 ', '÷': ' 나누기 ', //
    '±': ' 플러스마이너스 ', '-': ' 빼기 ',
  };
  @override
  Map<String, String> get templates => const {
    '%': '{n}퍼센트', 'km/h': '시속 {n}킬로미터', 'mph': '시속 {n}마일', //
    'km': '{n}킬로미터', 'cm': '{n}센티미터', 'mm': '{n}밀리미터', 'm': '{n}미터',
    'kg': '{n}킬로그램', 'mg': '{n}밀리그램', 'g': '{n}그램', 'ml': '{n}밀리리터',
    'L': '{n}리터', '°C': '섭씨 {n}도', '°F': '화씨 {n}도', '°': '{n}도',
    'TB': '{n}테라바이트', 'GB': '{n}기가바이트', 'MB': '{n}메가바이트',
    'KB': '{n}킬로바이트', 'GHz': '{n}기가헤르츠', 'MHz': '{n}메가헤르츠',
    'Hz': '{n}헤르츠', 'fps': '{n}프레임', 'ms': '{n}밀리초', 'kW': '{n}킬로와트',
    'W': '{n}와트', 'V': '{n}볼트', 'mAh': '{n}밀리암페어시', 'x': '{n}배',
    r'$': '{n}달러', '€': '{n}유로', '£': '{n}파운드', '¥': '{n}엔', '₩': '{n}원',
  };
  @override
  String range(String a, String b) => '$a에서 $b';
  @override
  String fraction(int a, int b) => '${sino(b)}분의 ${sino(a)}';
  @override
  String date(int? y, int m, int d) =>
      '${y == null ? '' : '${sino(y)}년 '}${month(m)}월 ${sino(d)}일';
  @override
  String time(int h, int m, int? s, String? ampm) =>
      '${ampm == null ? '' : (ampm == 'a' ? '오전 ' : '오후 ')}'
      '${h == 0 ? '영' : native(h)} 시'
      '${m > 0 ? ' ${sino(m)} 분' : ''}'
      '${s != null && s > 0 ? ' ${sino(s)} 초' : ''}';

  @override
  String beforeNumbers(String t) =>
      t.replaceAllMapped(RegExp(r'(?<![\d.,])(\d+)(?=\s?번째)'), (m) {
        final n = int.parse(m[1]!);
        return n == 1 ? '첫' : (n <= 99 ? native(n) : sino(n));
      });

  /// `=` after a spelled number becomes the topic particle (일 더하기 일은 이).
  @override
  String finish(String t) => super.finish(
    t
        .replaceAllMapped(RegExp(r'(?<=[가-힣])\s*=\s*'), (m) {
          final c = m.input.codeUnitAt(m.start - 1);
          return (c - 0xAC00) % 28 == 0 ? '는 ' : '은 ';
        })
        .replaceAll('&', '앤드')
        .replaceAll('℃', '도'),
  );
}

/// [n] split into base-10000 sections, lowest first (CJK numbers group by 万).
List<int> _sections(int n) {
  final out = <int>[];
  for (var r = n; r > 0; r ~/= 10000) {
    out.add(r % 10000);
  }
  return out;
}
