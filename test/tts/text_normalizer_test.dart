import 'package:ai_litert/features/tts/text/text_normalizer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  String en(String s) => TextNormalizer.normalize(s, TextLang.en);
  String ja(String s) => TextNormalizer.normalize(s, TextLang.ja);
  String zh(String s) => TextNormalizer.normalize(s, TextLang.zh);
  String ko(String s) => TextNormalizer.normalize(s, TextLang.ko);

  group('language selection', () {
    test('Qwen language names', () {
      expect(TextNormalizer.forQwenLanguage('English'), TextLang.en);
      expect(TextNormalizer.forQwenLanguage('auto'), isNull);
      expect(TextNormalizer.forQwenLanguage('german'), isNull);
      expect(TextNormalizer.forQwen('3回', 'auto'), '3回');
      expect(TextNormalizer.forQwen('3 times', 'english'), 'three times');
    });

    test('guess by script', () {
      final g = TextNormalizer.guessQwenLanguage;
      expect(g('今日は3回目です'), 'japanese');
      expect(g('東京で会いましょう'), 'japanese');
      expect(g('我打了三个全垒打'), 'chinese');
      expect(g('안녕하세요'), 'korean');
      expect(g('Привет'), 'russian');
      expect(g('¿Dónde está?'), 'spanish');
      expect(g('Grüße'), 'german');
      expect(g('Hello there'), 'english');
    });

    test('full-width folding keeps CJK punctuation', () {
      expect(TextNormalizer.foldWidth('３回、１００％！'), '3回、100%！');
      expect(TextNormalizer.foldWidth('７：３０。'), '7:30。');
      expect(TextNormalizer.foldWidth('１，０００円'), '1,000円');
    });
  });

  group('English', () {
    test('numbers', () {
      expect(en('I hit 3 home runs'), 'I hit three home runs');
      expect(en('-5 and 3.14'), 'minus five and three point one four');
      expect(en('1,250,000'), 'one million two hundred fifty thousand');
      expect(en('the 2nd and 21st'), 'the second and twenty first');
      expect(
        en('in 1984 and 2007'),
        'in nineteen eighty four and two thousand seven',
      );
      expect(en('the 1990s'), 'the nineteen nineties');
    });

    test('money, percent and units', () {
      expect(en(r'$1.05'), 'one dollar and five cents');
      expect(en(r'$5-10'), 'five to ten dollars');
      expect(en(r'$1.5M'), 'one point five million dollars');
      expect(en('£20'), 'twenty pounds');
      expect(en('100% sure'), 'one hundred percent sure');
      expect(en('3-5%'), 'three to five percent');
      expect(en('1 km, 5km'), 'one kilometer, five kilometers');
      expect(en('25°C'), 'twenty five degrees Celsius');
      expect(en('60 km/h'), 'sixty kilometers per hour');
      expect(en('4x faster'), 'four times faster');
      expect(en('16GB'), 'sixteen gigabytes');
    });

    test('dates and times', () {
      expect(en('2026-12-27'), 'December twenty seventh, twenty twenty six');
      expect(en('on 12/27'), 'on December twenty seventh');
      expect(
        en('on 27/12/2026'),
        'on December twenty seventh, twenty twenty six',
      );
      expect(en('3/4 cup'), 'three quarters cup');
      expect(en('at 7:30'), 'at seven thirty');
      expect(en('at 7:05 pm'), 'at seven oh five p m');
      expect(en('at 9:00'), "at nine o'clock");
      expect(en('at 7pm.'), 'at seven p m.');
      expect(en('at 7 p.m. sharp'), 'at seven p m sharp');
    });

    test('ranges, math, digit runs', () {
      expect(en('pages 3-5'), 'pages three to five');
      expect(en('3~5 days'), 'three to five days');
      expect(en('1+1=2'), 'one plus one equals two');
      expect(en('5 - 3'), 'five minus three');
      expect(en('1/2'), 'one half');
      expect(
        en('call 12345678'),
        'call one two three four five six seven eight',
      );
      expect(en('agent 007'), 'agent zero zero seven');
      expect(
        en('090-1234-5678'),
        'zero nine zero, one two three four, five six seven eight',
      );
      expect(en('v1.2.3'), 'v one point two point three');
      expect(en('A & B'), 'A and B');
    });

    test('keeps newlines for sentence splitting', () {
      expect(en('3 cats\n4 dogs'), 'three cats\nfour dogs');
    });
  });

  group('Japanese', () {
    test('numbers in kanji', () {
      expect(ja('3回もホームラン打ったぜ、100%だ！'), '三回もホームラン打ったぜ、百パーセントだ！');
      expect(ja('1000円と10000円'), '千円と一万円');
      expect(ja('12345678'), '一二三四五六七八');
      expect(ja('1,234'), '千二百三十四');
      expect(ja('10,000,000'), '一千万');
      expect(ja('0.5'), '零点五');
      expect(ja('-3'), 'マイナス三');
      expect(ja('5 - 3'), '五引く三');
    });

    test('dates, times, money, units', () {
      expect(ja('2026-12-27'), '二千二十六年十二月二十七日');
      expect(ja('2026年12月27日'), '二千二十六年十二月二十七日');
      expect(ja('7:30に'), '七時三十分に');
      expect(ja(r'$5'), '五ドル');
      expect(ja('¥1000'), '千円');
      expect(ja('5km'), '五キロメートル');
      expect(ja('60km/h'), '時速六十キロメートル');
      expect(ja('25℃'), '摂氏二十五度');
      expect(ja('3〜5人'), '三から五人');
      expect(ja('1/3'), '三分の一');
      expect(ja('090-1234-5678'), 'ゼロ九ゼロ、一二三四、五六七八');
    });

    test('Latin letters pass through', () {
      expect(ja('RTX 4090'), 'RTX 四千九十');
      expect(ja('5G'), '五G');
    });
  });

  group('Chinese', () {
    test('numbers', () {
      expect(zh('我打了3个全垒打'), '我打了三个全垒打');
      expect(zh('2个人'), '两个人');
      expect(zh('第2个'), '第二个');
      expect(zh('12个'), '十二个');
      expect(zh('2000'), '两千');
      expect(zh('20000'), '两万');
      expect(zh('200'), '二百');
      expect(zh('1001'), '一千零一');
      expect(zh('10,010'), '一万零一十');
      expect(zh('100000'), '十万');
      expect(zh('15'), '十五');
      expect(zh('115'), '一百一十五');
      expect(zh('3.05'), '三点零五');
      expect(zh('2年级'), '二年级');
    });

    test('percent, years, digit runs', () {
      expect(zh('有100%的把握'), '有百分之一百的把握');
      expect(zh('2026年'), '二零二六年');
      expect(zh('电话12345678'), '电话幺二三四五六七八');
      expect(zh('2026-12-27'), '二零二六年十二月二十七日');
    });

    test('times, money, units', () {
      expect(zh('2:05'), '两点零五分');
      expect(zh('14:30'), '十四点三十分');
      expect(zh('¥2'), '两元');
      expect(zh(r'$5'), '五美元');
      expect(zh('2km'), '两公里');
      expect(zh('3~5天'), '三到五天');
      expect(zh('1/2'), '二分之一');
      expect(zh('1+2=3'), '一加二等于三');
      expect(zh('5 - 3'), '五减三');
    });

    test('Traditional output', () {
      expect(zh('這個20000元'), '這個兩萬元');
      expect(zh('時間是2:30'), '時間是兩點三十分');
    });
  });

  group('Korean', () {
    test('Sino and native numbers', () {
      expect(ko('3분'), '삼분');
      expect(ko('3개'), '세개');
      expect(ko('20살'), '스무살');
      expect(ko('21명'), '스물한명');
      expect(ko('100개'), '백개');
      expect(ko('3개월'), '삼개월');
      expect(ko('10000'), '만');
      expect(ko('35000원'), '삼만 오천원');
      expect(ko('2번째'), '두번째');
      expect(ko('1번째'), '첫번째');
      expect(ko('6월'), '유월');
      expect(ko('10월'), '시월');
      expect(ko('3.14'), '삼 점 일사');
    });

    test('dates, times, money, units, math', () {
      expect(ko('2026-06-10'), '이천이십육년 유월 십일');
      expect(ko('3:30'), '세 시 삼십 분');
      expect(ko(r'$5'), '오달러');
      expect(ko('4x'), '네배');
      expect(ko('50%'), '오십퍼센트');
      expect(ko('010-1234-5678'), '공일공 일이삼사 오육칠팔');
      expect(ko('1+1=2'), '일 더하기 일은 이');
      expect(ko('2+2=4'), '이 더하기 이는 사');
      expect(ko('5 - 3'), '오 빼기 삼');
    });
  });
}
