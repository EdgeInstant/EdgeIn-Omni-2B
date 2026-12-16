"""CPU checks for streaming pronunciation, source mapping, and branch rollback."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import unicodedata
import unittest
from unittest.mock import patch

import torch

from edgeinstant.runtime.backend import PreparedInput
from edgeinstant.runtime.backend import Step
from edgeinstant.runtime.execution import ModelExecutor
from edgeinstant.runtime.speech_text import SpeechText
from edgeinstant.runtime.text_normalization import StreamingNormalizer, normalize_speech


def canonical(text, lang):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c if not unicodedata.category(c).startswith("P") else " " for c in text)
    return re.sub(r"\s+", "" if lang == "chinese" else " ", text).strip()


def run_stream(parts, language=None):
    stream = StreamingNormalizer() if language is None else StreamingNormalizer(language)
    spans = [span for part in parts for span in stream.push(part)] + stream.finish()
    start = 0
    for span in spans:
        assert span.start == start and span.end > start
        start = span.end
    assert start == sum(map(len, parts))
    return "".join(span.text for span in spans)


def score(path, expected_field, *, every_split=False):
    counts = {}
    errors = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        language, source = row["language"], row["text"]
        actual = normalize_speech(source, language)[0]
        assert run_stream(list(source), language) == actual, row["id"]
        if every_split:
            for i in range(len(source) + 1):
                assert run_stream([source[:i], source[i:]], language) == actual, (row["id"], i)
        target = row[expected_field]
        same = canonical(actual, language) == canonical(target, language)
        exact = actual == target
        category = row.get("category", "S3")
        tally = counts.setdefault(language, {}).setdefault(category, Counter())
        tally.update(total=1, correct=int(same), exact=int(exact))
        if not same or not exact:
            errors.append(dict(id=row["id"], text=source, expected=target, actual=actual, canonical_match=same))
    return {"by_language_and_category": counts, "differences": errors}


class NormalizerTest(unittest.TestCase):
    def assert_spoken_cases(self, cases):
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(run_stream(list(text)), expected)
                for cut in range(len(text) + 1):
                    self.assertEqual(run_stream((text[:cut], text[cut:])), expected)

    def test_phone_formats_and_extensions_are_one_spoken_number(self):
        self.assert_spoken_cases((
            ("Reach us on (503) 726-9140 ext. 202.",
             "Reach us on five zero three seven two six nine one four zero extension two zero two."),
            ("Dial +44 (0)20 7123 4567 x28.",
             "Dial plus four four zero two zero seven one two three four five six seven extension two eight."),
            ("Message 0049 30 901827.", "Message zero zero four nine three zero nine zero one eight two seven."),
            ("联系＋1（604）785-1963转204。", "联系加一六零四七八五一九六三分机二零四。"),
            ("The (42) label is still visible.", "The (forty-two) label is still visible."),
        ))

    def test_adjacent_phone_groups_take_linear_time(self):
        from time import perf_counter

        for text, words in (
            ("area codes: (010)(021)(0755).", "area codes: (zero one zero)(zero two one)(zero seven five five)."),
            ("phone: +86(10)62551234.", "phone: plus eight six one zero six two five five one two three four."),
        ):
            self.assertEqual(normalize_speech(text, "english")[0], words)
        started = perf_counter()
        for groups in (20, 41):
            for text in (f"area codes: +{'(1)' * groups}.1", f"area codes: {'(1)' * groups}.1", f"+{'(1)' * groups}.1"):
                normalize_speech(text, "english")
        self.assertLess(perf_counter() - started, 2)

    def test_units_make_numbers_quantities_even_after_a_number_label(self):
        self.assert_spoken_cases((
            ("The number is 84 hours.", "The number is eighty-four hours."),
            ("The number is 135minutes.", "The number is one hundred and thirty-five minutes."),
            ("The number is 21 days and 18 weeks.", "The number is twenty-one days and eighteen weeks."),
            ("The number is 064 percent.", "The number is sixty-four percent."),
            ("The number is 275kg, then 042 km.", "The number is two hundred and seventy-five kilograms, then forty-two kilometers."),
            ("Call 12340056 seconds later.", "Call twelve million three hundred and forty thousand fifty-six seconds later."),
            ("Expect a response in 2056 hours.", "Expect a response in two thousand fifty-six hours."),
            ("号码是63小时。", "号码是六十三小时。"),
            ("编号是025分钟，距离也是025公里。", "编号是二十五分钟，距离也是二十五公里。"),
            ("数量为13900000011克。", "数量为一百三十九亿零一十一克。"),
            ("Use serial number 364 before checking the time.", "Use serial number three six four before checking the time."),
            ("拨打（503）726-9140 转204，工单编号是0284。", "拨打五零三七二六九一四零分机二零四，工单编号是零二八四。"),
        ))

    def test_dotted_versions_keep_components_and_prerelease_tags(self):
        self.assert_spoken_cases((
            ("Roll back to v3.4.", "Roll back to version three point four."),
            ("Install 6.4.2-beta.7.", "Install six point four point two beta seven."),
            ("Try 7.3-rc2 first.", "Try seven point three release candidate two first."),
            ("The version is 2027.04.03.", "The version is two thousand twenty-seven point zero four point zero three."),
            ("升级至5.2.8rc3。", "升级至五点二点八 候选版 三。"),
            ("请用版本号9.2.7，日期定在2028.04.02。",
             "请用版本号九点二点七，日期定在二零二八年四月二日。"),
            ("Connect to 203.0.113.7.", "Connect to two hundred and three dot zero dot one hundred and thirteen dot seven."),
        ))

    def test_slash_ratings_and_fractions_have_separate_readings(self):
        self.assert_spoken_cases((
            ("I rated it 8.25/12.", "I rated it eight point two five out of twelve."),
            ("Her score was 7/15.", "Her score was seven out of fifteen."),
            ("I'd give it a 6/10.", "I'd give it a six out of ten."),
            ("I gave 1/2 of it away.", "I gave one half of it away."),
            ("总分数为8.75/9分。", "总分数为八点七五分（满分九分）。"),
            ("这部片子得了4/5星。", "这部片子得了四星（满分五星）。"),
            ("加3/4勺油。", "加四分之三勺油。"),
            ("拿3/4分钟复习。", "拿四分之三分钟复习。"),
        ))

    def test_decade_modifiers_and_chinese_year_ranges(self):
        self.assert_spoken_cases((
            ("Stories from the early-1960s and mid ’70s.",
             "Stories from the early nineteen sixties and mid seventies."),
            ("From the late–1980s to the early 2000s.",
             "From the late nineteen eighties to the early two thousands."),
            ("他偏爱 mid-’70s 的音色。", "他偏爱 mid seventies 的音色。"),
            ("Archival footage from the late 1950’s.", "Archival footage from the late nineteen fifties."),
            ("档案从1976到2018年都有存档。", "档案从一九七六到二零一八年都有存档。"),
            ("范围从 1884 至 1916 年。", "范围从 一八八四 至 一九一六 年。"),
        ))

    def test_compound_lengths_and_classifiers_keep_their_units(self):
        self.assert_spoken_cases((
            ("墙宽2m4cm，孩子高1米76。", "墙宽两米四厘米，孩子高一米七十六厘米。"),
            ("The pole is 2 m 06 cm and the area is 2m2.",
             "The pole is two meters six centimeters and the area is two square meters."),
            ("放2勺酱，留2个碗，再招待2位客人。", "放两勺酱，留两个碗，再招待两位客人。"),
            ("工单编号为2号，分机号是202。", "工单编号为二号，分机号是二零二。"),
        ))

    def test_voice_fallback_and_local_clause_pronunciation(self):
        self.assertEqual(normalize_speech("12")[0], "十二")
        text = "还剩2箱。 Here are 2 more. 再加3箱。"
        self.assertEqual(normalize_speech(text)[0], "还剩两箱。 Here are two more. 再加三箱。")

    def test_default_language_uses_the_next_word_when_left_context_is_weak(self):
        cases = {
            "4 crates are ready.": "four crates are ready.",
            "Absolutely. 18% of 50 is 9.": "Absolutely. eighteen percent of fifty is nine.",
            "FYI, 6 seats remain.": "FYI, six seats remain.",
            "I counted them. 17.": "I counted them. seventeen.",
            "3 boxes. 再收2箱。": "three boxes. 再收两箱。",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(run_stream(list(text)), expected)
                for cut in range(len(text) + 1):
                    self.assertEqual(run_stream((text[:cut], text[cut:])), expected)
        stream = StreamingNormalizer()
        self.assertEqual(stream.push("4 "), [])
        self.assertEqual(stream.push("cra"), [])
        self.assertEqual("".join(span.text for span in stream.push("tes ")), "four crates ")

    def test_numbers_follow_their_nearest_words_in_mixed_replies(self):
        cases = (
            ("请念“check in at 7:45”，然后停顿。", "请念“check in at seven forty-five”，然后停顿。"),
            ("牌上写着 capacity 14 seats，另加4把椅子。", "牌上写着 capacity fourteen seats，另加四把椅子。"),
            ("We packed 6箱 and paid 28元.", "We packed 六箱 and paid 二十八元."),
            ("Set the display to 9点半 or use the timer.", "Set the display to 九点半 or use the timer."),
            ("请把 limit 8个改成10个。", "请把 limit 八个改成十个。"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(run_stream(list(text)), expected)
                for cut in range(len(text) + 1):
                    self.assertEqual(run_stream((text[:cut], text[cut:])), expected)

    def test_web_and_mail_addresses_are_pronounced_in_context(self):
        cases = (
            ("建议打开 https://www.pine.com/help。",
             "建议打开 h t t p s 冒号 斜杠 斜杠 w w w 点 pine 点 com 斜杠 help。"),
            ("Visit vrk.garden.net/start?plan=4.",
             "Visit v r k dot garden dot net slash start question mark plan equals four."),
            ("zplak.fly.net has details.", "z p l a k dot fly dot net has details."),
            ("邮件发到 billing.team@xqr.example.net，主题写采购。",
             "邮件发到 billing 点 team 艾特 x q r 点 example 点 net，主题写采购。"),
            ("Write to first.last+news@xqz.mail.net.",
             "Write to first dot last plus news at x q z dot mail dot net."),
            ("Use file.py and version 5.3.1.", "Use file.py and version five point three point one."),
            ("The handle is @reader.", "The handle is @reader."),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(run_stream(list(text)), expected)
                for cut in range(len(text) + 1):
                    self.assertEqual(run_stream((text[:cut], text[cut:])), expected)
        stream = StreamingNormalizer()
        self.assertEqual(stream.push("来信地址是")[0].text, "来信地址是")
        self.assertEqual(stream.push("help.desk"), [])
        self.assertEqual(stream.push("@pine.org"), [])
        spans = stream.push("。")
        self.assertEqual([(span.text, span.start, span.end) for span in spans],
                         [("help 点 desk 艾特 pine 点 org", 5, 23), ("。", 23, 24)])

    def test_ambiguous_numbers_follow_general_notation(self):
        cases = [
            ("2120 samples arrived.", "two thousand one hundred and twenty samples arrived."),
            ("The system launched in 2064.", "The system launched in twenty sixty-four."),
            ("We indexed 2064 records.", "We indexed two thousand sixty-four records."),
            ("Sounds of the 1970s and ’60s.", "Sounds of the nineteen seventies and sixties."),
            ("Wait for 70s.", "Wait for seventy seconds."),
            ("The fee is £1,042.01.", "The fee is one thousand forty-two pounds and one penny."),
            ("The fee is 1,042.01 pounds.", "The fee is one thousand forty-two pounds and one penny."),
            ("The weight is 3.25 pounds.", "The weight is three point two five pounds."),
            ("The balance is CA$7.09.", "The balance is seven Canadian dollars and nine cents."),
            ("Sign up on 4/19.", "Sign up on April nineteenth."),
            ("The date is 10/31/2028.", "The date is October thirty-first, twenty twenty-eight."),
            ("Calculate 5/18 before rounding.", "Calculate five eighteenths before rounding."),
            ("Message 617 234 5678.", "Message six one seven two three four five six seven eight."),
            ("请在04/07签到。", "请在四月七日签到。"),
            ("请乘D28次动车。", "请乘D二八次动车。"),
            ("你的套餐升到300M光纤。", "你的套餐升到三百兆光纤。"),
            ("回顾2018平昌冬奥会和2024巴黎奥运会。", "回顾二零一八平昌冬奥会和二零二四巴黎奥运会。"),
            ("盘点2032件物品。", "盘点两千零三十二件物品。"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(run_stream(list(text)), expected)
                for cut in range(len(text) + 1):
                    self.assertEqual(run_stream((text[:cut], text[cut:])), expected)

    def test_pronunciation_fixtures_under_every_single_split(self):
        fixtures = os.environ.get("EDGEINSTANT_PRONUNCIATION_FIXTURES")
        if fixtures is None:
            self.skipTest("Set EDGEINSTANT_PRONUNCIATION_FIXTURES to the pronunciation JSONL")
        report = score(fixtures, "expected", every_split=True)
        for categories in report["by_language_and_category"].values():
            self.assertEqual(sum(m["total"] for m in categories.values()), 168)
            self.assertEqual(sum(m["correct"] for m in categories.values()), 168)

    def test_stream_releases_han_and_waits_only_for_numeric_boundary(self):
        stream = StreamingNormalizer()
        for char in "仓库已经开放。":
            self.assertEqual([span.text for span in stream.push(char)], [char])
        for part in ["  ", "2", ".", "5"]:
            self.assertEqual("".join(span.text for span in stream.push(part)), part if part.isspace() else "")
        self.assertEqual("".join(span.text for span in stream.push("箱")), "二点五箱")
        self.assertEqual(stream.finish(), [])

    def test_unseen_combinations_and_fullwidth(self):
        pairs = {
            "负载￥２，６８０，范围60-85℃。": "负载两千六百八十元，范围六十到八十五摄氏度。",
            "第2000名获得200000000元": "第二千名获得两亿元",
            "2026年2月2日，2个名额": "二零二六年二月二日，两个名额",
            "已筹备2年，共2百万预算": "已筹备两年，共两百万预算",
            "用1/3，再加-2.5%": "用三分之一，再加百分之负二点五",
            "比例是+12.5%，工单042号": "比例是百分之正十二点五，工单零四二号",
            "满电12V3A，编号007，错误ERR-209": "满电十二伏三安，编号零零七，错误错误码二零九",
            "到2024-02-29截止，v3.12.0有效": "到二零二四年二月二十九日截止，版本三点十二点零有效",
            "Call me at 9:05 and bring $1.": "Call me at nine oh five and bring one dollar.",
            "The retries are 2026-02-28 and 2026-03-01.": "The retries are February twenty-eighth, twenty twenty-six and March first, twenty twenty-six.",
        }
        for original, expected in pairs.items():
            with self.subTest(original=original):
                self.assertEqual(run_stream(list(original), "chinese"), expected)
                self.assertEqual(run_stream([original], "chinese"), expected)

    def test_bounded_long_digit_stream(self):
        stream = StreamingNormalizer("english")
        digits = "9" * 100
        self.assertEqual(stream.push(digits[:64]), [])
        first = stream.push(digits[64])
        self.assertEqual(first[0].end, 65)
        parts = [first[0].text]
        for digit in digits[65:]:
            parts.extend(span.text for span in stream.push(digit))
        self.assertEqual("".join(parts).split(), ["nine"] * 100)

    def test_structured_numbers_across_every_boundary(self):
        cases = [
            ("english", "The budget is €2.7 trillion.", "The budget is two point seven trillion euros."),
            ("english", "A 1.0m percent scale is invalid.", "A one point zero meter percent scale is invalid."),
            ("english", "The phone number is +61 2 9876 4321.",
             "The phone number is plus six one two nine eight seven six four three two one."),
            ("english", "Email q7s@sample.org.", "Email q seven s at sample dot org."),
            ("english", "Use a ratio of 4:15.", "Use a ratio of four to fifteen."),
            ("english", "Open 3:20–5:00 p.m.", "Open three twenty to five PM"),
            ("chinese", "赛果以17-8战胜对方。", "赛果以十七比八战胜对方。"),
            ("chinese", "统计期为1995–1999年。", "统计期为一九九五到一九九九年。"),
            ("chinese", "窗口为6：25–16：35。", "窗口为六点二十五分到十六点三十五分。"),
            ("chinese", "网卡接在pcie 4.0接口上，速率16Gb/s。", "网卡接在pcie 四点零接口上，速率每秒十六吉比特。"),
            ("chinese", "范围为3%-8%，面积4km^2。", "范围为百分之三到百分之八，面积四平方公里。"),
            ("chinese", "Call 202-555-0193.", "Call two zero two five five five zero one nine three."),
        ]
        for lang, original, expected in cases:
            with self.subTest(original=original):
                self.assertEqual(run_stream(list(original), lang), expected)
                for cut in range(len(original) + 1):
                    self.assertEqual(run_stream([original[:cut], original[cut:]], lang), expected)

    def test_scaled_amount_releases_on_the_unit_boundary(self):
        stream = StreamingNormalizer("english")
        self.assertEqual("".join(s.text for s in stream.push("Budget ")), "Budget ")
        self.assertEqual(stream.push("$2.7 mil"), [])
        self.assertEqual(stream.push("lion"), [])
        self.assertEqual("".join(s.text for s in stream.push(",")), "two point seven million dollars,")

    def test_separator_meaning_depends_on_context(self):
        cases = [
            ("english", "The split is 65 / 35.", "The split is sixty-five thirty-five."),
            ("english", "Support runs 24 / 7.", "Support runs twenty-four seven."),
            ("english", "Calculate 24 / 7.", "Calculate twenty-four sevenths."),
            ("english", "The score was 8:20.", "The score was eight to twenty."),
            ("english", "The gap is 3/8 inches.", "The gap is three eighths inches."),
            ("english", "The capacity is 5D.", "The capacity is five D."),
            ("english", "For email use 8s@example.org.", "For email use eight s at example dot org."),
            ("chinese", "凌晨8:20出发。", "凌晨八点二十分出发。"),
            ("chinese", "配比为1:20-30。", "配比为一比二十到三十。"),
            ("chinese", "当地号段：156/177/199。", "当地号段：一五六、一七七、一九九。"),
            ("chinese", "1999/00年赛季开始。", "一九九九至二零零零赛季开始。"),
            ("chinese", "转过180°，完成50﹪。", "转过一百八十度，完成百分之五十。"),
        ]
        for lang, raw, spoken in cases:
            self.assertEqual(run_stream(list(raw), lang), spoken, raw)
            for cut in range(len(raw) + 1):
                self.assertEqual(run_stream((raw[:cut], raw[cut:]), lang), spoken, (raw, cut))

    def test_chinese_fields_and_classifiers_with_padding(self):
        cases = {
            "实验室在 1984 年搬迁。": "实验室在 一九八四 年搬迁。",
            "展品编号为「54308」。": "展品编号为「五四三零八」。",
            "自提口令是 94072。": "自提口令是 九四零七二。",
            "档案查询使用 QV-M32。": "档案查询使用 QV-M三二。",
            "请核第 2002 页的 2 条记录。": "请核第 二千零二 页的 两 条记录。",
            "本月售出 208 套设备。": "本月售出 两百零八 套设备。",
        }
        for text, expected in cases.items():
            for cut in range(len(text) + 1):
                self.assertEqual(run_stream((text[:cut], text[cut:]), "chinese"), expected)
            self.assertEqual(run_stream(list(text), "chinese"), expected)

    def test_version_and_identifier_boundaries(self):
        cases = [
            ("chinese", "请核固件版本号为v6.04.18。", "请核固件版本号为六点零四点十八。"),
            ("chinese", "设备编号是“QM-0734B”，请登记。", "设备编号是“QM零七三四B”，请登记。"),
            ("chinese", "路由器的IP地址为192.0.2.46。", "路由器的IP地址为一九二点零点二点四六。"),
            ("chinese", "展品型号为ZX317。", "展品型号为ZX三一七。"),
            ("english", "Use version 3.4.5.6, then connect to 192.0.2.46.",
             "Use version three point four point five point six, then connect to one hundred and ninety-two dot zero dot two dot forty-six."),
            ("english", "The error code is ERR-8071.", "The error code is eight zero seven one."),
            ("english", "Copy serial number QN-0097C.", "Copy serial number QN zero zero nine seven C."),
        ]
        for lang, text, expected in cases:
            self.assertEqual(run_stream(list(text), lang), expected)
            for cut in range(len(text) + 1):
                self.assertEqual(run_stream((text[:cut], text[cut:]), lang), expected, (text, cut))


    def test_contextual_clock_ranges_and_identifiers(self):
        cases = [
            ("chinese", "值班从上午 8:45 - 下午 4:05。", "值班从上午 八点四十五分 到 下午 四点零五分。"),
            ("english", "The front desk opens 8:30 a.m. - 5:00 p.m.", "The front desk opens eight thirty AM  to  five PM"),
            ("chinese", "晚班从 23:00 到 24:00。", "晚班从 二十三点 到 二十四点。"),
            ("chinese", "请确认编号从头读为 doc_entry_824。", "请确认编号从头读为 doc_entry_八二四。"),
            ("english", "Locker 572 contains the forms.", "Locker five seven two contains the forms."),
            ("chinese", "发布了《星际纪元2093》，有效期2年。", "发布了《星际纪元二零九三》，有效期两年。"),
            ("chinese", "整理七年间（2005–2012）的档案。", "整理七年间（二零零五到二零一二）的档案。"),
            ("chinese", "加 2 袋调料，温度 -3 度。", "加 两 袋调料，温度 负三 度。"),
        ]
        for lang, text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(run_stream(list(text), lang), expected)
                for cut in range(len(text) + 1):
                    self.assertEqual(run_stream((text[:cut], text[cut:]), lang), expected, cut)


class FakeBackend:
    feature_layers = (0, 16, 24)

    @staticmethod
    def tokens(ids):
        return PreparedInput(torch.tensor([ids]))

    def __init__(self):
        self.executor = ModelExecutor()
        self.history = [100]
        self.branches = []

    def snapshot(self):
        return self.history.copy()

    def restore(self, snapshot):
        self.history = snapshot

    def prefill(self, block, *, layers, skip_logits=False):
        ids = block.token_ids[0].tolist()
        self.history.extend(ids)
        self.branches.append(ids)
        hidden = {layer: torch.tensor(ids).reshape(1, -1, 1) + layer for layer in layers}
        return Step(torch.zeros(1, 1, 1), hidden)


class FakeChat:
    class Processor:
        class Tokenizer:
            @staticmethod
            def encode(text, *, add_special_tokens):
                return [ord(c) for c in text]
        tokenizer = Tokenizer()

    def __init__(self):
        self.backend = FakeBackend()
        self.processor = self.Processor()

    @staticmethod
    def feature(token_id, step):
        if step is not None:
            assert int(step.read_hidden(0).item()) == token_id
            assert int(step.read_hidden(16).item()) == token_id + 16
            assert int(step.read_hidden(24).item()) == token_id + 24
        return token_id


class ProjectionTest(unittest.TestCase):
    def test_mixed_source_tokens_and_atomic_ack_mapping(self):
        chat = FakeChat()
        speech = SpeechText(chat, StreamingNormalizer())
        mock = patch.object(speech, "_feature", side_effect=chat.feature)
        mock.start()
        self.addCleanup(mock.stop)
        # One raw token crosses the number start, another crosses its end.
        self.assertEqual(speech.push("还有1", 102, None), list(map(ord, "还有")))
        self.assertEqual(speech.push("还有12箱", 103, None), list(map(ord, "十二箱")))
        self.assertEqual(speech.push("还有12箱。", 104, None), [104])
        self.assertEqual(speech.finish(), [])
        self.assertEqual(chat.backend.history, [100])
        self.assertEqual(chat.backend.branches, [list(map(ord, "还有")), list(map(ord, "十二箱"))])
        self.assertEqual([speech.heard_text(i, speech.text) for i in range(7)],
                         ["", "", "还有", "还有", "还有12", "还有12箱", "还有12箱。"])

    def test_incomplete_utf8_and_no_branch_for_original_rows(self):
        chat = FakeChat()
        speech = SpeechText(chat, StreamingNormalizer())
        mock = patch.object(speech, "_feature", side_effect=chat.feature)
        mock.start()
        self.addCleanup(mock.stop)
        self.assertEqual(speech.push("", 101, None, incomplete=True), [])
        self.assertEqual(speech.push("𠮷", 102, None), [101, 102])
        self.assertEqual(speech.push("𠮷安", 103, None), [103])
        self.assertEqual([speech.heard_text(i, speech.text) for i in range(4)], ["", "", "𠮷", "𠮷安"])
        self.assertEqual(chat.backend.branches, [])

    def test_branch_restores_after_failed_feature_extraction(self):
        chat = FakeChat()
        speech = SpeechText(chat, StreamingNormalizer())
        mock = patch.object(speech, "_feature", side_effect=chat.feature)
        mock.start()
        self.addCleanup(mock.stop)
        speech.push("12", 103, None)

        def fail(token, step):
            raise RuntimeError("tap failed")

        speech._feature.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "tap failed"):
            speech.finish()
        self.assertEqual(chat.backend.history, [100])


if __name__ == "__main__":
    unittest.main()
