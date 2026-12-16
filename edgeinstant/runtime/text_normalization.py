"""Incremental Chinese and English text normalization for the speech track."""

from dataclasses import dataclass
from datetime import date
import re

import regex


@dataclass(frozen=True)
class SpeechSpan:
    """Speech text aligned to a half-open range of display characters."""

    text: str
    start: int
    end: int
    changed: bool = False


# Numeric atoms and source-character folding.
_HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
_TRANSLATE = str.maketrans("０１２３４５６７８９￥＄％﹪．，：∶／－−＋～＝（）", "0123456789¥$%%.,::/--+~=()")
_MAX_ATOM = 64
_CLAUSE_END = re.compile(r"[。！？!?;；\n]|(?<=[A-Za-z0-9])\.\s")
_RIGHT_SCRIPT = re.compile(rf"(?P<han>{_HAN.pattern})|(?P<latin>[A-Za-z]+)|(?P<stop>[.!?;。！？；\n])")
_LEFT_LATIN_WORD = re.compile(r"""(?<![A-Za-z0-9_])(?:[A-Za-z]{2,}|a|I)[\s"'“”‘’（(:,，：-]*\Z""")
_DASH = r"[-–—~]"
_JOIN = rf"(?:[.,:]|\s*(?:{_DASH}|/)\s*)"
_INTEGER = r"[+-]?[0-9]+"
_CORE = re.compile(rf"({_INTEGER})(?:{_JOIN}{_INTEGER})*")
_OPEN_CORE = re.compile(rf"{_JOIN}[+-]?")
_START_NUM = re.compile(rf"({_INTEGER})")
_PLAIN = r"[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"

# Numbers: cardinal, ordinal, decimal, fraction, percent and interval.
_ZH = "零一二三四五六七八九"
_EN = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ("", "thousand", "million", "billion", "trillion", "quadrillion")
_ZH_SCALES = ("", "万", "亿", "兆", "京")
_CLASSIFIERS = frozenset(
    "个台次张条箱杯瓶小时分秒年天米公里层顿份套件本只双场笔页名位元块度斤颗辆架批轮克百千万亿"
    "人支枚尺寸线座碗碟盘袋盒勺匙把撮滴桶罐根片节粒封盏棵串道幅门扇"
)
_ORDINAL = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}
_ORDINAL_SUFFIX = re.compile(r"(?:st|nd|rd|th)\Z", re.I)
_RANGE = re.compile(rf"({_PLAIN})\s*({_DASH}|:)\s*({_PLAIN})\Z")
_FRACTION = re.compile(r"([0-9]+)\s*/\s*([1-9][0-9]*(?:,[0-9]{3})*)\Z")
_FRACTION_ENDINGS = frozenset({"st", "nd", "rd", "th", "sts", "nds", "rds", "ths"})

# Calendar dates and month names.
_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
)
_MONTH_ABBR = {name[:3] + ".": name for name in _MONTH_NAMES if len(name) > 3}
_MONTH_WORD = rf"\b(?:{'|'.join(_MONTH_NAMES)}|{'|'.join(map(re.escape, _MONTH_ABBR))})"
_MONTH = re.compile(_MONTH_WORD + r"\s+$", re.I)
_DATE_BEFORE_YEAR = re.compile(_MONTH_WORD + r"(?:,|\s+\d{1,2}(?:st|nd|rd|th)?,)\s*$", re.I)
_SLASH_DATE = re.compile(r"(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\Z")
_DATE_LEFT = re.compile(r"(?:日期|定于|截至|\b(?:on|date|dated|due))\s*[:：]?\s*$", re.I)
_DATE = re.compile(r"([0-9]{4})[./-]([0-9]{1,2})[./-]([0-9]{1,2})\Z")

# Clock notation and compact clock fields.
_CLOCK = r"[0-9]{1,2}(?::[0-9]{2}){1,2}"
_MERIDIEM = r"[ap]\.?m\.?"
_CLOCK_END = rf"(?<![\d:]){_CLOCK}(?:\s*{_MERIDIEM})?"
_RANGE_LEFT = re.compile(rf"(?:{_CLOCK_END}|\d[年时点分秒%])\s*$", re.I)
_CLOCK_MARKERS = ("早上", "上午", "中午", "下午", "晚上", "凌晨", "傍晚")
_CLOCK_RANGE = re.compile(rf"({_CLOCK})\s*{_DASH}\s*({_CLOCK})\Z")
_CLOCK_CONTEXT = re.compile(r"\b(?:arriv\w*|depart\w*|leav\w*|train|bus|flight|opens?|closes?)\b[^!?;]*\b(?:at|by)\s*[. ]*$", re.I)

# Phone fields, phone-prefix lists and identifiers.
_FIELD_SPACE = r"""[\s:：.=（(「『“‘"']*"""
_FIELD_GAP = (rf"(?:\s+of (?:the|this) [a-z]+\b)?{_FIELD_SPACE}"
              rf"(?:(?:逐[字位]|从[头左])(?:读|念){_FIELD_SPACE})?"
              rf"(?:(?:是|为|\b(?:is|was|as)\b){_FIELD_SPACE})?")
_FIELD_TERMS = (
    (r"电话(?:号码|号)?|手机(?:号(?:码)?)?|号码|热线|拨打", r"(?:phone|telephone|fax)(?: number)?|call"),
    (r"工单|订单|编号|号码|序列号|邮编|(?:取件|提货|取货|领取|快递|验证|核验)码|口令|柜号|代号|分机(?:号)?|尾号|(?:运单|货|料|部件|参考|型)号|标识符",
     r"job|ticket|serial|pin|id|code|post ?code|number|passcode|model|sku|identifier|room|suite|locker|extension|ext\.?"),
)
_PHONE_CONTEXT, _ID_CONTEXT = (
    re.compile(rf"(?:{cn}|\b(?:{en})\b){_FIELD_GAP}$", re.I) for cn, en in _FIELD_TERMS
)
_SPACE = r"[ \t\u00a0\u202f]"
_PHONE_GROUP_SEP = rf"(?:{_SPACE}*[-–]{_SPACE}*|{_SPACE}+)"
_PHONE_SEP = rf"(?:{_PHONE_GROUP_SEP}|\.)"
_NANP = rf"(?:\(\d{{3}}\)(?:{_PHONE_SEP})?|[2-9]\d{{2}}{_PHONE_SEP})[2-9]\d{{2}}{_PHONE_SEP}\d{{4}}"
_DOMESTIC_PHONE = rf"(?:1{_PHONE_SEP})?{_NANP}|\d{{3}}-\d{{3,4}}-\d{{4}}|0\d{{2,3}}-\d{{7,8}}"
_PHONE_GROUP = r"(?:\(\d{1,5}\)|\d+)"
# The two zero-width joins exclude each other. If both matched at ")(", backtracking would double with every group.
_LABELED_PHONE = rf"{_PHONE_GROUP}(?:(?:{_PHONE_GROUP_SEP}|(?<=\))(?!\()|(?=\()){_PHONE_GROUP})*"
_DIAL_PREFIX = rf"(?:\+{_SPACE}*|00(?:{_PHONE_GROUP_SEP})?|011{_PHONE_GROUP_SEP})"
_DIAL_PREFIX_MATCH = re.compile(_DIAL_PREFIX)
_INTERNATIONAL_PHONE = rf"{_DIAL_PREFIX}{_LABELED_PHONE}"
_PHONE_SHAPE = regex.compile(rf"(?:{_INTERNATIONAL_PHONE}|{_DOMESTIC_PHONE})(?!\d|[.-]\d)")
_PHONE_FIELD = regex.compile(rf"(?:{_INTERNATIONAL_PHONE}|{_DOMESTIC_PHONE}|{_LABELED_PHONE})(?!\d|[.-]\d)")
_PHONE_EXTENSION = regex.compile(
    rf"{_SPACE}*(?:[,;，；]{_SPACE}*)?(?:ext(?:ension)?\.?|x|#|分机(?:号)?|转|轉|内线)"
    rf"{_SPACE}*[:：]?{_SPACE}*(\d+)(?![0-9A-Za-z_])", regex.I
)
_MIN_PHONE_DIGITS = 7
_MAX_PHONE_DIGITS = 15
_PHONE_LABEL = re.compile(r"(?:号段|區號|区号|\b(?:area codes?|phone prefixes))\s*(?:[:：]|为|是|are)?\s*$", re.I)
_PHONE_LIST = re.compile(r"\d{2,5}(?:\s*/\s*\d{2,5})+\Z")

# Currency and unit tables hold lexical forms; regular plurals and SI prefixes
# are derived once so aliases cannot drift from their base symbols.
_CURRENCY = {
    "¥": ("元", "yuan", "yuan"),
    "$": ("美元", "dollar", "dollars"),
    "€": ("欧元", "euro", "euros"),
    "£": ("英镑", "pound", "pounds"),
    "usd": ("美元", "US dollar", "US dollars"),
}
for _code, _symbol, _cn, _en in (
    ("hkd", "HK$", "港元", "Hong Kong"), ("cad", "CA$", "加元", "Canadian"),
    ("aud", "A$", "澳元", "Australian"), ("sgd", "S$", "新加坡元", "Singapore"),
    ("nzd", "NZ$", "新西兰元", "New Zealand"),
):
    _CURRENCY[_code] = _CURRENCY[_symbol.lower()] = (_cn, _en + " dollar", _en + " dollars")
_CURRENCY.update(eur=_CURRENCY["€"], gbp=_CURRENCY["£"], cny=_CURRENCY["¥"])
_CURRENCY["us$"] = _CURRENCY["usd"]
_MONEY_SCALES = dict(hundred="百", thousand="千", million="百万", billion="十亿", trillion="万亿")
_WORD_CURRENCY = {word: currency for currency in (_CURRENCY[key] for key in ("$", "€", "£"))
                  for word in currency[1:]}
_MONEY_CONTEXT = re.compile(r"\b(?:price|cost|fee|pay|paid|balance|budget|payment|salary)\b", re.I)
_UNIT_NAMES = {
    "°": ("度", "degree"), "s": ("秒", "second"), "h": ("小时", "hour"), "min": ("分钟", "minute"),
    "V": ("伏", "volt"), "A": ("安", "amp"), "W": ("瓦", "watt"), "Ah": ("安时", "amp hour"),
    "g": ("克", "gram"), "lb": ("磅", "pound"), "m": ("米", "meter"), "L": ("升", "liter"),
    "B": ("字节", "byte"), "b": ("比特", "bit"), "J": ("焦耳", "joule"), "mol": ("摩尔", "mole"),
    "bp": ("基点", "basis point"), "Hz": ("赫兹", "hertz"),
}
_SI = {"m": ("毫", "milli"), "c": ("厘", "centi"), "k": ("千", "kilo"),
       "M": ("兆", "mega"), "G": ("吉", "giga"), "T": ("太", "tera")}
for _base, _prefixes_for_base in {"V": "m", "A": "m", "W": "kMG", "s": "m", "g": "k", "m": "kcm",
                                 "B": "kMGT", "b": "kMG", "Ah": "m", "J": "k", "L": "m", "Hz": "kMG"}.items():
    for _si in _prefixes_for_base:
        _symbol = (_si.upper() if _base in ("B", "b") else _si) + _base
        _UNIT_NAMES[_symbol] = tuple(a + b for a, b in zip(_SI[_si], _UNIT_NAMES[_base]))
_UNIT_NAMES.update(km=("公里", "kilometer"), lbs=_UNIT_NAMES["lb"], bps=_UNIT_NAMES["bp"])
_UNITS = {symbol: (zh, en, en if symbol.endswith("Hz") else en + "s")
          for symbol, (zh, en) in _UNIT_NAMES.items()}
_UNITS.update({
    "°C": ("摄氏度", "degree Celsius", "degrees Celsius"),
    "°F": ("华氏度", "degree Fahrenheit", "degrees Fahrenheit"),
    "RPM": ("转每分钟", "revolution per minute", "revolutions per minute"),
    "mph": ("英里每小时", "mile per hour", "miles per hour"),
    "G": (" G", "G", "G"), "M": ("兆", "M", "M"),
})
for _base in ("km", "m", "cm", "mm"):
    for _power, _prefixes in (("2", ("平方", "square ", "square ")), ("3", ("立方", "cubic ", "cubic "))):
        _names = tuple(mod + name for mod, name in zip(_prefixes, _UNITS[_base]))
        _UNITS[_base + _power] = _UNITS[_base + "^" + _power] = _names
_DENOMINATORS = ("s", "h", "min", "mol", "kg", "L", "m", "km", "m2", "km2", "m^2", "km^2")
_UNIT_FORMS = (set(_UNITS) - {"M", "B", "b"}) | {"/" + unit for unit in _DENOMINATORS}
_UNIT_FORMS.update(f"{unit}/{den}" for unit in _UNITS.keys() - {"B", "b"} for den in _DENOMINATORS)
_CHINESE_UNIT_FORMS = _UNIT_FORMS | {"M"}
_UNIT_WORD = r"(?:(?:km|cm|mm|m)\^?[23]|℃|°[A-Za-z]?|[A-Za-z]+)"
_UNIT_SUFFIX = re.compile(rf"{_UNIT_WORD}?(?:/{_UNIT_WORD}?)?")
_WRITTEN_UNITS = {name for names in _UNITS.values() for name in names[1:]}
_WRITTEN_UNITS.update(word for base in ("day", "week", "month", "year") for word in (base, base + "s"))
_QUANTITY_FORMS = _CHINESE_UNIT_FORMS | _WRITTEN_UNITS | {"percent", "per cent", "feet", "inches"}
_QUANTITY_AHEAD = regex.compile(
    rf"(?:{'|'.join(map(re.escape, sorted(_QUANTITY_FORMS, key=lambda form: (-len(form), form))))})(?![A-Za-z0-9_])",
    regex.I,
)
_COMPOUND_LENGTH = regex.compile(
    rf"(?P<meters>\d+){_SPACE}*(?P<unit>m|米)"
    rf"(?:{_SPACE}*(?P<cm>\d{{1,2}}){_SPACE}*(?P<cm_unit>cm|厘米)"
    rf"|(?P<implicit>\d{{2}}))(?![0-9A-Za-z_])"
)

# Ratios and scores. Context narrows the meaning of slash, colon and hyphen.
_SPORT_LEFT = re.compile(
    r"(?:比分(?:为|以|是)?|战绩(?:为|是)?|打成|\b(?:score(?:\s+(?:is|was|of))?|scored|tied|won|lost)\b)\s*[:：]?\s*$",
    re.I,
)
_SPORT_RIGHT = ("击败", "戰勝", "战胜", "战平", "戰平", "淘汰", "领先", "落后", "不敌", "落敗", "险胜")
_RATIO_LEFT = re.compile(r"(?:(?:比例|配比|赔率)(?:为|是)?|\b(?:ratio|odds)(?:\s+(?:of|is))?)\s*[:：]?\s*$", re.I)
_RATIO_INTERVAL = re.compile(rf"({_PLAIN}):({_PLAIN})\s*{_DASH}\s*({_PLAIN})\Z")
_SPLIT_CONTEXT = re.compile(r"分[成配]|平分|占比|配比|\b(?:split|shar(?:e|es|ing)|mix|allocation|breakdown|contribution)\b", re.I)
_SPLIT_RIGHT = ("split", "evenly", "rule", "mix", "分成", "分配", "平分", "配比", "原则", "法则")
_COUNT_RATIO = re.compile(r"\b(?:went|finished|completed|made|hit|converted|attempts?)\s+$", re.I)
_AVAILABILITY_LEFT = re.compile(
    r"(?:营业|开放|运行|服务|\b(?:open|operat(?:es?|ing)|runs?|available|availability))\s*$", re.I
)
_MATH_CONTEXT = re.compile(r"计算|除以|分数|分子|分母|\b(?:math|calculate|divide|fraction|numerator|denominator)\b", re.I)
_RATING = re.compile(rf"({_PLAIN})\s*/\s*({_PLAIN})\Z")
_RATING_CONTEXT = re.compile(
    r"评分|评级|打分|得分|满分|成绩|评价|评审|评委|总分|(?:考试|最终)分数|分数(?:为|是|[:：])\s*$"
    r"|\b(?:score[ds]?|rat(?:e[ds]?|ings?)|grade[ds]?)\b"
    r"|\b(?:give|gave)\s+(?:it|this|that)(?:\s+an?)?\s*$", re.I
)
_RATING_UNIT = re.compile(r"分(?!钟|米|贝|之)|星(?!期|座|球)")

# Years, seasons and fiscal shorthand.
_HISTORICAL_YEAR = 1000
_CURRENT_CENTURY = 2000
_NEXT_CENTURY = _CURRENT_CENTURY + 100
_LAST_SEASON_YEAR = _NEXT_CENTURY + 99
_YEAR = rf"(?:1[0-9]|{_CURRENT_CENTURY // 100})[0-9]{{2}}"
_YEAR_LEFT = re.compile(r"\b(?:in|since|during|until|from|through|year|by|before|after|between|FY)\s+$", re.I)
_YEAR_EVENTS = ("出版", "成立", "建成", "開通", "开通", "首映", "上映", "诞生", "去世", "发生")
_EVENT_NAME = re.compile(rf"{_HAN.pattern}*?(?:奥运会|奧運會|冬奥会|冬奧會|残奥会|亚运会|亞運會|世界杯|世锦赛|全运会|博览会|峰会)")
_SEASON_LEFT = re.compile(r"(?:赛季|賽季|马季|球季|財年|财年|\b(?:season|harvest|fiscal year|FY))\s*[:：]?\s*$", re.I)
_ERA = re.compile(r"(?:公元前|[年岁]间|(?:历史|时间)跨度)\s*[（(]?\s*$")
_TITLE_SUFFIX = re.compile(r"《[^《》]*[^《》\d\s]\s*$")
_SEASON_RIGHT = ("赛季", "賽季", "马季", "馬季", "球季", "财年", "财政年", "season", "fiscal year")
_YEAR_LABELS = ("fiscal year", "calendar year")
_YEAR_RIGHT = re.compile(rf"\s+(?:{'|'.join(_YEAR_LABELS)})\b", re.I)
_YEAR_RANGE_END = regex.compile(rf"(?:到|至)\s*{_YEAR}\s*年")
_DECADE_MODIFIER = re.compile(r"\b(?:early|mid|late)\s*$", re.I)
_DECADE_ARTICLE = re.compile(r"\bthe\s*$", re.I)
_DECADE = regex.compile(r"(?P<value>[0-9]{3}0|['’]?[0-9]0)['’]?s(?![A-Za-z0-9_@])", regex.I)


# Version and code labels.
_MODEL_PREFIX = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,}\s+$")
_MODEL_NOUNS = ("电脑", "型号", "机型", "系列", "型")
_CODE_LABEL = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9]*[-_])*[A-Za-z]+_?$")
_VERSION_FIELD = re.compile(rf"(?:版本(?:号)?|\b(?:version|ver\.?|release|build)){_FIELD_GAP}$", re.I)
_IP_FIELD = re.compile(rf"(?<![A-Za-z0-9])(?:IP(?:v4)?(?:\s*(?:地址|address))?|服务器地址|网络地址){_FIELD_GAP}$", re.I)
_ERROR_FIELD = re.compile(rf"(?:错误码|\berror code){_FIELD_GAP}$", re.I)
_DOTTED = re.compile(r"\d+(?:\.\d+)*")
_PRERELEASE_STAGE = r"(?:alpha|beta|rc|preview|pre|dev)"
_PRERELEASE_ID = r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
_PRERELEASE_TAG = rf"(?P<tag>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)"
_PRERELEASE = regex.compile(
    rf"(?:-(?=[A-Za-z0-9])|(?={_PRERELEASE_STAGE}\d)){_PRERELEASE_TAG}", regex.I
)
_NAMED_PRERELEASE = regex.compile(rf"-?(?={_PRERELEASE_STAGE}(?![A-Za-z])){_PRERELEASE_TAG}", regex.I)

# Written terminology and lexical symbols.
_ABBREVIATIONS = {"Mr.": "Mister", "Mrs.": "Missus", "Dr.": "Doctor", "Gov.": "Governor",
                  "Prof.": "Professor", "Jr.": "Junior", "Sr.": "Senior", "a.m.": "AM", "p.m.": "PM"}
_SYMBOLS = {
    "×": ("乘", "times"), "÷": ("除以", "divided by"), "=": ("等于", "equals"),
    "≤": ("小于等于", "less than or equal to"), "≥": ("大于等于", "greater than or equal to"),
    "&le;": ("小于等于", "less than or equal to"), "&ge;": ("大于等于", "greater than or equal to"),
    "&": ("和", "and"),
}

# Addresses are read as one span, since the first dot may precede the @ or
# the domain suffix that identifies the token.
_MAX_ADDRESS = 4 * _MAX_ATOM
_ADDRESS_START = re.compile(r"[A-Za-z0-9_]")
_ADDRESS_TOKEN = re.compile(r"[A-Za-z0-9_!$%&'*+.=?@:/#~\-]+")
_HOST_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_DOMAIN = rf"(?:{_HOST_LABEL}\.)+[A-Za-z]{{2,}}"
_MAIL_LOCAL = r"[A-Za-z0-9_!$%&'*+=?~\-]+"
_EMAIL_ADDRESS = re.compile(rf"{_MAIL_LOCAL}(?:\.{_MAIL_LOCAL})*@{_DOMAIN}\Z")
_WEB_ADDRESS = re.compile(
    rf"(?P<scheme>https?://|ftp://)?(?P<host>{_DOMAIN})(?::\d+)?(?P<tail>[/#?].*)?\Z", re.I
)
_BARE_WEB_SUFFIXES = frozenset(
    "ai app au biz ca cn co com de dev edu fr gov info io jp me mil net online org site store tech uk us xyz".split()
)
_ADDRESS_MARKS = {
    ".": ("点", "dot"), "@": ("艾特", "at"), "/": ("斜杠", "slash"),
    ":": ("冒号", "colon"), "-": ("连字符", "hyphen"), "_": ("下划线", "underscore"),
    "+": ("加号", "plus"), "?": ("问号", "question mark"), "=": ("等号", "equals"),
    "&": ("和", "and"), "#": ("井号", "hash"), "%": ("百分号", "percent"),
    "!": ("感叹号", "exclamation mark"), "$": ("美元符号", "dollar sign"), "*": ("星号", "asterisk"),
    "'": ("撇号", "apostrophe"), "~": ("波浪号", "tilde"),
}
_ADDRESS_PARTS = re.compile(r"[A-Za-z]+|[0-9]+|.")
_ADDRESS_WORD = re.compile(r"([b-df-hj-np-tv-xz]*)([aeiouy].*?)([b-df-hj-np-tv-xz]*)\Z", re.I)
_WORD_ONSETS = frozenset(
    "bl br ch cl cr dr dw fl fr gl gr kn ph pl pr qu rh sc scr sh sk sl sm sn sp spl spr st str sw th thr tr tw wh wr".split()
)
_LONG_CODAS = frozenset("ght lch ldt lft lth mpt nct nch nds ngs nks nth rch rds rld rks rms rth rst rts xts".split())
_ADDRESS_INITIALISMS = frozenset({"api", "ftp", "http", "https", "www"})
_ADDRESS_PREFIXES = ("https://", "http://", "ftp://", "www.")
_ADDRESS_CUE = re.compile(
    r"""(?:\b(?:visit|website|url|link|email|e-mail|write to|send to)\b|网址|链接|邮箱|邮件发到|打开|访问)[\s:："“'‘]*\Z""",
    re.I,
)


def _address_word(part):
    """Keep word-shaped labels together and spell initialisms and invalid clusters."""
    word = part.lower()
    match = _ADDRESS_WORD.fullmatch(word)
    if len(word) < 3 or word in _ADDRESS_INITIALISMS or not match:
        return False
    onset, nucleus, coda = match.groups()
    return ((len(onset) < 2 or onset in _WORD_ONSETS)
            and (len(coda) < 3 or coda in _LONG_CODAS)
            and (nucleus[0] != "y" or not coda or coda in {"m", "s", "th", "nc"}))


def _read_address(token, zh):
    words = []
    for part in _ADDRESS_PARTS.findall(token):
        if part in _ADDRESS_MARKS:
            words.append(_ADDRESS_MARKS[part][0 if zh else 1])
        elif part.isdecimal():
            words.append(_digits(part, zh))
        elif _address_word(part):
            words.append(part)
        else:
            words.extend(part)
    # Spaces keep Latin labels and spoken letters distinct in both languages.
    return " ".join(words)


def _address_at(text, final, *, plain_words_ready=False):
    """Return an address, empty on mismatch, or None while its token is open."""
    digits = _START_NUM.match(text, 0, _MAX_ATOM + 1)
    if digits and digits.end() > _MAX_ATOM:
        return ""
    match = _ADDRESS_TOKEN.match(text, 0, _MAX_ADDRESS + 1)
    if not match or match.end() > _MAX_ADDRESS:
        return ""
    token = match[0].rstrip(".!?:'")
    if match.end() == len(text) and not final:
        # A numeric atom with a completed percent sign is already unambiguous.
        if token.endswith("%") and re.fullmatch(_PLAIN, token[:-1]):
            return ""
        if plain_words_ready:
            prefix = match[0].lower()
            if not (any(p.startswith(prefix) or prefix.startswith(p) for p in _ADDRESS_PREFIXES)
                    or any(mark in token for mark in ".@/")):
                return ""
        return None
    if _EMAIL_ADDRESS.fullmatch(token):
        return token
    if web := _WEB_ADDRESS.fullmatch(token):
        host = web["host"].lower()
        if web["scheme"] or host.startswith("www.") or host.rsplit(".", 1)[-1] in _BARE_WEB_SUFFIXES:
            return token
    return ""

# Scanner lookup tables for incomplete prefixes and suffixes.
_EN_SUFFIXES = _UNIT_FORMS | set(_WORD_CURRENCY) | _FRACTION_ENDINGS
_PREFIXES = ("err-", "v", *_CURRENCY)
_INLINE_PREFIXES = tuple(p for p in _CURRENCY if not p[0].isascii() or not p[0].isalpha())
_LEADING_FORMS = (*_PREFIXES, *_SYMBOLS, *_MONTH_ABBR, *_ABBREVIATIONS)
_START = frozenset("0123456789(+-–—~.'’" + "".join(x[0] + x[0].upper() for x in _LEADING_FORMS))
def _prefixes(forms):
    return {form[:end] for form in forms for end in range(1, len(form) + 1)}


_SUFFIX_TABLES = tuple((forms, _prefixes(forms)) for forms in (_EN_SUFFIXES, _CHINESE_UNIT_FORMS, _MONEY_SCALES))
_FOLDED_SUFFIXES = {"b", "bp", "bps", "st", "nd", "rd", "th"}
_DOTTED_MONTHS = {word.lower(): name for word, name in _MONTH_ABBR.items()}
_SUFFIX_HINTS = (
    ("en", re.compile(rf"{_CLOCK}(?:\s*{_DASH}\s*{_CLOCK})?"), ("am", "pm", "a.m", "p.m")),
    ("zh", _RANGE, _SPORT_RIGHT + _SPLIT_RIGHT),
    ("en", _RANGE, _SPLIT_RIGHT),
    ("", re.compile(r".*/.*"), _SEASON_RIGHT + tuple("年" + word for word in _SEASON_RIGHT) + _SPLIT_RIGHT + ("拍",)),
    ("en", re.compile(_YEAR), _YEAR_LABELS),
    ("zh", re.compile(_YEAR), _YEAR_EVENTS),
    ("en", re.compile(rf"(?=.*\.){_PLAIN}"), ("percent",)),
    ("zh", re.compile(r"[48]00"), ("电话", "热线")),
)


def _prefix_at(text, forms, waiting):
    """An empty match means no form; None means the form may extend."""
    for form in forms:
        if text.startswith(form):
            return form
        if waiting and form.startswith(text):
            return None
    return ""


def _possible_suffix(core, tail, zh, context):
    lang = "zh" if zh else "en"
    for scope, syntax, words in _SUFFIX_HINTS:
        if scope in ("", lang) and syntax.fullmatch(core):
            return any(word.startswith(tail) for word in words)
    return bool(zh and len(core) >= 3 and core.isdecimal() and _MODEL_PREFIX.search(context)
                and any(word.startswith(tail) for word in _MODEL_NOUNS))


def _unit_suffix(rest, prefix, zh, attached, context, core, waiting):
    tail = rest.lstrip()
    padding = len(rest) - len(tail)
    if tail.startswith("%") and not prefix:
        return "%", padding + 1
    if (prefix and prefix not in _CURRENCY) or (not prefix and attached):
        return "", 0
    forms, prefixes = _SUFFIX_TABLES[2 if prefix else int(zh)]
    token = _UNIT_SUFFIX.match(tail)[0]
    label = token.replace("℃", "°C")
    if prefix or label.lower() in _FOLDED_SUFFIXES:
        label = label.lower()
    if waiting:
        partial = label in prefixes or not (prefix or zh) and label.lower() in {"s", "n", "r", "t"}
        if partial and tail == token or not prefix and tail.endswith("^") and tail + "2" in forms:
            return None
    if label in _FRACTION_ENDINGS and not (_ORDINAL_SUFFIX.fullmatch(label) or _FRACTION.fullmatch(core)):
        return "", 0
    if label in _CURRENCY["£"][1:] and not _MONEY_CONTEXT.search(context):
        return "", 0
    if label in forms and tail[len(token):len(token) + 1] != "@":
        return label, padding + len(token)
    return "", 0


def _quantity_ahead(rest, waiting):
    """Detect a following unit without committing an incomplete Latin word."""
    tail = rest.lstrip()
    if tail[:1] in _CLASSIFIERS or tail.startswith("%"):
        return True
    if waiting and tail and _QUANTITY_AHEAD.fullmatch(tail, partial=True):
        return None
    return bool(_QUANTITY_AHEAD.match(tail))


def _digits(value, zh):
    words = _ZH if zh else _EN
    return ("" if zh else " ").join(words[int(char)] for char in value)


def _cardinal(n, zh, *, liang=True):
    if not zh:
        if n < 20:
            return _EN[n]
        if n < 100:
            tens, ones = divmod(n, 10)
            return _TENS[tens] + (f"-{_EN[ones]}" if ones else "")
        scale = (len(str(n)) - 1) // 3
        if scale >= len(_SCALES):
            return _digits(str(n), False)
        base = 1000 ** scale if scale else 100
        high, rest = divmod(n, base)
        name, join = (_SCALES[scale], " ") if scale else ("hundred", " and ")
        return _cardinal(high, False) + " " + name + (join + _cardinal(rest, False) if rest else "")
    if n < 10 or n >= 10000 ** len(_ZH_SCALES):
        return _digits(str(n), True)

    words, previous = "", None
    for exponent in range((len(str(n)) - 1) // 4, -1, -1):
        group, n = divmod(n, 10000 ** exponent)
        if not group:
            continue
        if previous is not None and (group < 1000 or previous - exponent > 1):
            words += "零"
        part = ""
        for place, unit in zip((1000, 100, 10, 1), ("千", "百", "十", "")):
            digit, group = divmod(group, place)
            if digit:
                two = liang and digit == 2 and previous is None and (
                    place == 1000 or not part and (place == 100 or place == 1 and exponent))
                part += ("两" if two else _ZH[digit]) + unit
            elif part and group and not part.endswith("零"):
                part += "零"
        if previous is None and part.startswith("一十"):
            part = part[1:]
        words += part + _ZH_SCALES[exponent]
        previous = exponent
    return words


def _ordinal(n):
    head, tail = re.fullmatch(r"(.*?)([a-z]+)", _cardinal(n, False)).groups()
    return head + _ORDINAL.get(tail, tail[:-1] + "ieth" if tail.endswith("y") else tail + "th")


def _year(n):
    high, low = divmod(n, 100)
    if _CURRENT_CENTURY <= n < _NEXT_CENTURY and low >= 10:
        return _cardinal(high, False) + " " + _cardinal(low, False)
    if _HISTORICAL_YEAR <= n < _CURRENT_CENTURY:
        tail = (" oh " if low < 10 else " ") + _cardinal(low, False) if low else " hundred"
        return _cardinal(high, False) + tail
    return _cardinal(n, False)


def _decade_at(text, left, waiting, allow_unlabeled):
    modified = bool(_DECADE_MODIFIER.search(left))
    if not modified and not allow_unlabeled:
        return ()
    start = len(text) - len(text[1:].lstrip()) if modified and text.startswith(("-", "–")) else 0
    candidate = text[start:]
    if waiting and _DECADE.fullmatch(candidate, partial=True):
        return None
    match = _DECADE.match(candidate)
    if not match:
        return ()
    value = match["value"]
    if len(value) == 2 and not (modified or _DECADE_ARTICLE.search(left)):
        return ()
    word = _year(int(value.lstrip("'’")))
    plural = word[:-1] + "ies" if word.endswith("y") else word + "s"
    return start + match.end(), (" " if start else "") + plural


def _number(value, zh, *, two=False, liang=True, identifier=False, quantity=False, oh=False):
    sign = {"-": "负" if zh else "minus ", "+": "正" if zh else "plus "}.get(value[:1], "")
    integer, dot, fraction = value.lstrip("+-").replace(",", "").partition(".")
    if not dot and (identifier or not quantity and integer.startswith("0")):
        return sign + _digits(integer, zh)
    amount = int(integer)
    if zh and amount == 2 and not dot and two:
        return sign + "两"
    words = _cardinal(amount, zh, liang=liang)
    if dot:
        decimals = _digits(fraction, zh)
        words += ("点" if zh else " point ") + (decimals.replace("zero", "oh") if oh and not zh else decimals)
    return sign + words


def _clock(core, zh, following):
    hour, minute, *seconds = map(int, core.split(":"))
    second = seconds[0] if seconds else 0
    if hour > 24 or hour == 24 and (minute or second) or max(minute, second) >= 60:
        return None
    hours, minutes = _cardinal(hour, zh), _cardinal(minute, zh)
    if zh:
        lead = ("两" if hour == 2 else hours) + "点"
        tail = ("零" if 0 < minute < 10 else "") + minutes + "分" if minute or seconds else ""
        return lead + tail + (_cardinal(second, zh) + "秒" if seconds else "")
    if minute or seconds:
        return hours + (" oh " if minute < 10 else " ") + minutes + (
            f" and {_cardinal(second, False)} seconds" if seconds else "")
    ending = " hundred" if hour > 12 else " o'clock"
    return hours if re.match(rf"\s*{_MERIDIEM}\b", following, re.I) else hours + ending


def _quantity(words, suffix, zh, singular):
    base, slash, denominator = suffix.partition("/")
    index = 0 if zh else 1 if singular else 2
    unit = _UNITS[base][index] if base else ""
    if slash:
        rate = _UNITS[denominator][0 if zh else 1]
        if zh and denominator == "s" and base.endswith(("B", "b")):
            return "每" + rate + words + unit
        words += ("" if zh or not unit else " ") + unit
        return words + ("每" if zh else " per ") + rate
    return words + ("" if zh else " ") + unit


def _currency_words(words, currency, values, scale, zh):
    cn, singular, plural = currency
    sep = "" if zh else " "
    if scale:
        return words + sep + (_MONEY_SCALES[scale] if zh else scale) + sep + (cn if zh else plural)
    if zh:
        return words + cn
    if len(values) != 1:
        return words + " " + plural
    core = values[0].replace(",", "")
    unit = singular if abs(float(core)) == 1 else plural
    integer, point, fraction = core.lstrip("+-").partition(".")
    if not point or len(fraction) > 2 or singular == "yuan":
        return words + " " + unit
    sign = {"-": "minus ", "+": "plus "}.get(core[:1], "")
    major, minor = int(integer), int(fraction.ljust(2, "0"))
    amount = _cardinal(major, False) + " " + (singular if major == 1 else plural)
    if not minor:
        return sign + amount
    if singular == "pound":
        minor_unit = "penny" if minor == 1 else "pence"
    else:
        minor_unit = "cent" if minor == 1 else "cents"
    fraction = _cardinal(minor, False) + " " + minor_unit
    return sign + (amount + " and " if major else "") + fraction


@dataclass(frozen=True, slots=True)
class _Phrase:
    core: str
    prefix: str
    suffix: str
    left: str
    following: str
    zh: bool
    attached: bool
    right: str
    bare: bool
    interval: re.Match | None
    quantity: bool
    version_tag: str = ""


def _ipv4(parts):
    return len(parts) == 4 and all(len(part) <= 3 and int(part) <= 255 for part in parts)


def _is_version(core, prefix, left):
    if prefix:
        return prefix == "v"
    parts = core.split(".")
    return len(parts) >= 2 and bool(
        _VERSION_FIELD.search(left) or len(parts) >= 3 and not (_ipv4(parts) or _DATE.fullmatch(core))
    )


def _version_tag_words(tag, zh):
    words = []
    for part in re.findall(r"[A-Za-z]+|\d+", tag):
        if part.isdecimal():
            words.append(_number(part, zh, liang=False))
        elif part.lower() == "rc":
            words.append("候选版" if zh else "release candidate")
        else:
            words.append(part)
    return " ".join(words)


def _version_or_code(p):
    if p.prefix == "err-":
        label = "" if _ERROR_FIELD.search(p.left) else ("错误码" if p.zh else "error ")
        return label + _digits(p.core, p.zh) if p.core.isdecimal() else None
    if _DOTTED.fullmatch(p.core):
        parts = p.core.split(".")
        labeled = bool(_VERSION_FIELD.search(p.left))
        version = p.version_tag or (p.prefix == "v" or p.bare) and _is_version(p.core, p.prefix, p.left)
        ip = p.bare and not version and _ipv4(parts)
        if version or ip:
            prefix = ("版本" if p.zh else "version ") if p.prefix and not labeled else ""
            sep = "点" if p.zh else " dot " if ip else " point "
            spell = ip and p.zh and _IP_FIELD.search(p.left)
            words = prefix + sep.join(_number(part, p.zh, liang=False, identifier=spell) for part in parts)
            return words + " " + _version_tag_words(p.version_tag, p.zh) if p.version_tag else words
    if p.bare and re.fullmatch(r"[0-9]+(?:-[0-9]+){2,}", p.core):
        return ("" if p.zh else "-").join(_digits(part, p.zh) for part in p.core.split("-"))
    return None


def _date_phrase(p):
    if p.bare and not p.version_tag and not _VERSION_FIELD.search(p.left):
        year, month, day = None, None, None
        if match := _DATE.fullmatch(p.core):
            year, month, day = map(int, match.groups())
        elif (match := _SLASH_DATE.fullmatch(p.core)) and not (
            _MATH_CONTEXT.search(p.left) or _COUNT_RATIO.search(p.left) or _SPLIT_CONTEXT.search(p.left)
            or _RATIO_LEFT.search(p.left) or _PHONE_LABEL.search(p.left) or _SEASON_LEFT.search(p.left)
            or _AVAILABILITY_LEFT.search(p.left)
        ):
            # For two fields, use date context, zero padding or a day above the
            # month range. Otherwise preserve the ordinary slash reading.
            month, day = map(int, match.groups()[:2])
            if match[3]:
                year = int(match[3])
            elif day <= len(_MONTH_NAMES) and not (
                _DATE_LEFT.search(p.left) or any(field.startswith("0") for field in match.groups()[:2])
            ):
                month = None
        if month is not None:
            try:
                date(year if year is not None else _CURRENT_CENTURY, month, day)
            except ValueError:
                return None
            if p.zh:
                lead = _digits(str(year), True) + "年" if year is not None else ""
                return lead + f"{_cardinal(month, True)}月{_cardinal(day, True)}日"
            tail = f", {_year(year)}" if year is not None else ""
            return f"{_MONTH_NAMES[month - 1]} {_ordinal(day)}" + tail
    if not p.zh and not p.prefix and p.core.isdecimal():
        day = int(p.core)
        if _ORDINAL_SUFFIX.fullmatch(p.suffix) or p.bare and 1 <= day <= 31 and _MONTH.search(p.left):
            return _ordinal(day)
    return None


def _phone_at(text, left, waiting):
    if _VERSION_FIELD.search(left):
        return ()
    labeled = bool(_PHONE_CONTEXT.search(left))
    # Keep dates, versions and ratios in their own parsers when there is no
    # telephone label or recognizable telephone structure.
    pattern = _PHONE_FIELD if labeled else _PHONE_SHAPE
    if waiting and pattern.fullmatch(text.rstrip(), partial=True):
        return None
    match = pattern.match(text)
    if not match:
        return ()
    body = match[0]
    prefix = _DIAL_PREFIX_MATCH.match(body)
    subscriber = body[prefix.end():] if prefix else body
    if not _MIN_PHONE_DIGITS <= len(re.sub(r"\D", "", subscriber)) <= _MAX_PHONE_DIGITS:
        return ()
    tail = text[match.end():]
    quantity = _quantity_ahead(tail, waiting)
    if quantity is None:
        return None
    if quantity:
        return ()
    if waiting and _PHONE_EXTENSION.fullmatch(tail.rstrip(), partial=True):
        return None
    if extension := _PHONE_EXTENSION.match(tail):
        return match.end() + extension.end(), body, extension[1]
    if re.match(r"[A-Za-z_]", tail):
        return ()
    return match.end(), body, ""


def _read_phone(body, extension, zh):
    sign = ("加" if zh else "plus ") if body.startswith("+") else ""
    words = sign + _digits(re.sub(r"\D", "", body), zh)
    if extension:
        words += ("分机" if zh else " extension ") + _digits(extension, zh)
    return words


def _read_compound_length(match, zh):
    meters, centimeters = int(match["meters"]), int(match["cm"] or match["implicit"])
    values = ((meters, "m"), (centimeters, "cm"))
    return ("" if zh else " ").join(
        _quantity("两" if zh and value == 2 else _cardinal(value, zh), unit, zh, value == 1)
        for value, unit in values
    )


def _phone_or_identifier(p):
    core, zh = p.core, p.zh
    label = _CODE_LABEL.search(p.left) if p.attached else None
    if label and re.fullmatch(r"-?\d+(?:-\d+)*", core):
        tagged = _ID_CONTEXT.search(p.left[:label.start()])
        separated = core.startswith("-") and label[0].isupper()
        if tagged or separated or any(c in label[0] for c in "-_") or core.isdecimal():
            return _identifier(core.lstrip("-").replace("-", ""), p)
    if p.quantity:
        return None
    if _PHONE_LABEL.search(p.left) and (core.isdecimal() or _PHONE_LIST.fullmatch(core)):
        return ("、" if zh else ", ").join(_digits(group.strip(), zh) for group in core.split("/"))
    digits = re.sub(r"[-+–\s]", "", core)
    if digits.isdecimal():
        phone = zh and re.fullmatch(r"(?:1[3-9][0-9]{9}|[48]00[0-9]{7})", digits)
        if phone or zh and digits in {"400", "800"} and p.following.startswith(("电话", "热线")):
            return _read_phone(core, "", zh)
    named_model = zh and _MODEL_PREFIX.search(p.left) and p.right.startswith(_MODEL_NOUNS)
    if core.isdecimal() and (not zh and p.attached or _ID_CONTEXT.search(p.left)
                            or len(core) >= 3 and named_model):
        return _identifier(core, p)
    return None


def _identifier(digits, p):
    words = _number(digits, p.zh, identifier=True)
    return (" " + words + (" " if re.match(r"[A-Za-z]", p.following) else "")
            if not p.zh and p.attached else words)


def _time_phrase(p):
    match = _CLOCK_RANGE.fullmatch(p.core)
    if match:
        left = _clock(match[1], p.zh, "")
        right = _clock(match[2], p.zh, p.following)
        if left and right:
            return ("到" if p.zh else " to ").join((left, right))
    if re.fullmatch(_CLOCK, p.core) and not (_SPORT_LEFT.search(p.left) or _RATIO_LEFT.search(p.left)):
        return _clock(p.core, p.zh, p.following)
    compact = (not p.zh and not p.quantity and _CLOCK_CONTEXT.search(p.left)
               and re.fullmatch(r"(?:[01][0-9]|2[0-3])[0-5][0-9]", p.core))
    return _clock(p.core[:2] + ":" + p.core[2:], False, p.following) if compact else None


def _ratio_or_score(p):
    zh = p.zh
    ratio = "比" if zh else " to "
    split = _SPLIT_CONTEXT.search(p.left) or p.right.lower().startswith(_SPLIT_RIGHT)
    if match := _RATIO_INTERVAL.fullmatch(p.core):
        a, b, end = (_number(part, zh) for part in match.groups())
        return a + ratio + b + ("到" if zh else " to ") + end
    if match := p.interval:
        a, op, b = match.groups()
        digits = a.isdecimal() and b.isdecimal()
        score = _SPORT_LEFT.search(p.left) or zh and p.right.startswith(_SPORT_RIGHT)
        if op == ":" or score and digits and max(len(a), len(b)) <= 3:
            return ratio.join((_number(a, zh), _number(b, zh)))
        if split and digits and int(a) + int(b) == 100:
            return ("比" if zh else " ").join((_number(a, zh), _number(b, zh)))
    if match := _FRACTION.fullmatch(p.core):
        a, b = (int(part.replace(",", "")) for part in match.groups())
        words = _cardinal(a, zh), _cardinal(b, zh)
        if zh and p.right.startswith("拍"):
            return "".join(words)
        if not zh and a <= b and _COUNT_RATIO.search(p.left):
            return " of ".join(words)
        if _RATIO_LEFT.search(p.left):
            return ratio.join(words)
        if not _MATH_CONTEXT.search(p.left):
            if _AVAILABILITY_LEFT.search(p.left) and 1 <= a <= 24 and 1 <= b <= 7:
                return f"每天{words[0]}小时、每周{words[1]}天" if zh else " ".join(words)
            if a + b == 100 and (split or a == b):
                return ("比" if zh else " ").join(words)
    return None


def _rating_phrase(p):
    match = _RATING.fullmatch(p.core)
    if not match or _RATIO_LEFT.search(p.left) or _SPLIT_CONTEXT.search(p.left):
        return None
    labeled = _RATING_CONTEXT.search(p.left)
    unit = _RATING_UNIT.match(p.right)
    decimal_score = "." in match[1] and not p.right.startswith(("分", "星"))
    if not labeled and (_MATH_CONTEXT.search(p.left) or not (unit or decimal_score)):
        return None
    rating, maximum = (float(value.replace(",", "")) for value in match.groups())
    if not 0 <= rating <= maximum or maximum <= 0:
        return None
    value, scale = (_number(field, p.zh) for field in match.groups())
    if p.zh:
        mark = unit[0] if unit else "分"
        return f"{value}{mark}（满分{scale}{mark}）"
    return f"{value} out of {scale}"


def _year_or_season(p):
    core, zh = p.core, p.zh
    if not p.bare:
        return None
    if match := p.interval:
        a, _, b = match.groups()
        if zh and (p.right.startswith("年") or _ERA.search(p.left)):
            if all(re.fullmatch(_YEAR, year) for year in (a, b)):
                return "到".join(_digits(year, True) for year in (a, b))
    if match := re.fullmatch(r"(\d{2}|\d{4})\s*/\s*(\d{2}|\d{4})", core):
        after = p.right.lower().removeprefix("年")
        if after.startswith(_SEASON_RIGHT) or _SEASON_LEFT.search(p.left):
            a, b = map(int, match.groups())
            a += _CURRENT_CENTURY if len(match[1]) == 2 else 0
            if len(match[2]) == 2:
                b += (a // 100 + (b < a % 100)) * 100
            if _HISTORICAL_YEAR <= a <= b <= _LAST_SEASON_YEAR:
                return ("至".join(_digits(str(x), True) for x in (a, b)) if zh else
                        " to ".join(_year(x) for x in (a, b)))
    if not re.fullmatch(_YEAR, core):
        return None
    if zh:
        year = p.right.startswith(("年", *_YEAR_EVENTS)) or _YEAR_RANGE_END.match(p.right)
        event = p.right[:1] not in _CLASSIFIERS and _EVENT_NAME.match(p.right)
        title = p.right.startswith("》") and _TITLE_SUFFIX.search(p.left)
        return _digits(core, True) if year or event or title else None
    if p.quantity:
        return None
    context = _MONTH.search(p.left) or _DATE_BEFORE_YEAR.search(p.left) or _YEAR_RIGHT.match(p.following)
    if (context or _YEAR_LEFT.search(p.left) or _DECADE_MODIFIER.search(p.left)
            or p.following.startswith(".") and p.left.rstrip().endswith(",")):
        return _year(int(core))
    return None


def _quantity_phrase(p):
    """Render a cardinal, interval, fraction or amount with its shared suffix."""
    money = _CURRENCY.get(p.prefix) or _WORD_CURRENCY.get(p.suffix)
    if p.prefix and not money:
        return None
    fraction = _FRACTION.fullmatch(p.core) if p.bare or p.suffix in _FRACTION_ENDINGS else None
    if fraction:
        a, b = (int(part.replace(",", "")) for part in fraction.groups())
        if (a > b or a + b == 100) and not (p.suffix or _MATH_CONTEXT.search(p.left)):
            return _spell_slashes(fraction.groups(), p.zh)
        if p.zh:
            return _cardinal(b, True) + "分之" + _cardinal(a, True)
        special = {2: ("half", "halves"), 4: ("quarter", "quarters")}
        denominator = special[b][a != 1] if b in special else _ordinal(b) + ("s" if a != 1 else "")
        return _cardinal(a, False) + " " + denominator
    if p.bare and "/" in p.core:
        parts = [part.strip() for part in p.core.split("/")]
        if all(part.isdecimal() for part in parts):
            return _spell_slashes(parts, p.zh)
    interval = p.interval
    if not interval and not re.fullmatch(_PLAIN, p.core):
        return None
    values = (interval[1], interval[3]) if interval else (p.core,)
    unit = p.suffix in (_CHINESE_UNIT_FORMS if p.zh else _UNIT_FORMS)
    ordinal = p.left.rstrip().endswith("第")
    two = not ordinal and (money or unit or p.right[:1] in _CLASSIFIERS)
    if p.zh and p.right.startswith("年") and re.search(r"朝|年间|期间|年号|时效", p.left):
        two = False
    oh = p.bare and (re.search(r"\bversion\s+$", p.left, re.I) or re.match(r"percent\b", p.right, re.I))
    words = ("到" if p.zh else " to ").join(
        _number(value, p.zh, two=two, liang=not ordinal, quantity=p.quantity, oh=oh) for value in values
    )
    if money:
        scale = p.suffix if p.prefix and p.suffix in _MONEY_SCALES else ""
        return _currency_words(words, money, values, scale, p.zh)
    if unit:
        singular = not interval and abs(float(p.core.replace(",", ""))) == 1
        return _quantity(words, p.suffix, p.zh, singular)
    if p.suffix == "%":
        return "百分之" + words if p.zh else words + " percent"
    if p.zh:
        return words
    return (" " if p.attached else "") + words + (" " if re.match(r"[A-Za-z]", p.following) else "")


def _spell_slashes(parts, zh):
    return ("斜杠" if zh else " slash ").join(_digits(part.replace(",", ""), zh) for part in parts)


# Context-sensitive structures take priority over plain numbers.
_RENDERERS = (
    (_date_phrase, False), (_phone_or_identifier, True), (_time_phrase, True),
    (_year_or_season, False), (_ratio_or_score, True), (_version_or_code, False), (_quantity_phrase, False),
)


def _render(p):
    for render, bare_only in _RENDERERS:
        if (not bare_only or p.bare) and (words := render(p)) is not None:
            return words
    return None


class StreamingNormalizer:
    """Emit resolved spans and retain only the unfinished numeric or lexical tail."""

    def __init__(self, language="chinese"):
        if language not in ("chinese", "english"):
            raise ValueError("language must be chinese or english")
        self._default_zh = language == "chinese"
        self._context = ""
        self._pending = ""
        self._offset = 0
        self._quantity_end = -1
        self._long_digits = False
        self._finished = False

    def push(self, text, *, token_boundary=False):
        if self._finished:
            raise RuntimeError("Normalizer has already finished")
        self._pending += text
        return self._drain(final=False, token_boundary=token_boundary)

    def finish(self):
        if self._finished:
            return []
        self._finished = True
        return self._drain(final=True)

    def _drain(self, final, token_boundary=False):
        spans = []
        while self._pending:
            result = self._next(final, token_boundary)
            if result is None:
                break
            size, spoken = result
            original, self._pending = self._pending[:size], self._pending[size:]
            start, self._offset = self._offset, self._offset + size
            changed = spoken is not None and spoken != original
            output = spoken if changed else original
            if not changed and spans and not spans[-1].changed:
                previous = spans.pop()
                start, output = previous.start, previous.text + output
            spans.append(SpeechSpan(output, start, self._offset, changed))
            self._context = (self._context + original)[-_MAX_ATOM:]
        return spans

    def _left_language(self, clause):
        # The surrounding sentence script takes precedence over embedded labels.
        han = list(_HAN.finditer(clause))
        if han:
            return self._default_zh or not re.search(r"\s+[A-Za-z]{2,}", clause[han[-1].end():])
        words = re.findall(r"[A-Za-z]{2,}", clause)
        if len(words) >= 2 or words and not words[0].isupper() and not re.search(r"[、，：（）]", clause):
            return False
        return None

    @staticmethod
    def _right_language(tail, waiting, fallback):
        for match in _RIGHT_SCRIPT.finditer(tail):
            if match["stop"]:
                return fallback
            if match["han"]:
                return True
            if waiting and match.end() == len(tail):
                return None
            word = match["latin"]
            if len(word) >= 2 and word not in _UNITS:
                return False
        return None if waiting else fallback

    def _number_language(self, rest, clause, left_zh, fallback, waiting, attached=False):
        if _HAN.match(rest.lstrip()):
            return True
        if not attached and _LEFT_LATIN_WORD.search(clause):
            return False
        return self._right_language(rest, waiting, fallback) if left_zh is None else fallback

    def _next(self, final, token_boundary):
        raw = self._pending
        context = self._context
        alpha_boundary = not re.search(r"[A-Za-z0-9_]$", context)
        address = ""
        if alpha_boundary and _ADDRESS_START.match(raw) and not self._long_digits:
            address = _address_at(
                raw, final, plain_words_ready=token_boundary and not _ADDRESS_CUE.search(context),
            )
            if address is None:
                return None
        if not address and raw[0].translate(_TRANSLATE) not in _START and not self._long_digits:
            return next((i for i, char in enumerate(raw[1:], 1)
                         if char.translate(_TRANSLATE) in _START
                         or _ADDRESS_START.fullmatch(char) and not _ADDRESS_START.fullmatch(raw[i - 1])),
                        len(raw)), None
        # The limit applies to the atom, so decisions never depend on push size.
        limit = 2 * _MAX_ATOM if _PHONE_LABEL.search(context) else _MAX_ATOM
        text = raw[:limit + 1].translate(_TRANSLATE)
        can_wait = not final and len(raw) <= limit
        clauses = _CLAUSE_END.split(context)
        left_zh = self._left_language(clauses[-1])
        zh = left_zh
        if zh is None:
            zh = next((lang for clause in reversed(clauses[:-1])
                       if (lang := self._left_language(clause)) is not None), self._default_zh)
        if address:
            if left_zh is None:
                tail = raw[len(address):len(address) + _MAX_ATOM + 1]
                waiting = not final and len(tail) <= _MAX_ATOM
                if _LEFT_LATIN_WORD.search(clauses[-1]):
                    zh = False
                else:
                    zh = self._right_language(tail, waiting, zh)
                    if zh is None:
                        return None
            return len(address), _read_address(address, zh)
        if self._long_digits:
            match = re.match(r"[0-9]+", text)
            if match:
                return match.end(), ("" if zh else " ") + _digits(match[0], zh)
            self._long_digits = False

        attached = self._offset != self._quantity_end and bool(re.search(r"[A-Za-z_]$", context))
        first = text[0]

        if first in "-–—~" and _RANGE_LEFT.search(context.translate(_TRANSLATE)):
            tail = text[1:].lstrip()
            marker = _prefix_at(tail, _CLOCK_MARKERS, can_wait) if zh else ""
            if marker is None or can_wait and not tail[len(marker):].strip():
                return None
            if re.match(r"\d", tail[len(marker):].lstrip()):
                return 1, "到" if zh else " to "

        symbol = _prefix_at(text, _SYMBOLS, can_wait)
        if symbol is None:
            return None
        if symbol and (symbol != "&" or re.search(r"[A-Za-z0-9]\s*$", context)):
            cn, en = _SYMBOLS[symbol]
            return len(symbol), cn if zh else f" {en} "

        if first in "'’-–0123456789":
            decade = _decade_at(text, context, can_wait, alpha_boundary and left_zh is not True)
            if decade is None:
                return None
            if decade:
                return decade

        if first in "(+0123456789" and not attached:
            phone = _phone_at(text, context, can_wait)
            if phone is None:
                return None
            if phone:
                end, body, extension = phone
                spoken_zh = self._number_language(text[end:], clauses[-1], left_zh, zh, can_wait)
                return None if spoken_zh is None else (end, _read_phone(body, extension, spoken_zh))
            if first.isdecimal():
                if can_wait and _COMPOUND_LENGTH.fullmatch(text, partial=True):
                    return None
                if measure := _COMPOUND_LENGTH.match(text):
                    end = measure.end()
                    spoken_zh = self._number_language(text[end:], clauses[-1], left_zh, zh, can_wait)
                    if measure["unit"] == "米" or measure["cm_unit"] == "厘米":
                        spoken_zh = True
                    return None if spoken_zh is None else (end, _read_compound_length(measure, spoken_zh))

        lower = text.lower()
        if alpha_boundary and not zh:
            title = _prefix_at(text, _ABBREVIATIONS, can_wait)
            if title is None:
                return None
            if title:
                return len(title), _ABBREVIATIONS[title]
            month = _prefix_at(lower, _DOTTED_MONTHS, can_wait)
            if month is None or month and can_wait and not text[len(month):].strip():
                return None
            if month and re.match(r"\s+\d", text[len(month):]):
                return len(month), _DOTTED_MONTHS[month]

        prefixes = _PREFIXES if alpha_boundary else _INLINE_PREFIXES
        prefix = _prefix_at(lower, prefixes, can_wait)
        if prefix is None:
            return None
        pivot = len(prefix)
        if prefix in _CURRENCY or prefix == "v":
            pivot += len(text[pivot:]) - len(text[pivot:].lstrip())
        extended = prefix != "err-"
        match = (_CORE if extended else _START_NUM).match(text, pivot)
        if not match:
            return None if can_wait and text[pivot:] in ("", "+", "-") else (1, None)
        first_end = match.end(1)
        if first_end == len(text) > limit:
            self._long_digits = True
            return first_end, _number(match[1], zh, identifier=True)
        core, end = match[0], match.end()
        version_tag = ""
        is_version = False
        if dotted := _DOTTED.match(text, pivot):
            is_version = _is_version(dotted[0], prefix, context)
            tail = text[dotted.end():]
            if is_version or not prefix and "." in dotted[0]:
                suffix_pattern = _PRERELEASE if is_version else _NAMED_PRERELEASE
                if can_wait and suffix_pattern.fullmatch(tail, partial=True):
                    return None
                if prerelease := suffix_pattern.match(tail):
                    core, end = dotted[0], dotted.end() + prerelease.end()
                    version_tag = prerelease["tag"]
                    is_version = True
        rest = text[end:]
        if can_wait and (not rest.strip() or _OPEN_CORE.fullmatch(rest)):
            return None
        quantity = _quantity_ahead(rest, can_wait)
        if quantity is None:
            return None
        right = rest.lstrip()
        zh = self._number_language(rest, clauses[-1], left_zh, zh, can_wait, attached)
        if zh is None:
            return None
        if can_wait and not prefix:
            if _possible_suffix(core, right.lower(), zh, context):
                return None
            if right in {"分", "星"} and _RATING.fullmatch(core):
                return None
            if zh and re.fullmatch(_YEAR, core):
                range_end = _YEAR_RANGE_END.fullmatch(right, partial=True)
                if range_end and range_end.partial:
                    return None
                if re.fullmatch(_HAN.pattern + "+", right) and not (
                    right[0] in _CLASSIFIERS or right.startswith(_YEAR_EVENTS) or _EVENT_NAME.match(right)
                ):
                    return None
        if len(raw) > limit and not rest:
            return end, None

        parsed = ("", 0)
        if rest and extended and not is_version:
            parsed = _unit_suffix(rest, prefix, zh, attached, context, core, can_wait)
        if parsed is None:
            return None
        suffix, size = parsed
        end += size
        following = text[end:]

        phrase = _Phrase(core, prefix, suffix, context, following, zh, attached,
                         following.lstrip(), not (prefix or suffix), _RANGE.fullmatch(core),
                         quantity or suffix in _CHINESE_UNIT_FORMS or suffix == "%", version_tag)
        rating = _rating_phrase(phrase) if phrase.bare and "/" in core else None
        spoken = rating if rating else _render(phrase)
        if zh and rating and _RATING_UNIT.match(phrase.right):
            end += len(following) - len(phrase.right) + 1
        elif zh and phrase.bare and "/" in core and following.startswith("年") and _year_or_season(phrase) is not None:
            end += 1
        if spoken is None:
            # A malformed atom still receives ordinary number readings.
            return first_end, None if prefix else _number(match[1], zh)
        if suffix in _CHINESE_UNIT_FORMS:
            self._quantity_end = self._offset + end
        return end, spoken


def normalize_speech(text, language="chinese"):
    """StreamingNormalizer-compatible whole-text entry point."""
    stream = StreamingNormalizer(language)
    spans = stream.push(text) + stream.finish()
    return "".join(span.text for span in spans), tuple((span.start, span.end) for span in spans)
