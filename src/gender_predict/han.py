"""
Chinese, Japanese and Korean names written in their own script.

The gender of a Chinese given name is carried by its characters; pinyin maps many characters to the same syllable
and loses most of it. For a name written in Han characters the predictor therefore (1) separates family and given
name, (2) gives the network the pinyin "given family", as in its training data, and (3) adds to the network's logit
the evidence of the characters: the sum of their log-odds female/male, from a table built on the Comprehensive
Chinese Name Corpus (resources/han_zh.json; CCNC, GPL-3.0), multiplied by HAN_WEIGHT.

Measured on Wikidata persons with a Chinese label, giving the predictor only the characters (November 2026; error
with the network on the pinyin alone -> with the characters added): China 26.1% -> 19.1%, Taiwan 22.0% -> 14.0%,
Hong Kong 30.9% -> 15.8%. Many real names are not marked for gender, so the error stays high (inside CCNC, which
collects typical names, the same table is wrong 4% of the time). 
Japanese names (kanji and kana, family name first, usually without a space) have no reliable romanisation: the
reading of a name cannot be told from its characters. They are not given to the network; the answer comes from the
last two characters of the name, which carry most of the gender (resources/han_ja.json.gz, from the Japanese labels
of 38,458 Wikidata persons, CC0). Japanese persons of the evaluation sets: 5.0% of errors, against 8.4% of the
network on the romanised name. A name with kana is Japanese; one written only in Han characters is assigned to
Japanese or Chinese by the declared country, when there is one, otherwise by a table of lengths, first characters
and last characters (98-99% right on the evaluation persons).

Japanese names of two or more words in which the scripts are mixed, or the given name comes first (version 4.1; they
are frequent in data derived from Wikidata, where either part of a name may have no label in Latin letters), are read
by ``mixed_japanese_name``: a word in kana is romanised with a table ("みき Kamada" -> "miki kamada"); a family name in
kanji is read with a table of Japanese family names (resources/ja_family.json.gz, from the Japanese and English
labels of Wikidata persons, CC0: "Kumiko 堀江" -> "kumiko horie") instead of being read as Chinese; in a name written
in kanji with a space, the word that is a known family name is the family name, whatever the order ("結愛 市川"); a given
name in kanji before a family name in Latin letters is decided by its characters ("潤 Shikano").

Korean names in hangul are romanised with a table (Revised Romanization, one syllable at a time, given name with a
hyphen, then the family name: "min-seok kim", the form of the training data), which gives the network what the
romanised name would give it; hangul is phonetic and holds no more than that. The last two syllables of the given
name add a little (resources/hangul_ko.json.gz, Korean labels of 18,233 Wikidata persons, CC0). Korean persons of
the evaluation sets: 12.0% of errors with the romanised name of Wikidata, 11.8% with the table, 10.7% with the
syllables added: most of the error is in the names themselves.
"""

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

HAN_WEIGHT = 1.0  # weight of the characters' log-odds added to the network's logit (0.25-1.0 tried: 1.0 is the best on every group)
_HAN_RANGES = chr(0x3400) + "-" + chr(0x4DBF) + chr(0x4E00) + "-" + chr(0x9FFF) + chr(0xF900) + "-" + chr(0xFAFF)
_HAN_WORD = re.compile("^[" + _HAN_RANGES + "]+$")
_BRACKETS = re.compile("[" + chr(0xFF08) + r"(].*?[)" + chr(0xFF09) + "]")


@lru_cache(maxsize=1)
def _table():
    with open(Path(__file__).parent / "resources" / "han_zh.json", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["logodds"], set(data["compound_surnames"])


def split_han_name(text: str) -> Optional[Tuple[str, str]]:
    """(family name, given name) of a name written only in Han characters, family name first; None otherwise.
    With a space the first word is the family name; without, the first character, or the first two when they are
    a frequent compound family name and at least one character follows."""
    parts = _BRACKETS.sub("", text).split()
    if not parts or not all(_HAN_WORD.match(p) for p in parts):
        return None
    if len(parts) >= 2:
        return parts[0], "".join(parts[1:])
    s = parts[0]
    if len(s) == 1:
        return "", s
    k = 2 if (len(s) >= 3 and s[:2] in _table()[1]) else 1
    return s[:k], s[k:]


def han_logodds(given: str) -> float:
    """Sum of the log-odds female/male of the characters of a given name (0 for characters not in the table)."""
    table = _table()[0]
    return sum(table.get(ch, 0.0) for ch in given)


# ---------------------------------------------------------------------------------------------- Japanese
_JA_WORD = re.compile("^[" + chr(0x3040) + "-" + chr(0x30FF) + _HAN_RANGES + chr(0x3005) + chr(0x30F6) + "]+$")   # kana, kanji, iteration mark
_KANA = re.compile("[" + chr(0x3040) + "-" + chr(0x30FF) + "]")
JAPANESE_COUNTRIES = {"JP"}
CHINESE_COUNTRIES = {"CN", "TW", "HK", "MO", "SG"}


@lru_cache(maxsize=1)
def _table_ja():
    with gzip.open(Path(__file__).parent / "resources" / "han_ja.json.gz", "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["gender"], data["language"]


def native_name(text: str) -> Optional[str]:
    """The name without brackets and spaces when it is written only in kanji and kana (2 to 8 characters); else None."""
    s = "".join(_BRACKETS.sub("", text).split())
    return s if 2 <= len(s) <= 8 and _JA_WORD.match(s) else None


def is_japanese(name: str, country: str = "") -> bool:
    """Whether a name returned by native_name is Japanese rather than Chinese."""
    if _KANA.search(name):
        return True
    if country in JAPANESE_COUNTRIES:
        return True
    if country in CHINESE_COUNTRIES:
        return False
    lang = _table_ja()[1]
    score = lang.get("len", {}).get(str(min(len(name), 6)), 0.0) + lang.get("f1", {}).get(name[0], 0.0) \
        + lang.get("f2", {}).get(name[:2], 0.0) + lang.get("e1", {}).get(name[-1], 0.0)
    return score >= 0


def japanese_logodds(name: str) -> float:
    """Log-odds female/male from the last and the last-but-one character of a Japanese full name."""
    gender = _table_ja()[0]
    s = gender["l1"].get(name[-1], 0.0)
    if len(name) >= 3:
        s += gender["l2"].get(name[-2], 0.0)
    return s


# ---------------------------------------------------------------------------------------------- Japanese, mixed forms
_KANA_WORD = re.compile("^[" + chr(0x3041) + "-" + chr(0x3096) + chr(0x30A1) + "-" + chr(0x30FA) + chr(0x30FC) + "]+$")
_KANJI_WORD = re.compile("^[" + _HAN_RANGES + chr(0x3005) + "]+$")                    # kanji and the iteration mark
_EAST_ASIAN = re.compile("[" + chr(0x3040) + "-" + chr(0x30FF) + _HAN_RANGES + chr(0x3005) + chr(0xAC00) + "-" + chr(0xD7A3) + "]")
_VOWEL_GROUP = re.compile("[aeiouy]+")
UNKNOWN_FAMILY = chr(0x3000)   # stands for the family name when only the given name is written in kanji
_KANA_ROMAJI = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o", "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so", "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no", "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo", "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro", "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go", "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do", "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po", "ゔ": "vu", "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
}
_KANA_Y = {"ゃ": "a", "ゅ": "u", "ょ": "o"}                                             # small ya, yu, yo after an i-syllable
_KANA_SMALL = {"ぁ": "a", "ぃ": "i", "ぇ": "e", "ぉ": "o"}                                 # small vowels in loan syllables
_KANA_LOAN = {"ふ": "f", "ゔ": "v", "て": "t", "で": "d", "う": "w", "じ": "j", "し": "sh", "ち": "ch"}


def kana_to_latin(word: str) -> str:
    """Hepburn romanisation of a word written in kana, lower case and without diacritics, in the form a romanised
    name has once its macrons are dropped: long vowels are written once ("ゆうだい" -> "yudai", "りょうこ" -> "ryoko").
    Characters that are not kana are left as they are."""
    s = "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in word)   # katakana -> hiragana
    pieces, i = [], 0
    while i < len(s):
        c, nxt = s[i], s[i + 1] if i + 1 < len(s) else ""
        base = _KANA_ROMAJI.get(c)
        if c in "っー":                      # doubled consonant; long-vowel mark (dropped)
            pieces.append("*" if c == "っ" else ""); i += 1
        elif base is None:
            pieces.append(c); i += 1
        elif nxt in _KANA_Y and len(base) >= 2 and base.endswith("i"):          # kya, sha, cha, ja ...
            stem = base[:-1]
            pieces.append((stem if stem in ("sh", "ch", "j") else stem + "y") + _KANA_Y[nxt]); i += 2
        elif nxt in _KANA_SMALL and c in _KANA_LOAN:                              # fa, va, ti, di, wi, je, she, che
            pieces.append(_KANA_LOAN[c] + _KANA_SMALL[nxt]); i += 2
        else:
            pieces.append(base); i += 1
    out = ""
    for k, piece in enumerate(pieces):
        if piece == "*":
            following = pieces[k + 1] if k + 1 < len(pieces) else ""
            if following[:2] == "ch":
                out += "t"
            elif following[:1].isascii() and following[:1].isalpha() and following[:1] not in "aeiou":
                out += following[:1]
        else:
            out += piece
    out = re.sub("ou|oo", "o", out)
    return out.replace("uu", "u").replace("aa", "a").replace("ee", "e")


@lru_cache(maxsize=1)
def _table_ja_family():
    with gzip.open(Path(__file__).parent / "resources" / "ja_family.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)["reading"]


def japanese_family_reading(word: str, country: str = "") -> Optional[str]:
    """Reading in Latin letters of a Japanese family name written in kanji, or None when it is not in the table.
    A single character is read only when the declared country is Japan: 林 is Hayashi in Japan and Lin in China."""
    reading = _table_ja_family().get(word)
    if reading and (len(word) >= 2 or country in JAPANESE_COUNTRIES):
        return reading
    return None


def mixed_japanese_name(text: str, country: str = "") -> Optional[Tuple[str, str, str]]:
    """How to read a name of two or more words in which kana or kanji stand next to Latin letters, or in which the
    given name may come first. None when the name is not of this kind: the other rules apply. Otherwise one of

    ("text", name in Latin letters, "")          for the network, as any romanised name;
    ("characters", family + given in kanji, "")  Japanese: decided by japanese_logodds; UNKNOWN_FAMILY stands for a
                                                 family name that is not written in kanji;
    ("chinese", given name in Han characters, rest of the name in Latin letters)
                                                 Chinese reading of the given name plus the evidence of its characters.

    Words: K = kana, H = kanji, L = no East Asian character.
      K with L, no H     every word in kana is romanised                              "みき Kamada" -> "miki kamada"
      K and H, two words the word in kana is the given name; the family name is read  "みなみ 安田" -> "minami yasuda"
                         with the table, or left out when it is not there
      H and H, two words when exactly one word is a known Japanese family name it is  "結愛 市川", "市川 結愛"
                         the family name, in either order (not for a Chinese country)
      H then L           given name in kanji: Japanese characters decide, unless the  "潤 Shikano"; "伟 Wang"
                         country is Chinese or, with no Japanese country, the last
                         word has a single vowel group ("Wang", "Kim"): then "chinese"
      L then H (last)    the family name is read with the table when it is there      "Kumiko 堀江" -> "Kumiko horie"
                         (not for a Chinese country)
    """
    words = _BRACKETS.sub("", text).split()
    if len(words) < 2:
        return None
    kinds = ["K" if _KANA_WORD.match(w) else "H" if _KANJI_WORD.match(w) else "x" if _EAST_ASIAN.search(w) else "L" for w in words]
    if "x" in kinds or all(k == "L" for k in kinds):
        return None
    chinese, n_kanji = country in CHINESE_COUNTRIES, kinds.count("H")
    if n_kanji == 0:
        if "L" not in kinds:
            return None                                   # kana only: a name in original script
        return "text", " ".join(kana_to_latin(w) if k == "K" else w for w, k in zip(words, kinds)), ""
    if len(words) == 2 and sorted(kinds) == ["H", "K"]:
        given, family = (words[0], words[1]) if kinds[0] == "K" else (words[1], words[0])
        reading = japanese_family_reading(family, country)
        return "text", kana_to_latin(given) + (" " + reading if reading else ""), ""
    if kinds == ["H", "H"]:
        known = [japanese_family_reading(w, country) is not None for w in words]
        if chinese or known[0] == known[1]:
            return None
        family, given = (words[0], words[1]) if known[0] else (words[1], words[0])
        return "characters", family + given, ""
    if kinds[0] == "H" and n_kanji == 1 and all(k == "L" for k in kinds[1:]):
        if chinese or (country not in JAPANESE_COUNTRIES and len(_VOWEL_GROUP.findall(words[-1].lower())) <= 1):
            return "chinese", words[0], " ".join(words[1:])
        return "characters", UNKNOWN_FAMILY + words[0], ""
    if kinds[-1] == "H" and n_kanji == 1 and all(k == "L" for k in kinds[:-1]) and not chinese:
        reading = japanese_family_reading(words[-1], country)
        if reading:
            return "text", " ".join(words[:-1]) + " " + reading, ""
    return None


# ---------------------------------------------------------------------------------------------- Korean
_HANGUL_WORD = re.compile("^[" + chr(0xAC00) + "-" + chr(0xD7A3) + "]+$")
_INITIALS = "g kk n d tt r m b pp s ss  j jj ch k t p h".split(" ")
_MEDIALS = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
_FINALS = " k k k n n n t l k m l l l p l m p p t t ng t t k t p t".split(" ")
# usual spellings of the most frequent family names (elsewhere the syllable is romanised by the table)
KOREAN_FAMILY_NAMES = {"김": "kim", "이": "lee", "박": "park", "최": "choi", "정": "jung", "강": "kang", "조": "cho", "윤": "yoon", "장": "jang",
                       "임": "lim", "신": "shin", "유": "yoo", "안": "ahn", "오": "oh", "권": "kwon", "노": "roh", "백": "baek", "문": "moon", "우": "woo"}
KOREAN_COMPOUND_FAMILY_NAMES = {"남궁", "황보", "제갈", "사공", "선우", "서문", "독고", "동방"}


@lru_cache(maxsize=1)
def _table_ko():
    with gzip.open(Path(__file__).parent / "resources" / "hangul_ko.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)["gender"]


def hangul_name(text: str) -> Optional[str]:
    """The name without brackets and spaces when it is written only in hangul (2 to 4 syllables); else None."""
    s = "".join(_BRACKETS.sub("", text).split())
    return s if 2 <= len(s) <= 4 and _HANGUL_WORD.match(s) else None


def split_korean_name(name: str) -> Tuple[str, str]:
    """(family name, given name): the first syllable, or two for a compound family name; a two-syllable name whose
    first syllable is not a frequent family name is taken as a given name alone."""
    if len(name) >= 3 and name[:2] in KOREAN_COMPOUND_FAMILY_NAMES:
        return name[:2], name[2:]
    if len(name) == 2 and name[0] not in KOREAN_FAMILY_NAMES:
        return "", name
    return name[:1], name[1:]


def _romanise_syllable(ch: str) -> str:
    c = ord(ch) - 0xAC00
    return _INITIALS[c // 588] + _MEDIALS[(c % 588) // 28] + _FINALS[c % 28]


def romanise_korean(name: str) -> str:
    """"given family" in Revised Romanization by syllable, e.g. "min-seok kim"."""
    family, given = split_korean_name(name)
    g = "-".join(_romanise_syllable(c) for c in given)
    f = KOREAN_FAMILY_NAMES.get(family) or "".join(_romanise_syllable(c) for c in family)
    return (g + " " + f).strip()


def korean_logodds(given: str) -> float:
    """Log-odds female/male from the last and the last-but-one syllable of a Korean given name."""
    table = _table_ko()
    s = table["l1"].get(given[-1], 0.0)
    if len(given) >= 2:
        s += table["l2"].get(given[-2], 0.0)
    return s
