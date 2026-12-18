"""
Tests for name normalisation, version 2 (gender_predict.normalization).

The cases are the battery of the preprocessing audit of November 2026: each raw name with the given-name and
family-name strings the model must receive, or the status returned when the name cannot be represented.

Run with:  pytest tests/  (or  python tests/test_normalization.py)
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gender_predict.normalization import fit_field, normalize_name  # noqa: E402

OK = [
    # letters with no Unicode decomposition
    ("Søren Jørgensen", "soren", "jorgensen"), ("Łukasz Wałęsa", "lukasz", "walesa"), ("Đặng Thị Hà", "dang", "thi ha"),
    ("Işıl Yıldız", "isil", "yildiz"), ("Richard Strauß", "richard", "strauss"), ("Ægir Þórsson", "aegir", "thorsson"),
    ("Björk Guðmundsdóttir", "bjork", "gudmundsdottir"), ("Khwankǣo Watcharōthai", "khwankaeo", "watcharothai"), ("Ọlá Adébáyọ̀", "ola", "adebayo"),
    # common accents, hyphens, spaces, case
    ("José Müller", "jose", "muller"), ("François Nuñez", "francois", "nunez"), ("Jean-Pierre Dupont", "jean-pierre", "dupont"),
    ("  Maria   Rossi ", "maria", "rossi"), ("MARIO ROSSI", "mario", "rossi"), ("María José de la Cruz", "maria", "jose de la cruz"),
    ("Nguyễn Thị Hà", "nguyen", "thi ha"), ("Madonna", "madonna", ""),
    # apostrophes: kept inside a word, in every typographic variant; dropped at the end of a word (accent)
    ("D'Angelo Russell", "d'angelo", "russell"), ("Giovanni D’Angelo", "giovanni", "d'angelo"), ("Sean O`Brien", "sean", "o'brien"),
    ("NICOLO' ROSSI", "nicolo", "rossi"), ("Anne-Marie O’Neill-Smith", "anne-marie", "o'neill-smith"),
    # titles, suffixes, comma order, initials, nicknames, stray characters
    ("Dr. Anna Bianchi", "anna", "bianchi"), ("Prof.ssa Maria Verdi", "maria", "verdi"), ("Sig.ra Lucia Neri", "lucia", "neri"),
    ("Mr John Smith", "john", "smith"), ("Ing Yoe Tan", "ing", "yoe tan"), ("Rossi, Mario", "mario", "rossi"),
    ("Martin Luther King, Jr.", "martin", "luther king"), ("John Smith Jr", "john", "smith"),
    ("J. Robert Oppenheimer", "robert", "oppenheimer"), ("John F. Kennedy", "john", "f kennedy"),
    ("Riccardo 'Solar Red' Ferguson", "riccardo", "ferguson"), ('Dwayne "The Rock" Johnson', "dwayne", "johnson"),
    ("Mario Rossi (attore)", "mario", "rossi"), ("Mario Rossi 2", "mario", "rossi"),
    # supported non-Latin scripts
    ("Анна Каренина", "anna", "karenina"),
    # hangul: romanised by the table, given name first
    ("김민석", "min-seok", "kim"), ("이영숙 (가수)", "yeong-suk", "lee"), ("남궁민", "min", "namgung"),
    # Han characters: family name first, pinyin "given family" for the network
    ("王芳", "fang", "wang"), ("欧阳娜娜", "nana", "ouyang"), ("張學友", "xueyou", "zhang"), ("王 小明", "xiaoming", "wang"),
    # Greek (ELOT 743 style)
    ("Γιώργος Παπαδόπουλος", "giorgos", "papadopoulos"), ("Γεώργιος Athanasiadis", "georgios", "athanasiadis"),
    ("Ευάγγελος Βενιζέλος", "evangelos", "venizelos"), ("Μπάμπης Αγγελόπουλος", "bampis", "angelopoulos"),
    ("Ελευθερία Αρβανιτάκη", "eleftheria", "arvanitaki"), ("ΜΑΡΙΑ ΚΑΛΛΑΣ", "maria", "kallas"), ("Χρήστος Ψωμιάδης", "christos", "psomiadis"),
]
NOT_OK = [
    ("", "empty"), ("   ", "empty"), (None, "empty"), ("12345", "empty"), ("J. Smith", "initial_only"),
    ("דוד Levi", "unsupported_script"), ("محمد علي", "unsupported_script"), ("דוד לוי", "unsupported_script"),
    ("Արամ Խաչատրյան", "unsupported_script"), ("สมชาย ใจดี", "unsupported_script"), ("राज कुमार", "unsupported_script"),
]


def test_expected_strings():
    bad = [(raw, normalize_name(raw)[:4]) for raw, first, rest in OK if normalize_name(raw)[1:4] != (first, rest, "ok")]
    assert not bad, bad


def test_undetermined():
    bad = [(raw, normalize_name(raw)) for raw, status in NOT_OK if normalize_name(raw).status != status or normalize_name(raw).text]
    assert not bad, bad


def test_partial_when_given_name_is_readable():
    n = normalize_name("Marina לוי")
    assert (n.first, n.rest, n.status) == ("marina", "", "partial")
    n = normalize_name("Anna Maria محمد")
    assert (n.first, n.rest, n.status) == ("anna", "maria", "partial")
    n = normalize_name("Marina Συμεού")   # Greek is romanised, so nothing is lost
    assert (n.first, n.rest, n.status) == ("marina", "symeou", "ok")


def test_initials_drop_mode():
    assert normalize_name("J. Smith").status == "initial_only"
    n = normalize_name("S. Radhakrishnan", "drop")
    assert (n.first, n.rest, n.status) == ("radhakrishnan", "", "initials_dropped")
    n = normalize_name("T. N. Seshan", "drop")
    assert (n.first, n.rest, n.status) == ("seshan", "", "initials_dropped")
    assert normalize_name("J.", "drop").status == "initial_only" and normalize_name("G.B.", "drop").status == "initial_only"
    assert normalize_name("Maria Rossi", "drop") == normalize_name("Maria Rossi")


def test_han_characters():
    from gender_predict.han import han_logodds, split_han_name

    assert normalize_name("王芳").han == "芳" and normalize_name("王芳").script == "ZH"
    assert normalize_name("Fang Wang").han == ""
    assert split_han_name("欧阳娜娜") == ("欧阳", "娜娜") and split_han_name("王芳 (演员)") == ("王", "芳") and split_han_name("Wang 芳") is None
    assert han_logodds("芳") > 1 and han_logodds("强") < -1 and han_logodds("偉") == han_logodds("伟") < -1   # traditional = simplified


def test_country_table():
    from gender_predict.country import country_decision, country_lookup, normalize_country

    assert normalize_country(" it ") == "IT" and normalize_country(None) == ""
    it, fr = country_decision("andrea", "IT"), country_decision("simone", "FR")
    assert it and it[0] is False and it[1] < 0.05 and it[2] > 1000      # a man's name in Italy
    assert fr and fr[0] is True                                          # a woman's name in France
    assert country_decision("simone", "IT")[0] is False
    assert country_decision("zzzqqq", "IT") is None and country_decision("andrea", "") is None and country_decision("andrea", "XX") is None
    assert country_lookup("maria", "it")[0] > 100


def test_collection_country_estimate():
    from gender_predict.country import AUTO_MIN_NAMES, collection_country

    it = collection_country(["giuseppe", "maria", "giovanni", "francesca", "luca", "andrea"] * 20)
    assert it.country == "IT" and it.dominant == "IT" and it.share > 0.9 and it.names_used == 120
    assert collection_country(["giuseppe"] * (AUTO_MIN_NAMES - 1)).country == ""
    assert collection_country(["zzzqqq"] * 200).names_used == 0                     # unknown names carry no information
    mixed = collection_country(["jan", "sophie", "pierre", "hans", "pedro", "john", "hiroshi", "olga", "ahmed", "kofi", "raj", "bjorn", "tomasz", "mehmet"] * 10)
    assert mixed.country == "" and mixed.share < 0.6 and mixed.dominant != ""


def test_reliability_levels():
    from gender_predict.reliability import margin, reliability_level

    table = {"maria": [5000, 4990], "andrea": [3000, 900], "zorica": [4, 4]}
    lv = lambda p, name, **kw: reliability_level(p, 0.46, name, table, **kw)
    assert margin(0.46, 0.46) == 0 and margin(1.0, 0.46) == 1 and margin(0.0, 0.46) == 1
    assert lv(0.99, "maria") == "high" and lv(0.01, "maria") == "high"
    assert lv(0.99, "andrea") == "medium"          # ambiguous in training
    assert lv(0.99, "zorica") == "medium" and lv(0.99, "never") == "medium"   # rare or unseen
    assert lv(0.90, "maria") == "medium" and lv(0.60, "maria") == "low"       # closer to the threshold
    assert lv(0.99, "maria", han=True) == "medium" and lv(0.99, "maria", status="partial") == "medium"
    assert lv(0.99, "maria", status="initials_dropped") == "low"
    assert lv(0.60, "andrea", country_table=True) == "high" and lv(float("nan"), "maria") is None


def test_japanese_names_in_original_script():
    from gender_predict.han import is_japanese, japanese_logodds, native_name

    assert native_name("佐藤 花子 (女優)") == "佐藤花子" and native_name("Hanako 佐藤") is None
    assert is_japanese("上原ユウナ") and is_japanese("佐藤健太郎") and not is_japanese("王芳") and not is_japanese("张伟")
    assert is_japanese("王芳", "JP") and not is_japanese("佐藤健太郎", "CN")       # the declared country decides
    assert japanese_logodds("佐藤花子") > 2 and japanese_logodds("鈴木一郎") < -2
    n = normalize_name("佐藤花子")
    assert (n.text, n.status, n.script, n.han) == ("", "characters", "JA", "佐藤花子")
    assert normalize_name("王芳").status == "ok" and normalize_name("王芳", "undetermined", "JP").status == "characters"


def test_japanese_names_in_mixed_script():
    from gender_predict.han import (UNKNOWN_FAMILY, japanese_family_reading, japanese_logodds, kana_to_latin,
                                    mixed_japanese_name)
    # a word in kana is romanised by the table, long vowels written once; the Latin words stay separate words
    assert [kana_to_latin(w) for w in ("みき", "ゆうだい", "りょうこ", "しんいち", "いっせい", "みっちゃん", "ジウ", "ユーリ", "ファン")] == \
        ["miki", "yudai", "ryoko", "shinichi", "issei", "mitchan", "jiu", "yuri", "fan"]
    n = normalize_name("みき Kamada")
    assert (n.first, n.rest, n.status, n.script, n.han) == ("miki", "kamada", "ok", "JA", "")
    # a family name in kanji is read in Japanese when it is in the table; a single character only for Japan
    assert japanese_family_reading("堀江") == "horie" and japanese_family_reading("佐々木") == "sasaki"
    assert japanese_family_reading("林") is None and japanese_family_reading("林", "JP") == "hayashi"
    n = normalize_name("Kumiko 堀江")
    assert (n.first, n.rest, n.status, n.script) == ("kumiko", "horie", "ok", "JA")
    assert normalize_name("Hanako 佐藤 (女優)").text == "hanako sato" and normalize_name("Yūdai 阿部").text == "yudai abe"
    assert normalize_name("Kumiko 林", "undetermined", "JP").rest == "hayashi"
    assert normalize_name("Wei 林").text == "wei lin" and normalize_name("Kumiko 堀江", "undetermined", "CN").script == "ZH"
    # given name in kana and family name in kanji, in either order
    assert normalize_name("みなみ 安田").text == normalize_name("安田 みなみ").text == "minami yasuda"
    # written in kanji with a space: the word that is a known family name is the family name, in either order
    for name in ("結愛 市川", "市川 結愛"):
        n = normalize_name(name)
        assert (n.text, n.status, n.script, n.han) == ("", "characters", "JA", "市川結愛")
    assert normalize_name("花子 佐藤").han == normalize_name("佐藤 花子").han == normalize_name("佐藤花子").han == "佐藤花子"
    assert normalize_name("王 小明").text == "xiaoming wang" and normalize_name("王芳").text == "fang wang"   # Chinese names as before
    # given name in kanji before a family name in Latin letters: its characters decide
    n = normalize_name("潤 Shikano")
    assert (n.status, n.script, n.han) == ("characters", "JA", UNKNOWN_FAMILY + "潤")
    assert japanese_logodds(UNKNOWN_FAMILY + "志保") > 1 and japanese_logodds(UNKNOWN_FAMILY + "健") < -1
    n = normalize_name("伟 Wang")   # one vowel group in the family name: Chinese reading, with the evidence of the character
    assert (n.first, n.rest, n.status, n.script, n.han) == ("wei", "wang", "ok", "ZH", "伟")
    assert normalize_name("健 Tanaka", "undetermined", "CN").script == "ZH"
    # names that are not of this kind are left to the other rules
    for name in ("Maria Rossi", "José Müller", "佐藤花子", "あきら たなか", "김민석", "Min-seok 김", "Γιώργος Παπαδόπουλος"):
        assert mixed_japanese_name(name) is None


def test_korean_names_in_hangul():
    from gender_predict.han import korean_logodds

    n = normalize_name("김민석")
    assert (n.script, n.han, n.status) == ("KO", "민석", "ok")
    assert korean_logodds("영숙") > 1 and korean_logodds("민석") < -1
    assert normalize_name("Min-seok Kim").han == ""


def test_idempotent_and_alphabet():
    allowed = set("abcdefghijklmnopqrstuvwxyz' -")
    for raw, _, _ in OK:
        n = normalize_name(raw)
        assert set(n.text) <= allowed, (raw, n.text)
        assert normalize_name(n.text).text == n.text, (raw, n.text)


def test_family_name_keeps_its_end():
    assert fit_field("giuseppe alfonso giungi", 20, "tail") == "alfonso giungi"
    assert fit_field("nunes de magalhaes magnavita de oliveira", 20, "tail") == "de oliveira"
    assert fit_field("rossi", 20, "tail") == "rossi"
    assert len(fit_field("wolfeschlegelsteinhausenbergerdorff", 20, "tail")) == 20


def test_preprocessor_v2_matches_normalize_name():
    from gender_predict.data.improved_preprocessing import ImprovedNamePreprocessor

    p = ImprovedNamePreprocessor(normalization=2)
    d = p.preprocess_name("Alessandro Giuseppe Alfonso Maria Søren Giungi")
    assert (d["first_raw"], d["last_raw"]) == ("alessandro", "maria soren giungi")
    assert p.split_full_name("Łukasz Wałęsa") == ("lukasz", "walesa")
    assert 1 not in d["first_name"] and 1 not in d["last_name"]  # no <UNK>
    old = ImprovedNamePreprocessor()  # default: historical behaviour untouched
    assert old.preprocess_name("Søren Jørgensen")["first_raw"] == "søren"


def test_augmenter_v2():
    from gender_predict.data.augmentation import NameAugmenter

    random.seed(0)
    a = NameAugmenter(0.25, version=2)
    out = [a.augment("maria rossi") for _ in range(2000)]
    assert sum(o != "maria rossi" for o in out) > 1500      # always applied: the caller's draw is the only one
    assert not any(c.isdigit() or c.isupper() for o in out for c in o)




def test_single_string_preprocessor_and_model():
    import torch
    from gender_predict.data.improved_preprocessing import ImprovedNamePreprocessor
    from gender_predict.models import create_model

    p = ImprovedNamePreprocessor(normalization=2, single_string=True, max_name_length=48)
    d = p.preprocess_name("Maria Do Carmo Seffair Lins De Albuquerque Pereira Da Silva Santos")
    text = "".join(p.idx_to_char[i] for i in d["first_name"] if i)
    assert len(d["first_name"]) == 48 and text.startswith("maria ") and text.endswith("da silva santos"), text
    assert "".join(p.idx_to_char[i] for i in p.preprocess_name("Nguyễn Thị Hà")["first_name"] if i) == "nguyen thi ha"
    for aux in (True, False):
        m = create_model("v3s", vocab_size=p.vocab_size, suffix_vocab_size=50, embedding_dim=16, hidden_size=16, n_layers=1,
                         num_attention_heads=8, aux_features=aux).eval()
        x = torch.tensor([d["first_name"], d["first_name"]])
        out = m(x, torch.zeros(2, 20, dtype=torch.long), torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 4))
        assert out.shape == (2,)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
