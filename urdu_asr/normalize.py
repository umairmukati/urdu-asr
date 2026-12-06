"""Urdu text normalisation for fair ASR scoring and consistent training labels.

Urdu text on the web mixes Arabic and Urdu code points that look identical
(ي vs ی, ك vs ک, ه vs ہ), optional diacritics (zer/zabar/pesh), several digit
systems and inconsistent zero-width characters. Without normalising these, a
correct transcript can score as wrong. Two levels are provided:

* ``clean_label``      - light clean-up for TRAINING labels: unify code points,
                         keep punctuation and casing so the model still learns
                         to write ۔ ، ؟ the way people want to read them.
* ``normalize_for_eval`` - aggressive normalisation for SCORING: also strips
                         diacritics and punctuation, maps digits, lower-cases
                         Latin script (code-switched English words).
"""
from __future__ import annotations

import re
import unicodedata

# Arabic/Persian look-alikes -> canonical Urdu code points.
_CHAR_MAP = {
    "ي": "ی",  # ARABIC YEH ي -> FARSI YEH ی
    "ى": "ی",  # ALEF MAKSURA ى -> ی
    "ك": "ک",  # ARABIC KAF ك -> KEHEH ک
    "ه": "ہ",  # ARABIC HEH ه -> HEH GOAL ہ
    "ە": "ہ",  # AE ە -> ہ
    "ة": "ۃ",  # TEH MARBUTA ة -> TEH MARBUTA GOAL ۃ
    "ۀ": "ۂ",  # HEH WITH YEH ABOVE ۀ -> HEH GOAL WITH HAMZA ۂ
    "ـ": "",        # TATWEEL ـ
}
# Digits (Arabic-Indic and Extended Arabic-Indic) -> ASCII.
for _i in range(10):
    _CHAR_MAP[chr(0x0660 + _i)] = str(_i)
    _CHAR_MAP[chr(0x06F0 + _i)] = str(_i)
_TRANS = str.maketrans(_CHAR_MAP)

# Sequences that should be a single precomposed character.
_SEQ_MAP = [
    ("یٔ", "ئ"),  # ی + hamza above -> ئ
    ("ۓ", "ۓ"),  # ے + hamza above -> ۓ
    ("ۂ", "ۂ"),  # ہ + hamza above -> ۂ
    ("ؤ", "ؤ"),  # و + hamza above -> ؤ
    ("آ", "آ"),  # ا + madda -> آ
]

# Diacritics (aerab) that are optional in normal Urdu writing.
_DIACRITICS = re.compile("[ً-ْٕ-ٰٟۖ-ۭ]")
# Invisible formatting characters (ZWNJ, ZWJ, RLM, LRM, BOM, ...).
_FORMAT = re.compile("[​-‏‪-‮⁦-⁩﻿­]")
_URDU_PUNCT = "۔،؟؛٪٫٬۝۞«»‘’“”…–—"
_PUNCT = re.compile(r"[\s" + re.escape(_URDU_PUNCT) + r"!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]+")
_SPACES = re.compile(r"\s+")
_VOWEL_MARKS = re.compile("[\u064C-\u0652\u0656-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_THOUSANDS = re.compile(r"(?<=\d)[,\u066C](?=\d{3}(?!\d))")


# Arabic presentation forms (ligatures and positional glyphs, e.g. \uFDF2 "Allah", \uFEFB lam-alef)
# that some keyboards and PDFs produce; NFKC expands them to ordinary letters.
_PRESENTATION = re.compile("[\uFB50-\uFDFF\uFE70-\uFEFC]")


def _canonical(text: str) -> str:
    text = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_TRANS)
    for src, dst in _SEQ_MAP:
        text = text.replace(src, dst)
    return text


# One spelling per word in the training labels. The public corpora mix accepted variants (155
# spellings of چاہیے were counted in Common Voice + FLEURS; ہوگا and ہو گا are about equally common)
# and a model fine-tuned on the mixture reproduces the inconsistency ("WER We Stand", COLING 2025).
# The forms chosen follow current Urdu imla recommendations: ی rather than a hamza seat before ے
# (لیے، کیے، چاہیے), auxiliaries written as separate words (ہو گا، کے لیے), ہ after ن/م/ج in pronouns.
_HOUSE_WORDS = {
    "لئے": "لیے", "لئیے": "لیے", "لیئے": "لیے", "کئے": "کیے", "کیئے": "کیے", "دئے": "دیے", "دیئے": "دیے",
    "چاہئے": "چاہیے", "چاہئیے": "چاہیے", "چاہیئے": "چاہیے",
    "کیجئے": "کیجیے", "دیجئے": "دیجیے", "لیجئے": "لیجیے",
    "کیلئے": "کے لیے", "کیلیے": "کے لیے", "کےلئے": "کے لیے", "کےلیے": "کے لیے",
    "اسلئے": "اس لیے", "اسلیے": "اس لیے", "اسکے": "اس کے", "اسکی": "اس کی", "اسکا": "اس کا", "اسکو": "اس کو",
    "انکے": "ان کے", "انکی": "ان کی", "انکا": "ان کا", "انکو": "ان کو", "جسکا": "جس کا", "جسکی": "جس کی",
    "جسکے": "جس کے", "آپکا": "آپ کا", "آپکی": "آپ کی", "آپکے": "آپ کے", "آپکو": "آپ کو",
    "ہوگا": "ہو گا", "ہوگی": "ہو گی", "ہوگے": "ہو گے", "ہونگے": "ہوں گے", "ہونگی": "ہوں گی",
    "ہوگیا": "ہو گیا", "ہوگئی": "ہو گئی", "ہوگئے": "ہو گئے", "ہوگئیں": "ہو گئیں",
    "ہوسکتا": "ہو سکتا", "ہوسکتی": "ہو سکتی", "ہوسکتے": "ہو سکتے", "ہوجاتا": "ہو جاتا", "ہوجاتی": "ہو جاتی",
    "ہوجاتے": "ہو جاتے", "ہوجائے": "ہو جائے", "کرینگے": "کریں گے", "جائیگا": "جائے گا", "جائیگی": "جائے گی",
    "کیونکے": "کیونکہ", "انھیں": "انہیں", "انھوں": "انہوں", "انھی": "انہی", "جنھیں": "جنہیں", "جنھوں": "جنہوں",
    "تمھیں": "تمہیں", "تمھارا": "تمہارا", "تمھاری": "تمہاری", "تمھارے": "تمہارے",
    "کیخلاف": "کے خلاف", "کیساتھ": "کے ساتھ", "کیطرف": "کی طرف", "کیجانب": "کی جانب", "کیوجہ": "کی وجہ",
    "کونسا": "کون سا", "کونسی": "کون سی", "کونسے": "کون سے",
}
# کر / ہو written together with the auxiliary that follows (کردیا، کرلیا، ہوکر، کرسکتے ...): news text
# joins them about as often as not; they are separate words.
_AUX = ("دیا|دی|دیے|دیں|لیا|لی|لیے|لیں|گیا|گئی|گئے|گئیں|رہا|رہی|رہے|سکتا|سکتی|سکتے|سکے|سکیں|چکا|چکی|چکے|"
        "کے|کر|جاتا|جاتی|جاتے|جائے|جائیں|گا|گی|گے")
_LETTER = r"\u0620-\u065F\u066E-\u06D3\u06D5-\u06EF\u06FA-\u06FF"  # Arabic-script letters and marks, no punctuation
_HOUSE_RE = re.compile(rf"(?<![{_LETTER}])(" + "|".join(sorted(_HOUSE_WORDS, key=len, reverse=True))
                       + rf")(?![{_LETTER}])")


_AUX_RE = re.compile(rf"(?<![{_LETTER}])(کر|ہو)(?!\1)({_AUX})(?![{_LETTER}])")


def house_style(text: str) -> str:
    """Rewrite known spelling/spacing variants to the single form used in training labels."""
    text = _HOUSE_RE.sub(lambda m: _HOUSE_WORDS[m.group(1)], text)
    return _AUX_RE.sub(r"\1 \2", text)


def clean_label(text: str) -> str:
    """Light clean-up for training targets (keeps punctuation and case)."""
    if not text:
        return ""
    text = _canonical(text)
    text = _FORMAT.sub("", text)
    # Vowel marks (zabar, zer, pesh, tashdid, jazm) are left out in normal Urdu writing but some
    # corpora add them to a few words. Dropped so the model writes plain Urdu; do-zabar (تقریباً)
    # and khari zabar (لہٰذا) are part of ordinary spelling and stay.
    text = _VOWEL_MARKS.sub("", text)
    # Latin punctuation inside Urdu sentences -> Urdu equivalents.
    text = re.sub(r"(?<=[؀-ۿ])\s*\?", "؟", text)
    text = re.sub(r"(?<=[؀-ۿ])\s*,", "،", text)
    text = re.sub(r"(?<=[؀-ۿ])\s*\.(?=\s|$)", "۔", text)
    text = re.sub(r"(?<=[؀-ۿ])\s*-(?=\s|$)", "۔", text)  # '-' typed as a full stop
    text = re.sub(r"\s+(?=[۔،؟!)\]])", "", text)           # no space before closing punctuation
    text = re.sub(r"(?<=[(\[])\s+", "", text)
    text = _SPACES.sub(" ", text).strip()
    return house_style(text)


def normalize_for_eval(text: str) -> str:
    """Aggressive normalisation used only for computing WER/CER."""
    if not text:
        return ""
    text = _canonical(text)
    text = _FORMAT.sub("", text)
    text = _DIACRITICS.sub("", text)
    # Hamza above after normalisation of sequences is kept inside ئ ۓ ۂ ؤ;
    # a stray hamza above that is still left is dropped.
    text = text.replace("ٔ", "")
    text = text.lower()
    text = _THOUSANDS.sub("", text)  # 10,000 -> 10000 (otherwise scored as two words: 10 000)
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


# Letters that belong in neither Urdu nor (code-switched) English text: other Indic scripts, Hebrew,
# Cyrillic, CJK ... Everything from U+0370 up except the Arabic blocks and general punctuation.
FOREIGN_SCRIPT = re.compile("[\u0370-\u05FF\u0700-\u074F\u0780-\u1FFF\u2C00-\uFB4F\uFE00-\uFE6F\uFF00-\uFFEF]")
URDU_RANGE = re.compile("[؀-ۿ]")
DEVANAGARI = re.compile("[ऀ-ॿ]")


def script_stats(text: str) -> dict:
    """Fraction of letters in Urdu, Devanagari and Latin script (detects 'script collapse')."""
    letters = [c for c in text if c.isalpha()]
    n = max(len(letters), 1)
    urdu = sum(1 for c in letters if URDU_RANGE.match(c))
    deva = sum(1 for c in letters if DEVANAGARI.match(c))
    latin = sum(1 for c in letters if c.isascii())
    return {"urdu": urdu / n, "devanagari": deva / n, "latin": latin / n}


# ------------------------------------------------------------------ lenient scoring
# ``normalize_for_eval`` still counts two kinds of difference that are not recognition errors:
#   * accepted spelling variants  (لئے / لیے, کئے / کیے, چاہئے / چاہیے, انھیں / انہیں, کیلئے / کے لیے)
#   * numbers written as digits in one text and as words in the other (70 / ستر)
# They made up roughly a tenth of stock Whisper's "errors" on FLEURS Urdu. ``normalize_lenient``
# folds them as well. It is reported NEXT TO the strict score, never instead of it, because
# numbers published by others use strict-style normalisation.
_UNITS = ("صفر ایک دو تین چار پانچ چھ سات آٹھ نو دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس "
          "بیس اکیس بائیس تئیس چوبیس پچیس چھبیس ستائیس اٹھائیس انتیس "
          "تیس اکتیس بتیس تینتیس چونتیس پینتیس چھتیس سینتیس اڑتیس انتالیس "
          "چالیس اکتالیس بیالیس تینتالیس چوالیس پینتالیس چھیالیس سینتالیس اڑتالیس انچاس "
          "پچاس اکیاون باون ترپن چون پچپن چھپن ستاون اٹھاون انسٹھ "
          "ساٹھ اکسٹھ باسٹھ تریسٹھ چونسٹھ پینسٹھ چھیاسٹھ سڑسٹھ اڑسٹھ انہتر "
          "ستر اکہتر بہتر تہتر چوہتر پچھتر چھہتر ستتر اٹھہتر اناسی "
          "اسی اکیاسی بیاسی تراسی چوراسی پچاسی چھیاسی ستاسی اٹھاسی نواسی "
          "نوے اکانوے بانوے ترانوے چورانوے پچانوے چھیانوے ستانوے اٹھانوے ننانوے").split()
assert len(_UNITS) == 100
_SCALES = ((10**11, "کھرب"), (10**9, "ارب"), (10**7, "کروڑ"), (10**5, "لاکھ"), (10**3, "ہزار"), (100, "سو"))


def urdu_number_words(n: int) -> str:
    """Cardinal number in Urdu words (South Asian scale: ہزار، لاکھ، کروڑ، ارب).

    1100-1999 are read in hundreds (1947 -> انیس سو سینتالیس), which is how Urdu speakers read
    both years and round quantities in that range.
    """
    if n < 100:
        return _UNITS[n]
    if 1100 <= n <= 1999:
        rest = n % 100
        return f"{_UNITS[n // 100]} سو" + (f" {_UNITS[rest]}" if rest else "")
    parts = []
    for value, name in _SCALES:
        q, n = divmod(n, value)
        if q:
            parts.append(f"{urdu_number_words(q)} {name}")
    if n:
        parts.append(_UNITS[n])
    return " ".join(parts)


def _spell_number(m: re.Match) -> str:
    whole, frac = m.group(1), m.group(2)
    if len(whole) > 13 or (len(whole) > 1 and whole[0] == "0"):  # phone numbers, codes: digit by digit
        words = " ".join(_UNITS[int(d)] for d in whole)
    else:
        words = urdu_number_words(int(whole))
    if frac:
        words += " اعشاریہ " + " ".join(_UNITS[int(d)] for d in frac)
    return f" {words} "


_NUMBER = re.compile(r"(\d+)(?:[.٫](\d+))?")
_LENIENT_CHARS = str.maketrans({
    "ئ": "ی", "ؤ": "و", "أ": "ا", "إ": "ا", "ٱ": "ا",  # hamza carriers: لئے / لیے, کئے / کیے
    "ۓ": "ے", "ۂ": "ہ", "ۃ": "ہ",
})
_YEH_RUN = re.compile("یی+ے")            # چاہئیے -> چاہییے -> چاہیے
_HEH_AFTER_SONORANT = re.compile("(?<=[نملر])ھ")  # انھیں / انہیں, تمھارا / تمہارا, دولھا / دولہا
_LENIENT_WORDS = {"کیلیے": "کے لیے", "کےلیے": "کے لیے"}


def normalize_lenient(text: str) -> str:
    """``normalize_for_eval`` plus spelling-variant folding and numbers as words."""
    if not text:
        return ""
    text = _THOUSANDS.sub("", _canonical(text))
    text = text.replace("%", " فیصد ").replace("٪", " فیصد ")
    text = _NUMBER.sub(_spell_number, text)
    text = house_style(normalize_for_eval(text))  # same variants as the training labels
    text = text.translate(_LENIENT_CHARS)
    text = _HEH_AFTER_SONORANT.sub("ہ", _YEH_RUN.sub("یے", text))
    return " ".join(_LENIENT_WORDS.get(w, w) for w in text.split())
