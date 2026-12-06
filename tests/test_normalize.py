from urdu_asr.metrics import score
from urdu_asr.normalize import clean_label, house_style, normalize_for_eval, normalize_lenient, urdu_number_words


def test_arabic_lookalikes_match_urdu():
    arabic = "كيا آپ ٹھيک ہيں"  # كيا آپ ٹھيک ہيں
    urdu = "کیا آپ ٹھیک ہیں"
    assert normalize_for_eval(arabic) == normalize_for_eval(urdu)


def test_diacritics_and_punctuation_ignored_for_eval():
    assert normalize_for_eval("مُحَمَّد آیا۔") == normalize_for_eval("محمد آیا")
    assert normalize_for_eval("کیا ہوا؟ کچھ نہیں، بس!") == "کیا ہوا کچھ نہیں بس"


def test_digits_and_latin_case():
    assert normalize_for_eval("۲۰۲۶ میں Meeting") == "2026 میں meeting"


def test_zero_width_chars_removed():
    assert normalize_for_eval("ہو‌گا") == "ہوگا"


def test_hamza_sequences_compose():
    assert normalize_for_eval("یٔ") == "ئ"


def test_clean_label_keeps_urdu_punctuation():
    assert clean_label("آپ کیسے ہیں?") == "آپ کیسے ہیں؟"
    assert clean_label("ٹھیک ہوں.") == "ٹھیک ہوں۔"
    assert clean_label("  ایک ,  دو ") == "ایک، دو"


def test_score_perfect_and_spacing():
    s = score(["میں گھر جا رہا ہوں"], ["میں گھر جا رہا ہوں۔"])
    assert s["wer"] == 0 and s["cer"] == 0
    s = score(["کرتے ہیں"], ["کرتےہیں"])
    assert s["wer"] > 0 and s["cer_nospace"] == 0


def test_score_skips_empty_refs():
    assert score(["", "ہاں"], ["کچھ", "ہاں"])["n"] == 1


def test_thousands_separator_is_one_word():
    assert normalize_for_eval("10,000 لوگ") == "10000 لوگ"


def test_presentation_forms_expand():
    assert normalize_for_eval("\ufdf2") == normalize_for_eval("اللہ")


def test_number_words():
    assert urdu_number_words(70) == "ستر"
    assert urdu_number_words(1947) == "انیس سو سینتالیس"
    assert urdu_number_words(2026) == "دو ہزار چھبیس"
    assert urdu_number_words(125000) == "ایک لاکھ پچیس ہزار"


def test_lenient_folds_spelling_variants_and_digits():
    assert normalize_lenient("کے لئے 1,000 روپے") == normalize_lenient("کیلئے ایک ہزار روپے")
    assert normalize_lenient("انھیں چاہئیے") == normalize_lenient("انہیں چاہیے")
    assert normalize_lenient("70%") == "ستر فیصد"
    # a real substitution must still count
    assert normalize_lenient("کی") != normalize_lenient("کے")


def test_score_reports_lenient_and_interval():
    s = score(["کے لئے 70 روپے", "یہ ٹھیک ہے"], ["کے لیے ستر روپے", "یہ ٹھیک ہے"])
    assert s["wer"] > 0 and s["wer_lenient"] == 0
    assert s["wer_ci"][0] <= s["wer"] <= s["wer_ci"][1]


def test_clean_label_drops_vowel_marks_keeps_tanween():
    assert clean_label("کَشِشِ ثَقَل") == "کشش ثقل"
    assert clean_label("تقریباً لہٰذا") == "تقریباً لہٰذا"
    assert clean_label("کم کھینچتی ہے-") == "کم کھینچتی ہے۔"
    assert clean_label("(90 کلوگرام )") == "(90 کلوگرام)"


def test_house_style_one_spelling_per_word():
    assert house_style("اس کے لئے یہ ہوگا") == "اس کے لیے یہ ہو گا"
    assert house_style("کیلئے") == "کے لیے" and house_style("انھیں چاہئے") == "انہیں چاہیے"
    assert house_style("گئے ہوئے") == "گئے ہوئے"          # standard forms are left alone
    assert house_style("ہوگاہ") == "ہوگاہ"                # only whole words
    assert clean_label("یہ ٹھیک ہوگا.") == "یہ ٹھیک ہو گا۔"
    # the house style must never be counted as an error by the lenient score
    assert normalize_lenient("یہ اسکے لئے ہوگا") == normalize_lenient("یہ اس کے لیے ہو گا")


def test_house_style_splits_joined_auxiliaries():
    assert house_style("اعلان کردیا اور ختم ہوگیا") == "اعلان کر دیا اور ختم ہو گیا"
    assert house_style("کرکے ہوکر کرسکتے") == "کر کے ہو کر کر سکتے"
    assert house_style("کردار کرکٹ ہوٹل کرکر") == "کردار کرکٹ ہوٹل کرکر"  # ordinary words are untouched
    assert house_style("کیخلاف کونسا") == "کے خلاف کون سا"
