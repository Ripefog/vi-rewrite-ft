import random
import unicodedata

from vrw.noise import ops
from vrw.noise.protect import detok, tokenize
from vrw.text import is_valid_syllable


def _run(op, text, seeds=range(200), **kw):
    return {detok(op(tokenize(text), random.Random(s), **kw)) for s in seeds}


def test_ops_individual():
    assert _run(ops.telex_leak, "việt") <= {"vieetj", "vieejt", "viêtj"}
    assert len(_run(ops.telex_leak, "việt")) >= 2
    assert "no lắng" in _run(ops.dialect_swap, "lo lắng")
    assert detok(ops.drop_diacritics_all(tokenize("Đường phố"), random.Random(0))) == "Duong pho"


def test_tone_confusion_valid_nfc():
    outs = _run(ops.tone_confusion, "Cảm ơn bạn đã hỗ trợ")
    assert "Cảm ơn bạn đã hổ trợ" in outs or "Cãm ơn bạn đã hỗ trợ" in outs
    for o in outs:
        assert o == unicodedata.normalize("NFC", o)
        assert all(is_valid_syllable(w) for w in o.split())
        assert sum(a != b for a, b in zip(o.split(), "Cảm ơn bạn đã hỗ trợ".split())) <= 1


def test_dialect_swap_only_valid():
    for o in _run(ops.dialect_swap, "trường học nắng chiều xinh rất đẹp"):
        assert all(is_valid_syllable(w) for w in o.split()), o


def test_vni_leak():
    assert _run(ops.vni_leak, "việt") <= {"vie65t", "viet65", "viêt5", "vie6t5"}


def test_keyboard_typo_ascii_only():
    for o in _run(ops.keyboard_typo, "đường"):
        assert "đ" in o and "ư" in o and "ờ" in o
    assert _run(ops.keyboard_typo, "ươ") == {"ươ"}


def test_teencode_and_case():
    outs = _run(ops.teencode, "Không được")
    assert outs & {"K được", "Ko được", "Không dc", "Không đc", "Hok được", "Khum được"}


def test_protected_untouched_by_ops():
    text = "gọi 0912345678 về V120 iPhone"
    for op in (ops.drop_diacritics_word, ops.tone_confusion, ops.dialect_swap, ops.keyboard_typo,
               ops.telex_leak, ops.space_error, ops.lower_strip_punct, ops.drop_diacritics_all):
        for o in _run(op, text, seeds=range(50)):
            for w in ("0912345678", "V120", "iPhone"):
                assert w in o, (op.__name__, o)


def test_tone_confusion_composes_with_vowel_marks():
    # NFD puts dot-below before the circumflex/horn: một -> mốt must compose, never "mó̂t"
    for w in ("một", "hiện", "việc", "được", "lộ"):
        for o in _run(ops.tone_confusion, w):
            assert not any(unicodedata.combining(c) for c in o), (w, o)
    assert "mốt" in _run(ops.tone_confusion, "một", seeds=range(500))


def test_names_not_edited_by_word_ops():
    text = "Hôm qua anh Nguyễn Thái Hưng ở Hà Nội"
    for op in (ops.tone_confusion, ops.dialect_swap, ops.drop_diacritics_word, ops.keyboard_typo, ops.telex_leak):
        for o in _run(op, text, seeds=range(50)):
            assert "Nguyễn Thái Hưng" in o and "Hà Nội" in o, (op.__name__, o)


def test_lower_strip_punct_no_glue():
    t = detok(ops.lower_strip_punct(tokenize('Đau đầu...Vì thế, uống "thuốc" V120 (eSIM).'), random.Random(0)))
    assert t == "đau đầu vì thế uống thuốc V120 eSIM"


def test_term_corrupt_case_and_plausible():
    from vrw.glossary import Term
    from vrw.noise.protect import TermIndex
    gl = [Term("Gọng Kính", "sales", "x", ["Gọn Kính", "Gọng Kíh"], "ecom_ner"),
          Term("dị ứng", "y_te", "x", ["di ung", "giị ứng", "rị ứng"], "vietent")]
    idx = TermIndex(gl)
    outs = {detok(ops.term_corrupt(tokenize("Mua gọng kính và trị dị ứng", idx), random.Random(s), plausible=True))
            for s in range(100)}
    assert "Mua gọn kính và trị dị ứng" in outs
    assert not any("giị" in o or "di ung" in o or "Kíh" in o or "Kính" in o for o in outs), outs
