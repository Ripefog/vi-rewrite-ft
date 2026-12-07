import re

import pytest

from vrw.adapters import ADAPTERS
from vrw.registry import load_registry
from vrw.text import normalize_text
from tests.adapters.conftest import fixture_rows

REG = load_registry()

PAIR = {"vsec": 4, "vilexnorm": 4, "shynbui": 4, "asr_corr": 4}
NOISY = {"visfd": ("sales", 4), "uts_bank": ("tai_chinh", 4), "viocd": ("sales", 4)}


def check_common(recs, name):
    spec = REG[name]
    ids = [r.id for r in recs]
    assert len(ids) == len(set(ids))
    for r in recs:
        assert r.source == name and r.license == spec.license and r.commercial_ok == spec.commercial_ok
        assert r.meta["doc_id"] and r.meta["granularity"] in ("segment", "paragraph")
        assert r.id.startswith(f"{name}:{r.meta['doc_id']}:")
        for s in (r.text, r.src, r.tgt):
            assert s is None or s == normalize_text(s)


def test_all_fetched_have_adapters():
    for n in ["vsec", "vilexnorm", "coung21", "shynbui", "asr_corr", "csconda", "visfd", "uts_bank", "viocd",
              "vifinqa", "namsyntax_news", "bkai_news", "vi_healthcare", "dqdung_medqa", "hungnm_medqa",
              "vihealthcorpus", "vietent", "ecom_ner", "ecom_alpaca"]:
        assert n in ADAPTERS
    assert "stock_symbols" not in ADAPTERS


@pytest.mark.parametrize("name,n", PAIR.items())
def test_pairs(adapt, name, n):
    recs = adapt(name)
    assert len(recs) == n
    check_common(recs, name)
    assert all(r.kind == "pair" and r.domain == "chung" and r.src and r.tgt and r.text is None for r in recs)


def test_eval_sets_marked_test(adapt):
    for n in ("vsec", "asr_corr"):
        assert all(r.meta["split"] == "test" for r in adapt(n))


def test_shynbui_direction(adapt):
    rows = fixture_rows("shynbui")
    recs = adapt("shynbui")
    assert recs[0].src == normalize_text(rows[0]["error_text"])
    assert recs[0].tgt == normalize_text(rows[0]["text"])


def test_vilexnorm_string_columns(adapt):
    rows = fixture_rows("vilexnorm")
    r = adapt("vilexnorm")[0]
    assert r.src == normalize_text(rows[0]["original"]) and r.tgt == normalize_text(rows[0]["normalized"])


def test_coung21_split(adapt):
    recs = adapt("coung21")
    check_common(recs, "coung21")
    assert len(recs) == 5
    assert sorted(str(r.meta.get("split")) for r in recs) == ["None"] * 3 + ["dev"] * 2  # small test -> all kept


def test_coung21_dev_sample_3000(adapt):
    rows = [{"source": f"cau loi {i}", "target": f"câu lỗi {i}", "_split": "test"} for i in range(5000)]
    recs = adapt("coung21", rows)
    assert len(recs) == 3000 and all(r.meta["split"] == "dev" for r in recs)
    again = adapt("coung21", rows)  # deterministic
    assert [r.id for r in recs] == [r.id for r in again]


@pytest.mark.parametrize("name", NOISY)
def test_noisy(adapt, name):
    dom, n = NOISY[name]
    recs = adapt(name)
    check_common(recs, name)
    assert len(recs) == n and all(r.kind == "noisy" and r.domain == dom and r.text for r in recs)


def test_csconda_two_records_per_row(adapt):
    rows = fixture_rows("csconda")
    recs = adapt("csconda")
    check_common(recs, "csconda")
    assert all(r.kind == "noisy" and r.domain == "cskh" for r in recs)
    assert {r.meta["role"] for r in recs} == {"customer", "agent"}
    assert all(r.meta["type"] for r in recs)
    assert len(recs) <= 2 * len(rows)
    assert all(len(r.text.split()) >= 3 for r in recs)


def test_csconda_drops_short(adapt):
    recs = adapt("csconda", [{"question": "dạ ạ", "answer": "Dạ bên em hỗ trợ anh nhé ạ.", "type": "General"}])
    assert [r.meta["role"] for r in recs] == ["agent"]


def test_vifinqa(adapt):
    recs = adapt("vifinqa")
    check_common(recs, "vifinqa")
    assert len(recs) == 4 and all(r.kind == "clean" and r.domain == "tai_chinh" for r in recs)


def test_namsyntax_label_map(adapt):
    base = fixture_rows("namsyntax_news")[0]
    for label, dom in [(5, "y_te"), (2, "kinh_te"), (4, "kinh_te"), (8, "phap_ly"), (6, "chung")]:
        recs = adapt("namsyntax_news", [{**base, "label": label}])
        assert recs and all(r.domain == dom and r.kind == "clean" for r in recs)


def test_bkai_label_map_and_doc_id(adapt):
    base = fixture_rows("bkai_news")[0]
    for label, dom in [("Kinh doanh", "kinh_te"), ("Sức khỏe", "y_te"), ("Pháp luật", "phap_ly"), ("Xe", "chung")]:
        recs = adapt("bkai_news", [{**base, "label": label}])
        assert all(r.domain == dom for r in recs)
        assert all(r.meta["doc_id"] == str(base["id"]) for r in recs)


def test_news_segments_share_doc_id(adapt):
    long = " ".join(["Đây là một câu khá dài để kiểm tra việc cắt đoạn."] * 120)
    recs = adapt("namsyntax_news", [{"text": long, "label": 0}, {"text": long, "label": 0}])
    assert len({r.meta["doc_id"] for r in recs}) == 2
    assert len(recs) > 2
    for r in recs:
        if r.meta["granularity"] == "segment":
            assert len(r.text.split()) <= 120
        else:
            assert len(r.text.split()) <= 300


def test_paragraph_share_about_ten_percent(adapt):
    para = " ".join(["Một câu bình thường trong bài báo."] * 30)  # 180 words
    rows = [{"text": para, "label": 0} for _ in range(400)]
    recs = adapt("namsyntax_news", rows)
    share = sum(r.meta["granularity"] == "paragraph" for r in recs) / len(recs)
    assert 0.03 < share < 0.25


def test_medqa_glue_fix(adapt):
    row = {"question": "Xin hỏi bác sĩngón chân đau rát kèm nóng khi bó bột 24 ngày có sao không?Cảm ơn bác sĩ.",
           "answer": "Chào bạn, Bạn nên đi khám."}
    recs = adapt("dqdung_medqa", [row])
    q = [r for r in recs if r.meta["role"] == "question"]
    assert len(q) == 1
    assert "bác sĩ ngón chân" in q[0].text and "không? Cảm ơn" in q[0].text
    assert "bác sĩ." in q[0].text  # unglued form untouched


def test_medqa_greeting_dropped_and_two_records(adapt):
    row = {"question": "Chào bác sĩ,\nRăng cháu bị đau nhiều ngày nay.", "answer": "Chào bạn,\nĐể trả lời câu hỏi, bạn nên đi khám."}
    recs = adapt("hungnm_medqa", [row])
    assert {r.meta["role"] for r in recs} == {"question", "answer"}
    assert all(r.kind == "clean" and r.domain == "y_te" for r in recs)
    assert not any(re.match(r"Chào (bạn|bác sĩ)", r.text) for r in recs)
    assert any("Răng cháu bị đau" in r.text for r in recs) and any("Để trả lời" in r.text for r in recs)
    assert len({r.meta["doc_id"] for r in recs}) == 1


@pytest.mark.parametrize("name", ["dqdung_medqa", "hungnm_medqa"])
def test_medqa_fixture(adapt, name):
    recs = adapt(name)
    check_common(recs, name)
    assert all(r.domain == "y_te" for r in recs)


def test_vi_healthcare(adapt):
    recs = adapt("vi_healthcare")
    check_common(recs, "vi_healthcare")
    urls = {r["url"] for r in fixture_rows("vi_healthcare")}
    assert {r.meta["doc_id"] for r in recs} <= urls
    assert all(r.kind == "clean" and r.domain == "y_te" for r in recs)


def test_vihealthcorpus(adapt):
    recs = adapt("vihealthcorpus")
    check_common(recs, "vihealthcorpus")
    assert recs and all(r.domain == "y_te" and r.kind == "clean" for r in recs)


def test_vietent(adapt):
    rows = fixture_rows("vietent")
    recs = adapt("vietent")
    check_common(recs, "vietent")
    assert len(recs) == 4 and recs[0].meta["term"] == rows[0]["term"] and recs[0].meta["group"] == rows[0]["group"]
    assert recs[0].kind == "clean" and recs[0].domain == "y_te"


def test_ecom_ner(adapt):
    rows = fixture_rows("ecom_ner")
    recs = adapt("ecom_ner")
    check_common(recs, "ecom_ner")
    assert len(recs) == 4 and all(r.kind == "clean" and r.domain == "sales" for r in recs)
    by_doc = {r.meta["doc_id"]: r for r in recs}
    for row in rows:
        assert by_doc[row["id"]].meta["entities"] == row["entities"]


def test_ecom_ner_skips_non_clean(adapt):
    row = {**fixture_rows("ecom_ner")[0], "quality": "noisy"}
    assert adapt("ecom_ner", [row]) == []


def test_ecom_alpaca(adapt):
    recs = adapt("ecom_alpaca")
    check_common(recs, "ecom_alpaca")
    assert all(r.kind == "clean" and r.domain == "sales" for r in recs)


def test_deterministic(adapt):
    a = [r.id for r in adapt("bkai_news")]
    assert a == [r.id for r in adapt("bkai_news")]
