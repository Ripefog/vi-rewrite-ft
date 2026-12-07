from pathlib import Path

from vrw.registry import load_registry

DOMAINS = {"chung", "y_te", "tai_chinh", "kinh_te", "sales", "cskh", "telecom", "phap_ly"}
KINDS = {"pair", "clean", "noisy", "asr", "lexicon", "eval"}
CFG = Path(__file__).resolve().parent.parent / "configs" / "datasets.yaml"


def test_registry_loads_all():
    assert len(load_registry(CFG)) == 23


def test_registry_fields_valid():
    for name, s in load_registry(CFG).items():
        assert set(s.kind) <= KINDS and s.kind, name
        doms = set(s.domain.values()) if isinstance(s.domain, dict) else {s.domain}
        assert doms <= DOMAINS, name
        lic = s.license.lower()
        if any(t in lic for t in ("nc", "nd", "unknown")):
            assert s.commercial_ok is False, name
        assert s.commercial_ok == (lic in {"apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0"})


def test_vsec_is_eval_only():
    assert load_registry(CFG)["vsec"].kind == ["eval"]


def test_special_rows():
    r = load_registry(CFG)
    assert r["viettel_faq"].source == "web" and r["viettel_faq"].hf_id is None and r["viettel_faq"].url
    assert r["coung21"].max_rows == 150000
    assert r["csconda"].gated and r["vi_healthcare"].gated and r["bkai_news"].gated
    assert r["namsyntax_news"].domain["5"] == "y_te"
    assert r["asr_corr"].columns == {"src": "src_whisper", "tgt": "gt"}
