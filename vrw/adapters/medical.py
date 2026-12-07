"""Medical sources (clean, domain y_te)."""
from __future__ import annotations

import re
from itertools import islice

from vrw.adapters.common import clean_doc_records, default_doc_id, iter_rows, n_files
from vrw.text import normalize_text

# scrape glue: "bác sĩngón" -> "bác sĩ ngón" (only when a letter follows, so "bác sĩ:" / "bác sĩ)" stay)
_GLUE = re.compile(r"(bác sĩ|cho em hỏi|cho cháu hỏi|cho tôi hỏi)(?=[^\W\d_])", re.I)
_GREETING = re.compile(r"^\s*Chào (?:bạn|bác sĩ)\s*[,.!]*\s*", re.I)


def medqa_clean(s: str) -> str:
    s = _GLUE.sub(r"\1 ", s or "")
    m = _GREETING.match(s)
    if m:
        s = s[m.end():]
        s = s[:1].upper() + s[1:]
    return normalize_text(s)


def _medqa(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(
            spec, doc,
            [(row[spec.columns["question"]], {"role": "question"}),
             (row[spec.columns["answer"]], {"role": "answer"})],
            "y_te", normalize=medqa_clean)


def dqdung_medqa(spec, raw_dir):
    yield from _medqa(spec, raw_dir)


def hungnm_medqa(spec, raw_dir):
    yield from _medqa(spec, raw_dir)


def vi_healthcare(spec, raw_dir):
    """medical_qa (title=question, content=answer) gets a quarter of the segment budget,
    vinmec articles the rest."""
    def gen(only, qa):
        for split, i, row in iter_rows(raw_dir, only):
            doc = row["url"] or default_doc_id(spec, raw_dir, split, i, True)
            texts = [(row["content"], {"role": "answer" if qa else "body"})]
            if qa:
                texts.insert(0, (row["title"], {"role": "question"}))
            yield from clean_doc_records(spec, doc, texts, "y_te", normalize=medqa_clean)
    cap = spec.max_rows or 10**9
    yield from islice(gen("medical_qa", True), cap // 4)
    yield from islice(gen("vinmec_article_content", False), cap - cap // 4)


def vihealthcorpus(spec, raw_dir):
    def gen():
        multi = n_files(raw_dir) > 1
        for split, i, row in iter_rows(raw_dir):
            doc = default_doc_id(spec, raw_dir, split, i, multi)
            yield from clean_doc_records(spec, doc, [(row[spec.columns["text"]], {})], "y_te")
    yield from islice(gen(), spec.max_rows)


def vietent(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(spec, doc, [(row["text"], {"term": row["term"], "group": row["group"]})],
                                     "y_te", max_segs=None)


ADAPTERS = {"dqdung_medqa": dqdung_medqa, "hungnm_medqa": hungnm_medqa, "vi_healthcare": vi_healthcare,
            "vihealthcorpus": vihealthcorpus, "vietent": vietent}
