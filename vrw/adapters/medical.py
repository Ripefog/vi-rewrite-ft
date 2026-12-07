"""Medical sources (clean, domain y_te)."""
from __future__ import annotations

import re
from itertools import islice

from vrw.adapters.common import clean_doc_records, default_doc_id, iter_rows, n_files
from vrw.text import normalize_text

# scrape glue: "bác sĩngón" -> "bác sĩ ngón" (only when a letter follows, so "bác sĩ:" / "bác sĩ)" stay)
_GLUE = re.compile(r"(bác sĩ|cho em hỏi|cho cháu hỏi|cho tôi hỏi)(?=[^\W\d_])", re.I)
# greeting at start: needs a following punctuation / newline / end so "Chào bạn bè" is kept
_GREETING = re.compile(
    r"^\s*(?:(?:xin\s+)?chào\s+)+(?:"
    r"(?:các bạn|quý khách|bác sĩ|bác sỹ|dược sĩ|các bác sĩ|các bác|bạn|bác|cô|chú|anh|chị|em|cháu|ông|bà|mẹ bé)"
    r"(?:\s+ạ)?\s*(?:[,.!:;]+|\n|$)"
    r"|(?:bác sĩ|bác sỹ|dược sĩ|các bác sĩ|các bác)\s+(?=[^\W\d_]))\s*", re.I)
# "Nguyễn Thị A(1994) Trả lời Được giải đáp bởiBác sĩ ... Vinmec ..." header (to end of line)
_ASKER = re.compile(r"(?:[^\W\d_]+ ){0,5}[^\W\d_]+\s*\(\d{4}\)\s*Trả lời\s*")
_ANSWERED_BY = re.compile(r"Được giải đáp bởi[^\n]*", re.I)
# answer intro: [Với câu hỏi "...",] [Để trả lời câu hỏi trên,] bác sĩ [xin] giải đáp như sau:
_INTRO = re.compile(
    r"(?:Với câu hỏi\s*[“\"][^”\"]*[”\"]\s*,?\s*)?(?:Để trả lời câu hỏi trên\s*,?\s*)?"
    r"(?:bác sĩ|dược sĩ)\s+(?:xin\s+)?(?:được\s+)?(?:giải đáp|trả lời|tư vấn)\s+như sau\s*:?\s*", re.I)
_CREDIT_PREFIX = r"(?:(?:Bài viết|Nội dung video|Nội dung bài viết|Nội dung|Video)\s+)?"
_CREDIT = re.compile(_CREDIT_PREFIX + r"được tư vấn chuyên môn(?: bởi| của)?.{0,400}?"
                     r"(?:Bệnh viện|BV|Phòng khám|Trung tâm)[^\n.]*(?:\n\.|\.)?", re.I | re.S)
_CREDIT_LINE = re.compile(r"^[^\n]*được tư vấn chuyên môn[^\n]*$", re.I | re.M)
_SIGNOFF = re.compile(
    r"^(?:mong bác sĩ giải đáp\s*[,.]?\s*)?(?:(?:em|cháu|tôi|mình|con|xin)\s+)?(?:xin\s+)?(?:chân thành\s+)?"
    r"cảm ơn(?:\s+bác sĩ)?(?:\s+(?:rất\s+)?nhiều)?(?:\s+ạ)?\s*[.!]*$", re.I)
_LAST_SENT = re.compile(r"(?<=[.?!…])\s+|\n")


def _strip_signoffs(s: str) -> str:
    for _ in range(2):
        parts = _LAST_SENT.split(s.rstrip())
        if len(parts) > 1 and _SIGNOFF.match(parts[-1].strip()):
            s = s.rstrip()[: s.rstrip().rfind(parts[-1])].rstrip()
        else:
            break
    return s


def _cap_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s[:1].islower() else s


def _strip_greeting(s: str) -> str:
    m = _GREETING.match(s)
    return _cap_first(s[m.end():]) if m else s


def medical_clean(s: str, role: str | None = None) -> str:
    """Scrape-glue fix + boilerplate removal (greeting, answer intro, doctor credits, question sign-off)."""
    s = _GLUE.sub(r"\1 ", s or "")
    s = _ASKER.sub("", s)
    s = _ANSWERED_BY.sub("", s)
    s = _CREDIT.sub("", s)
    s = _CREDIT_LINE.sub("", s)
    s = _strip_greeting(s)
    s = _INTRO.sub("", s)
    s = _strip_greeting(s)
    if role == "question":
        s = _strip_signoffs(s)
    s = normalize_text(s)
    return _cap_first(s)


def _norm(raw, extra):
    return medical_clean(raw, extra.get("role"))


def _post(u: str) -> str:
    return _cap_first(_strip_greeting(u).strip())


def _medqa(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(
            spec, doc,
            [(row[spec.columns["question"]], {"role": "question"}),
             (row[spec.columns["answer"]], {"role": "answer"})],
            "y_te", normalize=_norm, post=_post)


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
            if qa:  # many Q&As share one page url -> one doc per row
                doc = f"{doc}#{split}:{i}"
            texts = [(row["content"], {"role": "answer" if qa else "body"})]
            if qa:
                texts.insert(0, (row["title"], {"role": "question"}))
            yield from clean_doc_records(spec, doc, texts, "y_te", normalize=_norm, post=_post)
    cap = spec.max_rows or 10**9
    yield from islice(gen("medical_qa", True), cap // 4)
    yield from islice(gen("vinmec_article_content", False), cap - cap // 4)


def vihealthcorpus(spec, raw_dir):
    def gen():
        multi = n_files(raw_dir) > 1
        for split, i, row in iter_rows(raw_dir):
            doc = default_doc_id(spec, raw_dir, split, i, multi)
            yield from clean_doc_records(spec, doc, [(row[spec.columns["text"]], {})], "y_te",
                                         normalize=_norm, post=_post)
    yield from islice(gen(), spec.max_rows)


def vietent(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(spec, doc, [(row["text"], {"term": row["term"], "group": row["group"]})],
                                     "y_te", max_segs=None)


ADAPTERS = {"dqdung_medqa": dqdung_medqa, "hungnm_medqa": hungnm_medqa, "vi_healthcare": vi_healthcare,
            "vihealthcorpus": vihealthcorpus, "vietent": vietent}
