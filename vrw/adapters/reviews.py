"""Noisy real user text: reviews and customer-support chat. Labels / star ratings are dropped."""
from __future__ import annotations

from vrw.adapters.common import clean_doc_records, default_doc_id, iter_rows, n_files


def _noisy(spec, raw_dir, col, domain):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(spec, doc, [(row[col], {"orig_split": split})], domain, kind="noisy",
                                     max_segs=None)


def visfd(spec, raw_dir):
    yield from _noisy(spec, raw_dir, spec.columns["text"], "sales")


def viocd(spec, raw_dir):
    yield from _noisy(spec, raw_dir, spec.columns["text"], "sales")


def uts_bank(spec, raw_dir):
    yield from _noisy(spec, raw_dir, spec.columns["text"], "tai_chinh")


def csconda(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        k = 0
        for col, role in (("question", "customer"), ("answer", "agent")):
            for r in clean_doc_records(spec, doc, [(row[col], {"role": role, "type": row.get("type"),
                                                               "orig_split": split})],
                                       "cskh", kind="noisy", max_segs=None):
                if len(r.text.split()) < 3:
                    continue
                r.id = f"{spec.name}:{doc}:{k}"  # keep ids unique across both roles
                k += 1
                yield r


ADAPTERS = {"visfd": visfd, "viocd": viocd, "uts_bank": uts_bank, "csconda": csconda}
