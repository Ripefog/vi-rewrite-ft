"""Pair sources: src = erroneous side, tgt = correct side."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

from vrw.adapters.common import default_doc_id, iter_rows, make
from vrw.record import Record
from vrw.registry import DatasetSpec
from vrw.text import normalize_text

DEV_SAMPLE = 3000


def _pairs(spec: DatasetSpec, raw_dir: Path, src_col: str, tgt_col: str, *, eval_test: bool = False,
           allow=None) -> Iterator[Record]:
    from vrw.adapters.common import n_files
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        if allow is not None and not allow(split, i):
            continue
        src, tgt = normalize_text(row[src_col] or ""), normalize_text(row[tgt_col] or "")
        if not src or not tgt:
            continue
        meta = {"orig_split": split}
        if eval_test:
            meta["split"] = "test"
        yield make(spec, default_doc_id(spec, raw_dir, split, i, multi), 0, "pair", spec.domain,
                   src=src, tgt=tgt, **meta)


def vsec(spec, raw_dir):
    yield from _pairs(spec, raw_dir, spec.columns["src"], spec.columns["tgt"], eval_test=True)


def asr_corr(spec, raw_dir):
    yield from _pairs(spec, raw_dir, spec.columns["src"], spec.columns["tgt"], eval_test=True)


def vilexnorm(spec, raw_dir):
    yield from _pairs(spec, raw_dir, spec.columns["src"], spec.columns["tgt"])


def shynbui(spec, raw_dir):
    yield from _pairs(spec, raw_dir, spec.columns["src"], spec.columns["tgt"])


def coung21(spec, raw_dir):
    n_test = sum(1 for s, _, _ in iter_rows(raw_dir) if s == "test")  # rows, cheap enough (97K)
    dev = set(random.Random(42).sample(range(n_test), min(DEV_SAMPLE, n_test)))
    for r in _pairs(spec, raw_dir, spec.columns["src"], spec.columns["tgt"],
                    allow=lambda split, i: split != "test" or i in dev):
        if r.meta["orig_split"] == "test":
            r.meta["split"] = "dev"
        yield r


ADAPTERS = {"vsec": vsec, "asr_corr": asr_corr, "vilexnorm": vilexnorm, "shynbui": shynbui,
            "coung21": coung21}
