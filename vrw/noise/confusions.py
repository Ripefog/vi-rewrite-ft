"""Mine {correct phrase: Counter(noisy form)} from real (noisy, correct) pairs."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from vrw.eval.align import align_syllables, strip_punct
from vrw.text import tone_style_key

MAX_SPAN = 3  # longest phrase (in syllables) on either side of a mined edit
MAX_EDIT_SHARE = 0.5  # skip pairs where more than this share of tokens differ (misaligned / junk)


def _norm(text: str) -> str:
    return " ".join(strip_punct(t) for t in text.lower().split())


def mine_confusions(pairs: Iterable[tuple[str, str]], min_count: int = 3,
                    max_forms: int = 20) -> dict[str, Counter]:
    raw: dict[str, Counter] = defaultdict(Counter)
    for src, tgt in pairs:
        n = max(len(src.split()), len(tgt.split()))
        if not n:
            continue
        edits = align_syllables(src, tgt, fold=True)
        if len(edits) > max(2, MAX_EDIT_SHARE * n):
            continue
        for e in edits:
            if not e.src_text or not e.tgt_text:  # pure insertions/deletions carry no confusion
                continue
            if max(e.src_span[1] - e.src_span[0], e.tgt_span[1] - e.tgt_span[0]) > MAX_SPAN:
                continue
            noisy, key = _norm(e.src_text), _norm(e.tgt_text)
            if noisy and key and tone_style_key(noisy) != tone_style_key(key):
                raw[key][noisy] += 1
    out = {}
    for key, c in raw.items():
        top = Counter(dict([(f, n) for f, n in c.most_common() if n >= min_count][:max_forms]))
        if top:
            out[key] = top
    return out


def save_confusions(confusions: dict[str, Counter], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {k: dict(v.most_common()) for k, v in sorted(confusions.items(), key=lambda kv: -sum(kv[1].values()))}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_confusions(path: str | Path) -> dict[str, Counter]:
    return {k: Counter(v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
