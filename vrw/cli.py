"""CLI: python -m vrw.cli fetch|adapt [--only a,b] | peek <name> -n N"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from vrw import fetch


def adapt(raw: str, out: str, only: list[str] | None = None) -> int:
    from vrw.adapters import ADAPTERS
    from vrw.record import write_jsonl
    from vrw.registry import load_registry

    reg = load_registry()
    rc = 0
    for name in only or list(ADAPTERS):
        d = Path(raw) / name
        if name not in ADAPTERS or name not in reg or not d.exists():
            print(f"{name}: skipped (no adapter or no raw data)")
            rc = 1 if only else rc
            continue
        n = write_jsonl(Path(out) / f"{name}.jsonl", ADAPTERS[name](reg[name], d))
        print(f"{name}: {n} records", flush=True)
    return rc


def peek(interim: str, name: str, n: int, seed: int) -> int:
    path = Path(interim) / f"{name}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in random.Random(seed).sample(lines, min(n, len(lines))):
        r = json.loads(line)
        meta = {k: v for k, v in r["meta"].items() if k != "entities"}
        print(f"--- {r['id']} [{r['kind']}/{r['domain']}] {meta}")
        for k in ("text", "src", "tgt"):
            if r[k] is not None:
                print(f"{k}: {r[k]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vrw")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--only", default=None, help="comma-separated dataset names")
    f.add_argument("--out", default="data/raw")
    ad = sub.add_parser("adapt")
    ad.add_argument("--only", default=None, help="comma-separated dataset names")
    ad.add_argument("--raw", default="data/raw")
    ad.add_argument("--out", default="data/interim")
    pk = sub.add_parser("peek")
    pk.add_argument("name")
    pk.add_argument("-n", type=int, default=20)
    pk.add_argument("--seed", type=int, default=42)
    pk.add_argument("--interim", default="data/interim")
    a = ap.parse_args(argv)
    if a.cmd == "adapt":
        return adapt(a.raw, a.out, [x for x in a.only.split(",") if x] if a.only else None)
    if a.cmd == "peek":
        return peek(a.interim, a.name, a.n, a.seed)
    if a.cmd == "fetch":
        only = [x for x in a.only.split(",") if x] if a.only else None
        res = fetch.fetch_all(a.out, only)
        return 0 if all(r.status != "error" for r in res) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
