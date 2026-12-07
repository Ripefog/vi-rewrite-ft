"""CLI: python -m vrw.cli fetch [--only a,b]"""
from __future__ import annotations

import argparse

from vrw import fetch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vrw")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--only", default=None, help="comma-separated dataset names")
    f.add_argument("--out", default="data/raw")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        only = [x for x in a.only.split(",") if x] if a.only else None
        res = fetch.fetch_all(a.out, only)
        return 0 if all(r.status != "error" for r in res) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
