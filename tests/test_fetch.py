import shutil
from collections import namedtuple
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest
from huggingface_hub.errors import GatedRepoError

from vrw import fetch
from vrw.fetch import DiskSpaceError, check_disk, fetch_dataset
from vrw.registry import DatasetSpec, load_registry


def make_spec(**kw):
    d = dict(name="x", source="hf", hf_id="o/x", configs=[], splits=["train"], files=None,
             kind=["pair"], domain="chung", columns={"src": "a", "tgt": "b"}, max_rows=None,
             license="mit", gated=False, commercial_ok=True)
    d.update(kw)
    return DatasetSpec(**d)


def test_check_disk_raises(monkeypatch):
    U = namedtuple("U", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: U(100 << 30, 95 << 30, 5 << 30))
    with pytest.raises(DiskSpaceError):
        check_disk(min_free_gb=10)


def test_gated_returns_status(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "check_disk", lambda *a, **k: None)

    def boom(*a, **k):
        raise GatedRepoError("gated", response=httpx.Response(403, request=httpx.Request("GET", "https://hf.co")))

    monkeypatch.setattr(fetch, "_resolve", lambda spec, token: [("default", "train")])
    monkeypatch.setattr(fetch, "_iter_rows", boom)
    r = fetch_dataset(make_spec(gated=True), tmp_path, token=None)
    assert r.status == "gated"


def test_skip_asr_and_web(tmp_path):
    assert fetch_dataset(make_spec(kind=["asr"]), tmp_path, None).status == "skipped"
    assert fetch_dataset(make_spec(source="web", hf_id=None), tmp_path, None).status == "skipped"


def _rows(n):
    return [{"a": f"a{i}", "b": f"b{i}", "audio": b"zz", "other": i} for i in range(n)]


def test_max_rows_sampling(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "check_disk", lambda *a, **k: None)
    monkeypatch.setattr(fetch, "_resolve", lambda spec, token: [("default", "train")])
    monkeypatch.setattr(fetch, "_iter_rows",
                        lambda spec, cfg, split, token, seed, max_rows: iter(_rows(1000)))
    spec = make_spec(max_rows=100)
    r1 = fetch_dataset(spec, tmp_path / "1", None, seed=1)
    r2 = fetch_dataset(spec, tmp_path / "2", None, seed=1)
    t1 = pq.read_table(tmp_path / "1/x/default__train.parquet")
    t2 = pq.read_table(tmp_path / "2/x/default__train.parquet")
    assert r1.status == "ok" and r1.rows == 100 == t1.num_rows
    assert t1.column_names == ["a", "b"]  # only registry columns
    assert t1.equals(t2)


@pytest.mark.network
def test_fetch_vsec_real(tmp_path):
    spec = load_registry()["vsec"]
    r = fetch_dataset(spec, tmp_path, fetch.load_token())
    assert r.status == "ok" and r.rows == 9341
