"""Uploads are read in blocks and refused once past MAX_UPLOAD_MB, without
loading the whole file into memory."""

from __future__ import annotations

import asyncio
import importlib

import pytest
from fastapi.testclient import TestClient

from app.upload_limits import BLOCK, read_capped, too_big_reason


class FakeUpload:
    def __init__(self, size, known=True):
        self.remaining = size
        self.size = size if known else None
        self.max_read = 0
        self.total_read = 0

    async def read(self, n=-1):
        n = self.remaining if n is None or n < 0 else min(n, self.remaining)
        self.max_read = max(self.max_read, n)
        self.remaining -= n
        self.total_read += n
        return b"x" * n


def run(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


def test_small_file_is_read_whole():
    up = FakeUpload(10)
    data, size = run(read_capped(up, 100))
    assert data == b"x" * 10 and size == 10


def test_known_size_over_limit_reads_nothing():
    up = FakeUpload(50 * BLOCK)
    data, size = run(read_capped(up, 2 * BLOCK))
    assert data is None and size == 50 * BLOCK and up.total_read == 0


def test_unknown_size_stops_one_block_past_the_limit():
    up = FakeUpload(50 * BLOCK, known=False)
    data, size = run(read_capped(up, 2 * BLOCK))
    assert data is None and up.total_read <= 3 * BLOCK and up.max_read <= BLOCK
    assert size > 2 * BLOCK


def test_exactly_at_the_limit_is_accepted():
    up = FakeUpload(2 * BLOCK, known=False)
    data, _ = run(read_capped(up, 2 * BLOCK))
    assert data is not None and len(data) == 2 * BLOCK


def test_reason_text():
    assert too_big_reason(3 * BLOCK, 1) == "File is 3.0 MB; the limit is 1 MB."


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("SOURCE_GUIDES", "false")
    import app.config as config
    import app.core.embedding as embedding

    config.reset_settings()
    embedding.reset_embedder()
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        c.main = main  # type: ignore[attr-defined]
        yield c
    main.services.close()
    config.reset_settings()


BIG = b"word " * (3 * BLOCK // 5)   # ~3 MB of text
SMALL = b"# Notes\n\nThe library opens at nine on weekdays.\n"


def test_v2_oversized_file_is_skipped_and_others_still_added(client):
    nb = client.post("/api/v2/notebooks", json={"title": "N"}).json()["id"]
    r = client.post("/api/v2/notebooks/{}/sources?wait=true".format(nb),
                    files=[("files", ("big.txt", BIG, "text/plain")),
                           ("files", ("notes.md", SMALL, "text/markdown"))])
    assert r.status_code == 202, r.text
    body = r.json()
    assert [q["name"] for q in body["queued"]] == ["notes.md"]
    assert body["skipped"][0]["name"] == "big.txt"
    assert "limit is 1 MB" in body["skipped"][0]["reason"]


def test_v2_only_oversized_file_is_a_400(client):
    nb = client.post("/api/v2/notebooks", json={"title": "N"}).json()["id"]
    r = client.post("/api/v2/notebooks/{}/sources".format(nb),
                    files={"files": ("big.txt", BIG, "text/plain")})
    assert r.status_code == 400 and "limit is 1 MB" in r.json()["detail"]


def test_v1_oversized_file_is_skipped(client):
    r = client.post("/api/documents", files=[("files", ("big.txt", BIG, "text/plain")),
                                             ("files", ("notes.md", SMALL, "text/markdown"))])
    body = r.json()
    assert any(s["name"] == "big.txt" and "limit is 1 MB" in s["reason"] for s in body["skipped"])
    assert [d["name"] for d in body["uploaded"]] == ["notes.md"]
