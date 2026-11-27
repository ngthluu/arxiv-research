import json
import shutil
from datetime import date

import pytest

from rp import cli
from rp.index import Index
from rp.ingest import pipeline
from rp.ingest.fetch import PaperMeta

META = PaperMeta(version="v7", title="Attention Is All You Need",
                 authors=["Ashish Vaswani"], published=date(2017, 6, 12))


@pytest.fixture
def data_dir(tmp_path, monkeypatch, embeddings):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(cli, "load_embeddings", lambda _name: embeddings)
    monkeypatch.setattr(pipeline, "_sleep", lambda _s: None)
    return tmp_path / "data"


@pytest.fixture
def meta(monkeypatch):
    calls = []

    def fake(arxiv_id, version):
        calls.append((arxiv_id, version))
        return META

    monkeypatch.setattr(pipeline, "fetch_metadata", fake)
    return calls


def test_ingesting_the_same_pdf_twice_is_idempotent(data_dir, meta, tiny_pdf, capsys, embeddings):
    argv = ["ingest", str(tiny_pdf), "--id", "1706.03762"]
    assert cli.main(argv) == 0
    first = Index(data_dir, embeddings).all_chunk_ids()
    assert cli.main(argv) == 0

    out = capsys.readouterr().out
    assert "ingested 1706.03762" in out
    assert out.strip().splitlines()[-1].startswith("skipped 1706.03762")
    assert first and Index(data_dir, embeddings).all_chunk_ids() == first
    manifest = json.loads((data_dir / "manifest.json").read_text())
    assert list(manifest) == ["1706.03762"]
    assert manifest["1706.03762"]["version"] == "v7"
    assert first[0].startswith("1706.03762:p1:c0")


def test_new_version_reindexes(data_dir, meta, tiny_pdf, monkeypatch, capsys, embeddings):
    cli.main(["ingest", str(tiny_pdf), "--id", "1706.03762"])
    monkeypatch.setattr(pipeline, "fetch_metadata", lambda *_: META.model_copy(
        update={"version": "v8"}))
    assert cli.main(["ingest", str(tiny_pdf), "--id", "1706.03762"]) == 0
    assert "ingested 1706.03762" in capsys.readouterr().out.strip().splitlines()[-1]
    assert Index(data_dir, embeddings).paper("1706.03762").version == "v8"


def test_local_pdf_named_with_its_id_needs_no_flag(data_dir, meta, tiny_pdf, tmp_path):
    named = tmp_path / "1706.03762-attention.pdf"
    shutil.copy(tiny_pdf, named)
    assert cli.main(["ingest", str(named)]) == 0
    assert meta == [("1706.03762", None)]


def test_local_pdf_without_id_fails_with_clear_message(data_dir, meta, tiny_pdf, capsys):
    assert cli.main(["ingest", str(tiny_pdf)]) == 1
    assert "pass --id" in capsys.readouterr().out
    assert meta == []


def test_pdf_without_text_fails_but_other_inputs_continue(
    data_dir, meta, tiny_pdf, blank_pdf, tmp_path, capsys, embeddings
):
    blank = tmp_path / "1810.04805.pdf"
    shutil.copy(blank_pdf, blank)
    good = tmp_path / "1706.03762.pdf"
    shutil.copy(tiny_pdf, good)
    assert cli.main(["ingest", str(blank), str(good)]) == 1
    out = capsys.readouterr().out
    assert "failed" in out and "no text layer" in out
    assert [p.arxiv_id for p in Index(data_dir, embeddings).papers()] == ["1706.03762"]


def test_network_errors_are_retried_three_times_after_the_first_attempt(
    data_dir, tiny_pdf, monkeypatch, capsys
):
    attempts = []

    def flaky(arxiv_id, version):
        attempts.append(arxiv_id)
        raise ConnectionError("arxiv unreachable")

    monkeypatch.setattr(pipeline, "fetch_metadata", flaky)
    assert cli.main(["ingest", "1706.03762"]) == 1
    assert attempts == ["1706.03762"] * 4
    assert "arxiv unreachable" in capsys.readouterr().out


def test_transient_network_error_recovers(data_dir, tiny_pdf, monkeypatch):
    attempts = []

    def flaky_once(arxiv_id, version):
        attempts.append(arxiv_id)
        if len(attempts) == 1:
            raise ConnectionError("blip")
        return META

    monkeypatch.setattr(pipeline, "fetch_metadata", flaky_once)
    monkeypatch.setattr(pipeline, "download_pdf",
                        lambda url, dest: shutil.copy(tiny_pdf, dest))
    assert cli.main(["ingest", "https://arxiv.org/abs/1706.03762"]) == 0
    assert (data_dir / "papers" / "1706.03762-attention-is-all-you-need.pdf").exists()
