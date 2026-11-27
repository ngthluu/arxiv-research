from rp.seed import SEED_IDS, collect_seed_corpus


def test_copies_seed_pdfs_and_leaves_originals(tmp_path):
    src, dest = tmp_path / "raw", tmp_path / "corpus"
    src.mkdir()
    for arxiv_id in SEED_IDS:
        (src / f"{arxiv_id}-some-title.pdf").write_bytes(b"%PDF " + arxiv_id.encode())
    (src / "2607.13091-not-in-seed.pdf").write_bytes(b"%PDF")

    copied = collect_seed_corpus(src, dest, download=lambda *_: None)

    assert sorted(p.name.split("-")[0] for p in copied) == sorted(SEED_IDS)
    assert len(list(src.iterdir())) == 10
    assert not (dest / "2607.13091-not-in-seed.pdf").exists()


def test_downloads_seed_papers_missing_from_the_source(tmp_path):
    src, dest = tmp_path / "raw", tmp_path / "corpus"
    src.mkdir()
    fetched = []
    copied = collect_seed_corpus(src, dest, download=lambda arxiv_id, path: fetched.append(
        (arxiv_id, path.name)) or path.write_bytes(b"%PDF"))
    assert sorted(a for a, _ in fetched) == sorted(SEED_IDS)
    assert ("1706.03762", "1706.03762.pdf") in fetched
    assert len(copied) == 9


def test_existing_corpus_files_are_kept(tmp_path):
    dest = tmp_path / "corpus"
    dest.mkdir()
    for arxiv_id in SEED_IDS:
        (dest / f"{arxiv_id}.pdf").write_bytes(b"%PDF")
    assert len(collect_seed_corpus(tmp_path / "missing", dest, download=None)) == 9
