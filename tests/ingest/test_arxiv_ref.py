import pytest

from rp.ingest import ArxivRef, parse_arxiv_ref, slugify


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("1706.03762", ArxivRef("1706.03762", None)),
        ("https://arxiv.org/abs/1706.03762v7", ArxivRef("1706.03762", "v7")),
        ("https://arxiv.org/pdf/1706.03762", ArxivRef("1706.03762", None)),
        ("https://arxiv.org/pdf/2501.12948v1.pdf", ArxivRef("2501.12948", "v1")),
        ("raw/1810.04805-bert.pdf", ArxivRef("1810.04805", None)),
    ],
)
def test_parses_ids_urls_and_versions(ref, expected):
    assert parse_arxiv_ref(ref) == expected


@pytest.mark.parametrize("ref", ["foo", "", "17060.3762", "paper.pdf"])
def test_rejects_input_without_an_arxiv_id(ref):
    with pytest.raises(ValueError):
        parse_arxiv_ref(ref)


def test_slugify_matches_download_script_naming():
    assert slugify("Attention Is All You Need!") == "attention-is-all-you-need"
    assert slugify("BERT: Pre-training -- of  Deep") == "bert-pre-training-of-deep"
