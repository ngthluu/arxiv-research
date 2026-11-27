import re

from rp.chunk import chunk_pages
from rp.models import Page

LONG = " ".join(f"Sentence {i} about attention heads and residual paths." for i in range(80))
PAGES = [
    Page(number=1, text="# 1 Introduction\n\nShort first page."),
    Page(number=2, text=LONG),
    Page(number=3, text="## 6 Results\n\n28.4 BLEU on WMT 2014."),
]


def test_every_chunk_stays_inside_its_source_page():
    chunks = chunk_pages("1706.03762", PAGES, chunk_size=400, chunk_overlap=50)
    by_page = {p.number: p.text for p in PAGES}
    assert {c.page for c in chunks} == {1, 2, 3}
    assert len([c for c in chunks if c.page == 2]) > 1
    for c in chunks:
        assert c.text in by_page[c.page]
        assert len(c.text) <= 400


def test_chunk_ids_follow_page_and_index_pattern():
    chunks = chunk_pages("1706.03762", PAGES, chunk_size=400, chunk_overlap=50)
    for c in chunks:
        assert re.fullmatch(r"1706\.03762:p\d+:c\d+", c.chunk_id)
        assert c.chunk_id.startswith(f"1706.03762:p{c.page}:")
    page2 = [c.chunk_id for c in chunks if c.page == 2]
    assert page2 == [f"1706.03762:p2:c{n}" for n in range(len(page2))]


def test_chunking_is_stable_across_runs():
    assert chunk_pages("1706.03762", PAGES) == chunk_pages("1706.03762", PAGES)


def test_section_is_the_latest_heading_carried_across_pages():
    chunks = chunk_pages("1706.03762", PAGES, chunk_size=400, chunk_overlap=50)
    sections = {c.page: c.section for c in chunks}
    assert sections == {1: "1 Introduction", 2: "1 Introduction", 3: "6 Results"}


def test_section_is_none_before_any_heading():
    chunks = chunk_pages("x", [Page(number=1, text="no heading here")])
    assert chunks[0].section is None
