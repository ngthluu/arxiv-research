"""Regenerate the tiny fixture PDFs: `uv run python tests/fixtures/make_fixtures.py`."""

from pathlib import Path

import pymupdf

HERE = Path(__file__).parent
FILLER = (
    "The encoder maps an input sequence of symbol representations to a sequence of "
    "continuous representations. "
)
PAGES = [
    "1 Introduction\n\nRecurrent models factor computation along symbol positions. "
    "PAGE-ONE-MARKER.",
    "3 Model Architecture\n\nAll sub-layers produce outputs of dimension dmodel = 512. "
    "PAGE-TWO-MARKER. " + FILLER * 20,
    "6 Results\n\nThe big model achieves 28.4 BLEU on WMT 2014 English-to-German. "
    "PAGE-THREE-MARKER.",
]


def write_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=9)
    doc.save(path, garbage=4, deflate=True, no_new_id=True)


if __name__ == "__main__":
    write_pdf(HERE / "tiny.pdf", PAGES)
    write_pdf(HERE / "blank.pdf", ["", ""])
