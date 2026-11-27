import pytest

from rp.parse import NoTextLayerError, parse_pdf


def test_returns_one_page_per_pdf_page_with_1_based_numbers(tiny_pdf):
    pages = parse_pdf(tiny_pdf)
    assert [p.number for p in pages] == [1, 2, 3]
    assert "PAGE-ONE-MARKER" in pages[0].text
    assert "PAGE-TWO-MARKER" in pages[1].text
    assert "PAGE-THREE-MARKER" in pages[2].text


def test_pdf_without_text_layer_fails(blank_pdf):
    with pytest.raises(NoTextLayerError, match="no text layer"):
        parse_pdf(blank_pdf)
