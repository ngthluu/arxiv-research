"""Builders for papers and chunks shared by tests."""

from datetime import date

from rp.models import Chunk, Paper


def make_paper(arxiv_id: str, title: str, version: str = "v1", sha: str = "sha"):
    return Paper(
        arxiv_id=arxiv_id, version=version, title=title, authors=["A. Author"],
        published=date(2017, 6, 12), abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_path=f"/tmp/{arxiv_id}.pdf", sha256=sha,
    )


def make_chunk(chunk_id: str, text: str, section: str | None = None):
    arxiv_id, page, _ = chunk_id.split(":")
    return Chunk(chunk_id=chunk_id, arxiv_id=arxiv_id, page=int(page[1:]), section=section,
                 text=text)


TRANSFORMER = [
    ("1706.03762:p3:c0", "All sub-layers in the model produce outputs of dimension d_model = 512."),
    ("1706.03762:p3:c1", "Multi-head attention uses h = 8 parallel attention layers, or heads."),
    ("1706.03762:p8:c0", "The big transformer model achieves 28.4 BLEU on the WMT 2014 "
                         "English-to-German translation task."),
]
BERT = [
    ("1810.04805:p1:c0", "BERT is designed to pre-train deep bidirectional representations "
                         "from unlabeled text."),
    ("1810.04805:p4:c0", "We use a masked language model objective: 15% of tokens are masked."),
    ("1810.04805:p6:c0", "BERT obtains a GLUE score of 80.5, a 7.7 point absolute improvement."),
]
