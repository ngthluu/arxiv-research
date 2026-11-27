"""Persistent chunk store: Chroma for dense vectors, a pickled BM25 corpus, a paper manifest."""

import json
import os
import pickle
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from rp.models import Chunk, Paper

TOKEN = re.compile(r"\w+")


def load_embeddings(model_name: str) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name, encode_kwargs={"normalize_embeddings": True}
    )


def _write_atomic(path: Path, data: bytes) -> None:
    """Chat processes read these files while `rp ingest` rewrites them."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class Index:
    def __init__(self, data_dir: Path, embeddings: Embeddings):
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = data_dir / "manifest.json"
        self._bm25_path = data_dir / "bm25.pkl"
        client = chromadb.PersistentClient(
            path=str(data_dir / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._store = Chroma(
            collection_name="chunks",
            embedding_function=embeddings,
            client=client,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._bm25: tuple[float, list[str], BM25Okapi] | None = None

    # papers -----------------------------------------------------------------
    def papers(self) -> list[Paper]:
        return sorted(self._manifest().values(), key=lambda p: p.arxiv_id)

    def paper(self, arxiv_id: str) -> Paper | None:
        return self._manifest().get(arxiv_id)

    def upsert_paper(self, paper: Paper, chunks: list[Chunk]) -> None:
        """Replace everything indexed for this paper, then rebuild BM25 from all chunks."""
        self._store.delete(where={"arxiv_id": paper.arxiv_id})
        if chunks:
            self._store.add_texts(
                texts=[c.text for c in chunks],
                metadatas=[
                    {"arxiv_id": c.arxiv_id, "page": c.page, "section": c.section or ""}
                    for c in chunks
                ],
                ids=[c.chunk_id for c in chunks],
            )
        manifest = self._manifest()
        manifest[paper.arxiv_id] = paper
        _write_atomic(self._manifest_path, json.dumps(
            {k: v.model_dump(mode="json") for k, v in sorted(manifest.items())}, indent=2
        ).encode())
        self._rebuild_bm25()

    # chunks -----------------------------------------------------------------
    def all_chunk_ids(self) -> list[str]:
        return sorted(self._store.get(include=[])["ids"])

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        got = self._store.get(ids=chunk_ids, include=["documents", "metadatas"])
        by_id = {
            cid: Chunk(
                chunk_id=cid,
                arxiv_id=str(meta["arxiv_id"]),
                page=int(meta["page"]),  # type: ignore[arg-type]
                section=str(meta["section"]) or None,
                text=doc,
            )
            for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"], strict=True)
        }
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def dense_search(self, query: str, n: int, arxiv_ids: list[str] | None) -> list[str]:
        total = self._store._collection.count()
        if total == 0:
            return []
        where = {"arxiv_id": {"$in": arxiv_ids}} if arxiv_ids else None
        docs = self._store.similarity_search_with_score(
            query, k=min(n, total), filter=where  # type: ignore[arg-type]
        )
        ranked = sorted(docs, key=lambda d: (d[1], d[0].id))
        return [str(d.id) for d, _ in ranked]

    def bm25_search(self, query: str, n: int, arxiv_ids: list[str] | None) -> list[str]:
        loaded = self._load_bm25()
        if loaded is None:
            return []
        ids, bm25 = loaded
        scores = bm25.get_scores(tokenize(query))
        keep = [
            (score, cid)
            for cid, score in zip(ids, scores, strict=True)
            if score > 0 and (not arxiv_ids or cid.split(":")[0] in arxiv_ids)
        ]
        keep.sort(key=lambda sc: (-sc[0], sc[1]))
        return [cid for _, cid in keep[:n]]

    # internals --------------------------------------------------------------
    def _manifest(self) -> dict[str, Paper]:
        if not self._manifest_path.exists():
            return {}
        raw = json.loads(self._manifest_path.read_text())
        return {k: Paper.model_validate(v) for k, v in raw.items()}

    def _rebuild_bm25(self) -> None:
        got = self._store.get(include=["documents"])
        pairs = sorted(zip(got["ids"], got["documents"], strict=True))
        corpus = {"ids": [i for i, _ in pairs], "tokens": [tokenize(d) for _, d in pairs]}
        _write_atomic(self._bm25_path, pickle.dumps(corpus))
        self._bm25 = None

    def _load_bm25(self) -> tuple[list[str], BM25Okapi] | None:
        if not self._bm25_path.exists():
            return None
        mtime = self._bm25_path.stat().st_mtime
        if self._bm25 is None or self._bm25[0] != mtime:
            corpus = pickle.loads(self._bm25_path.read_bytes())
            if not corpus["ids"]:
                return None
            self._bm25 = (mtime, corpus["ids"], BM25Okapi(corpus["tokens"]))
        return self._bm25[1], self._bm25[2]
