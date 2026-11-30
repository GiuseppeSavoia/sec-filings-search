"""Inverted index over the chunks and the BM25 scorer, written from scratch with NumPy and SciPy sparse matrices.

The index is a term-frequency matrix `tf` (one row per chunk, one column per term, in the order of
data/chunks.jsonl) plus the vocabulary. Scorers turn it into a weight matrix once, and a query is then a
sparse matrix-vector product: `scores = W[:, query_terms] @ query_weights`.

BM25 (Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009):

    score(d, q) = sum over query terms t of  qtf(t) * idf(t) * tf(t, d) * (k1 + 1)
                                                        / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The "1 +" inside the logarithm (as in Lucene) keeps the IDF positive: the classic form goes negative for a
term that appears in more than half of the chunks, and such a term would then push documents down.
k1 = 1.2 and b = 0.75 are the textbook defaults. They are fixed before the evaluation queries are written
(step 5) and are not tuned on what the results look like.

Saved files (data/index/): tf.npz and meta.json. meta.json records the tokenizer and index versions, a hash
of chunks.jsonl and the ordered chunk ids, so a stale index is refused instead of silently mislabelling rows.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from secsearch.chunk import load_chunks
from secsearch.http import write_atomic
from secsearch.terms import TOKENIZER_VERSION, tokenize

INDEX_VERSION = 1
K1 = 1.2
B = 0.75


class StaleIndex(ValueError):
    """The saved index does not match data/chunks.jsonl or the current code."""


def index_dir(data_dir: Path) -> Path:
    return data_dir / "index"


def _file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Index:
    """Chunks, their term-frequency matrix (chunks x terms, CSR) and the vocabulary."""

    def __init__(self, chunks: list[dict], tf: sparse.csr_matrix, vocab: list[str]):
        if tf.shape != (len(chunks), len(vocab)):
            raise ValueError(f"matrix shape {tf.shape} does not match {len(chunks)} chunks x {len(vocab)} terms")
        self.chunks = chunks
        self.tf = tf
        self.vocab = vocab
        self.term_ids = {t: i for i, t in enumerate(vocab)}
        self.doc_len = np.asarray(tf.sum(axis=1)).ravel().astype(np.float64)
        self.df = np.bincount(tf.indices, minlength=len(vocab))

    @property
    def n_docs(self) -> int:
        return len(self.chunks)

    @classmethod
    def build(cls, chunks: list[dict]) -> "Index":
        term_ids: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for row, chunk in enumerate(chunks):
            counts = Counter(term_ids.setdefault(t, len(term_ids)) for t in tokenize(chunk["text"]))
            rows += [row] * len(counts)
            cols += counts.keys()
            vals += counts.values()
        tf = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)),
                               shape=(len(chunks), len(term_ids)))
        tf.sort_indices()
        return cls(chunks, tf, list(term_ids))

    def query_terms(self, terms: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(term ids, counts) of the query terms that are in the vocabulary."""
        counts = Counter(self.term_ids[t] for t in terms if t in self.term_ids)
        ids = np.array(sorted(counts), dtype=np.int64)
        return ids, np.array([counts[i] for i in ids], dtype=np.float64)

    def term_set(self, row: int) -> frozenset[int]:
        """The distinct term ids of one chunk."""
        return frozenset(self.tf.indices[self.tf.indptr[row]:self.tf.indptr[row + 1]].tolist())

    # --- persistence -------------------------------------------------------------------------------------------

    def save(self, data_dir: Path) -> None:
        folder = index_dir(data_dir)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "tf.tmp.npz"
        sparse.save_npz(tmp, self.tf)
        tmp.replace(folder / "tf.npz")
        meta = {
            "index_version": INDEX_VERSION,
            "tokenizer_version": TOKENIZER_VERSION,
            "chunks_sha1": _file_hash(data_dir / "chunks.jsonl"),
            "chunk_ids": [c["id"] for c in self.chunks],
            "vocab": self.vocab,
        }
        write_atomic(folder / "meta.json", json.dumps(meta).encode())

    @classmethod
    def load(cls, data_dir: Path) -> "Index":
        folder = index_dir(data_dir)
        rebuild = "run `secsearch index` to rebuild it"
        if not (folder / "meta.json").exists() or not (folder / "tf.npz").exists():
            raise StaleIndex(f"no index in {folder}: {rebuild}")
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("index_version") != INDEX_VERSION or meta.get("tokenizer_version") != TOKENIZER_VERSION:
            raise StaleIndex(f"the index in {folder} was built by an older version: {rebuild}")
        if meta["chunks_sha1"] != _file_hash(data_dir / "chunks.jsonl"):
            raise StaleIndex(f"chunks.jsonl changed since the index was built: {rebuild}")
        chunks = load_chunks(data_dir)
        if [c["id"] for c in chunks] != meta["chunk_ids"]:
            raise StaleIndex(f"chunk order does not match the index: {rebuild}")
        return cls(chunks, sparse.load_npz(folder / "tf.npz").tocsr(), meta["vocab"])


class BM25:
    """Okapi BM25 over an Index (see the module docstring for the formula)."""

    name = "BM25"

    def __init__(self, index: Index, k1: float = K1, b: float = B):
        self.index, self.k1, self.b = index, k1, b
        n = index.n_docs
        self.idf = np.log1p((n - index.df + 0.5) / (index.df + 0.5))
        tf = index.tf.tocsr(copy=True).astype(np.float64)
        avg_len = index.doc_len.mean() if n else 1.0
        norm = k1 * (1 - b + b * index.doc_len / max(avg_len, 1e-9))     # per chunk
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        tf.data = tf.data * (k1 + 1) / (tf.data + norm[rows])
        self.weights = tf.tocsc()                                         # fast column slices

    def scores(self, terms: list[str]) -> np.ndarray:
        """BM25 score of every chunk for the query terms (zeros if none is in the vocabulary)."""
        ids, qtf = self.index.query_terms(terms)
        if len(ids) == 0:
            return np.zeros(self.index.n_docs)
        return np.asarray(self.weights[:, ids] @ (self.idf[ids] * qtf)).ravel()


class TfIdf:
    """Baseline: cosine similarity of TF-IDF vectors, with sublinear tf.

        w(t, d) = (1 + ln tf(t, d)) * idf(t),  idf(t) = ln(N / df(t)),  rows L2-normalized

    The query vector is qtf * idf; its own norm does not change the ranking and is left out.
    """

    name = "TF-IDF"

    def __init__(self, index: Index):
        self.index = index
        n = index.n_docs
        self.idf = np.log(n / np.maximum(index.df, 1))
        w = index.tf.tocsr(copy=True).astype(np.float64)
        w.data = (1 + np.log(w.data)) * self.idf[w.indices]
        norms = np.sqrt(np.asarray(w.multiply(w).sum(axis=1)).ravel())
        rows = np.repeat(np.arange(n), np.diff(w.indptr))
        w.data /= np.maximum(norms[rows], 1e-12)
        self.weights = w.tocsc()

    def scores(self, terms: list[str]) -> np.ndarray:
        ids, qtf = self.index.query_terms(terms)
        if len(ids) == 0:
            return np.zeros(self.index.n_docs)
        return np.asarray(self.weights[:, ids] @ (self.idf[ids] * qtf)).ravel()


def build_index(data_dir: Path) -> Index:
    """Index data/chunks.jsonl and save it to data/index/."""
    index = Index.build(load_chunks(data_dir))
    index.save(data_dir)
    return index
