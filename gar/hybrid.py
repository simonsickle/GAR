"""Optional local dense retrieval. No vector database or hosted API."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from .model import LocalModel, ModelError
from .pipeline import PASSAGE_CHARS
from .retrieval import Index

INSTRUCTION = "Instruct: Given a question or a fact to check, retrieve relevant passages that answer the question or verify the fact\nQuery: "


def combine(lexical: list[str], semantic: list[str], depth: int) -> list[str]:
    """Equal-weight reciprocal rank fusion of the two search engines."""
    score = {}
    for hits in (lexical, semantic):
        for i, key in enumerate(hits, 1):
            score[key] = score.get(key, 0) + 1 / (60 + i)
    return sorted(score, key=lambda key: (-score[key], key))[:depth]


class Embedder(LocalModel):
    def encode(self, texts):
        import numpy as np

        reply = self._request(
            "/embeddings", {"input": texts, "model": self.model, "encoding_format": "float"}
        )
        rows = sorted(reply["data"], key=lambda r: r["index"])
        if [r["index"] for r in rows] != list(range(len(texts))):
            raise ModelError("Missing or duplicated embedding")
        matrix = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
            raise ModelError("Invalid embedding matrix")
        scales = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.all(scales > 0):
            raise ModelError("Empty embedding")
        return matrix / scales


def build_vectors(texts, encoder, folder: Path | None):
    """Corpus order and content are part of the cache key. Resume at the last whole batch."""
    import numpy as np

    fingerprint = hashlib.sha256(encoder.model.encode())
    for text in texts:
        raw = text.encode()
        fingerprint.update(len(raw).to_bytes(8, "big"))
        fingerprint.update(raw)
    key = fingerprint.hexdigest()
    start = 0
    matrix = None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{key}.npy"
        checkpoint = folder / f"{key}.next"
        if path.exists():
            vectors = np.load(path, mmap_mode="r", allow_pickle=False)
            if vectors.ndim != 2 or len(vectors) != len(texts):
                raise ValueError("Vector cache shape mismatch")
            return vectors, key
        tmp = path.with_suffix(".part")
        if checkpoint.exists() and tmp.exists():
            start = int(checkpoint.read_text())
            matrix = np.load(tmp, mmap_mode="r+", allow_pickle=False)
            if not 0 <= start <= len(texts) or len(matrix) != len(texts):
                raise ValueError("Invalid embedding checkpoint")
    while start < len(texts):
        end = start + 1
        chars = len(texts[start].encode())
        while end < min(len(texts), start + 32):
            chars += len(texts[end].encode())
            if chars > 7500:
                break
            end += 1
        batch = encoder.encode(texts[start:end])
        if matrix is None:
            shape = (len(texts), batch.shape[1])
            matrix = (
                np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
                if folder
                else np.empty(shape, dtype=np.float32)
            )
        matrix[start:end] = batch
        if folder and (end == len(texts) or end // 1000 != start // 1000):
            matrix.flush()
            progress = checkpoint.with_suffix(".writing")
            progress.write_text(str(end))
            progress.replace(checkpoint)
            print(f"Embedded {end}/{len(texts)} passages", file=sys.stderr, flush=True)
        start = end
    if folder:
        del matrix
        tmp.replace(path)
        checkpoint.unlink(missing_ok=True)
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    return matrix, key


class HybridIndex(Index):
    def __init__(self, docs, encoder, folder: Path | None = None):
        super().__init__(docs)
        self.encoder = encoder
        self.ids = list(self.docs)
        texts = [d.title + "\n" + d.text[:PASSAGE_CHARS] for d in self.docs.values()]
        self.vectors, self.key = build_vectors(texts, encoder, folder)

    def search(self, query: str, depth: int = 20) -> list[str]:
        import numpy as np

        if not query.strip():
            return []
        n = min(len(self.ids), max(depth, 50))
        sparse = super().search(query, n)
        vec = self.encoder.encode([INSTRUCTION + query])[0]
        similarity = self.vectors @ vec
        # Stable sorting makes ties deterministic for the same corpus order.
        dense = [self.ids[i] for i in np.argsort(-similarity, kind="stable")[:n]]
        return combine(sparse, dense, depth)
