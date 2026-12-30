"""Recompute each distinct hybrid query and check its returned ranks against the logs."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

from gar.hybrid import Embedder, HybridIndex
from gar.retrieval import load_documents
from scripts.analyze import load, verify
from scripts.benchmark import digest


def replay(index, root, docs):
    # Both methods and both passage limits share queries. Cache only during this audit.
    search = index.search
    cached = lru_cache(maxsize=None)(search)
    index.search = cached
    try:
        count = 0
        for name in ("hybrid5", "hybrid10"):
            meta, rows = load(root / name)
            config = meta["configuration"]
            if (
                config["docs_sha256"] != digest(docs)
                or config["hybrid"]["model"] != index.encoder.model
                or config["hybrid"]["cache_key"] != index.key
            ):
                raise ValueError("Document index or embedding model mismatch")
            for i, row in enumerate(rows, 1):
                verify(row, config["k"], index, repeat_search=True)
                if i % 100 == 0:
                    print(f"{name}  {i}/{len(rows)} pairs checked", flush=True)
            count += len(rows)
        stats = cached.cache_info()
        print(f"Reproduced {count} pairs and {stats.misses} distinct searches")
    finally:
        index.search = search
        cached.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--vectors", type=Path, default=Path(".cache/vectors"))
    parser.add_argument("--docs", type=Path, default=Path("data/hotpot/docs.jsonl"))
    parser.add_argument("--embed-url", default="http://127.0.0.1:8081/v1")
    args = parser.parse_args()
    index = HybridIndex(load_documents(args.docs), Embedder(args.embed_url), args.vectors)
    try:
        replay(index, args.root, args.docs)
    finally:
        index.db.close()
