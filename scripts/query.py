"""Recherche dans l'index, sans LLM : sert à vérifier l'ingestion.

Usage :
    uv run python scripts/query.py "multi-head attention" --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from maindoc.store import load_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Recherche les passages pertinents.")
    parser.add_argument("query", help="question ou mots-clés")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    index = load_index()
    results = index.as_retriever(similarity_top_k=args.top_k).retrieve(args.query)

    if not results:
        print("Aucun résultat. La table est peut-être vide : lance scripts/ingest.py.")
        return

    for rank, node in enumerate(results, start=1):
        metadata = node.metadata
        header = (
            f"[{rank}] score={node.score:.3f}  "
            f"page {metadata.get('page')}  "
            f"{metadata.get('kind')}"
        )
        section = metadata.get("section")
        if section:
            header += f"  — {section}"

        print(f"\n{header}")
        if metadata.get("image_path"):
            print(f"    image : {metadata['image_path']}")

        excerpt = node.get_content().replace("\n", " ")
        print(f"    {excerpt[:400]}")


if __name__ == "__main__":
    main()
