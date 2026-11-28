"""Indexe un PDF dans PGVector.

Usage :
    uv run python scripts/ingest.py
    uv run python scripts/ingest.py data/raw/attention.pdf --reset
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from maindoc.config import RAW_DIR, settings  # noqa: E402
from maindoc.db import connection_params  # noqa: E402
from maindoc.ingest import ingest_pdf  # noqa: E402
from maindoc.store import count_chunks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexe un PDF dans PGVector.")
    parser.add_argument(
        "pdf",
        nargs="?",
        help="chemin du PDF (par défaut : premier PDF de data/raw)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="supprime la table vectorielle avant l'ingestion",
    )
    args = parser.parse_args()

    if args.pdf:
        pdf_path = Path(args.pdf)
    else:
        candidates = sorted(RAW_DIR.glob("*.pdf"))
        if not candidates:
            raise SystemExit("Aucun PDF dans data/raw.")
        pdf_path = candidates[0]

    started = time.perf_counter()
    stats = ingest_pdf(pdf_path, reset=args.reset)
    elapsed = time.perf_counter() - started

    params = connection_params()

    print()
    print(f"Document          : {stats.doc_id}")
    print(f"Pages             : {stats.pages}")
    print(f"Blocs de texte    : {stats.text_blocks}")
    print(f"Tableaux          : {stats.tables}")
    print(f"Images            : {stats.images} ({stats.described_images} décrites)")
    print(f"Morceaux indexés  : {stats.chunks}")
    print(f"Base              : {params['host']}:{params['port']}")
    print(f"Total en base     : {count_chunks()}")
    print(f"Modèle            : {settings.embed_model} ({settings.embed_dim} dim)")
    print(f"Durée             : {elapsed:.1f} s")


if __name__ == "__main__":
    main()
