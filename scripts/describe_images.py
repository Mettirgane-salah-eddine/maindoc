"""Décrit les images d'un document avec un modèle de vision Ollama.

Prérequis :
    ollama serve
    ollama pull qwen2.5vl:3b

Usage :
    uv run python scripts/describe_images.py attention
    uv run python scripts/ingest.py data/raw/attention.pdf --reset

Le second passage est nécessaire : les descriptions sont lues pendant
l'ingestion et deviennent le texte indexé des images.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maindoc.config import IMAGES_DIR, settings  # noqa: E402
from maindoc.describe import describe_document, ollama_ready  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Décrit les images d'un document.")
    parser.add_argument("doc_id", help="identifiant du document (nom du dossier)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="recalcule les descriptions déjà présentes",
    )
    args = parser.parse_args()

    if not ollama_ready():
        raise SystemExit(
            f"Ollama ne répond pas sur {settings.ollama_url}.\n"
            "Lance 'ollama serve', puis 'ollama pull qwen2.5vl:3b'."
        )

    folder = IMAGES_DIR / args.doc_id
    descriptions = describe_document(args.doc_id, force=args.force)

    print()
    print(f"Dossier       : {folder}")
    print(f"Modèle        : {settings.vision_model}")
    print(f"Images        : {len(descriptions)} décrites")


if __name__ == "__main__":
    main()
