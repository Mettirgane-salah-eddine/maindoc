"""Pipeline d'ingestion : PDF -> extraction -> découpage -> PGVector."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import clip
from .chunking import chunk_document
from .config import IMAGES_DIR, settings
from .extract import extract_pdf
from .store import index_chunks


@dataclass
class IngestStats:
    doc_id: str
    pages: int
    text_blocks: int
    tables: int
    images: int
    described_images: int
    chunks: int


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-") or "document"


def load_descriptions(doc_id: str) -> dict[str, str]:
    """Descriptions d'images produites par scripts/describe_images.py."""
    path = IMAGES_DIR / doc_id / "descriptions.json"
    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def ingest_pdf(pdf_path: Path, reset: bool = False) -> IngestStats:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    doc_id = slugify(pdf_path.stem)
    images_dir = IMAGES_DIR / doc_id

    document = extract_pdf(pdf_path, images_dir)
    descriptions = load_descriptions(doc_id)

    # Vecteurs CLIP pour la recherche visuelle (texte -> image et photo -> image).
    clip.build_index(doc_id, [image.path for image in document.images])
    chunks = chunk_document(
        document,
        doc_id,
        chunk_chars=settings.chunk_chars,
        overlap=settings.chunk_overlap,
        descriptions=descriptions,
    )

    index_chunks(chunks, reset=reset)

    return IngestStats(
        doc_id=doc_id,
        pages=document.pages,
        text_blocks=len(document.blocks),
        tables=len(document.tables),
        images=len(document.images),
        described_images=sum(
            1 for image in document.images if image.path.name in descriptions
        ),
        chunks=len(chunks),
    )
