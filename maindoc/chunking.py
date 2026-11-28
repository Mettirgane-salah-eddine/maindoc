"""Découpage du document en unités indexables.

Règles :
- on ne mélange jamais deux pages dans un même morceau (la citation doit
  pointer une page précise) ;
- on coupe aux titres de section quand c'est possible ;
- un tableau reste un bloc Markdown intact (sauf s'il est énorme) ;
- une image devient un morceau dont le texte est sa description.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import ROOT
from .extract import ExtractedDoc


@dataclass
class Chunk:
    text: str
    metadata: dict[str, object]


def _base_metadata(doc_id: str, file_name: str, page: int, kind: str) -> dict[str, object]:
    return {
        # "doc_id" est réservé par LlamaIndex TextNode et disparaît des
        # métadonnées stockées : on utilise une clé explicite et distincte.
        "source_doc_id": doc_id,
        "file_name": file_name,
        "page": page,
        "kind": kind,
    }


def _text_chunks(
    doc: ExtractedDoc,
    doc_id: str,
    chunk_chars: int,
    overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer: list[str] = []
    page: int | None = None
    section = ""
    tail = ""

    def flush() -> None:
        nonlocal buffer, tail
        text = "\n".join(buffer).strip()
        if len(text) >= 40:
            metadata = _base_metadata(doc_id, doc.path.name, page or 0, "text")
            metadata["section"] = section[:120]
            chunks.append(Chunk(text, metadata))
            tail = text[-overlap:].strip() if overlap > 0 else ""
        buffer = []

    for block in doc.blocks:
        if block.page != page:
            flush()
            page = block.page
            tail = ""

        if block.heading:
            flush()
            section = block.text
            buffer = [block.text]
            continue

        current_length = sum(len(part) + 1 for part in buffer)
        if buffer and current_length + len(block.text) > chunk_chars:
            flush()
            if tail:
                buffer = [tail]

        buffer.append(block.text)

    flush()
    return chunks


def _table_chunks(doc: ExtractedDoc, doc_id: str) -> list[Chunk]:
    chunks: list[Chunk] = []

    for table in doc.tables:
        metadata = _base_metadata(doc_id, doc.path.name, table.page, "table")
        metadata["table_index"] = table.index
        metadata["section"] = ""

        if len(table.markdown) <= 2500:
            chunks.append(Chunk(table.markdown, metadata))
            continue

        lines = table.markdown.splitlines()
        header = lines[:2]
        for start in range(2, len(lines), 40):
            part = "\n".join(header + lines[start : start + 40])
            chunks.append(Chunk(part, dict(metadata)))

    return chunks


def _image_chunks(
    doc: ExtractedDoc,
    doc_id: str,
    descriptions: dict[str, str],
) -> list[Chunk]:
    chunks: list[Chunk] = []

    for image in doc.images:
        description = descriptions.get(image.path.name, "").strip()
        text = description or (
            f"Image page {image.page}, figure sans description textuelle."
        )

        metadata = _base_metadata(doc_id, doc.path.name, image.page, "image")
        metadata["section"] = ""
        metadata["image_path"] = str(image.path.relative_to(ROOT)).replace("\\", "/")
        metadata["width"] = image.width
        metadata["height"] = image.height

        chunks.append(Chunk(text, metadata))

    return chunks


def chunk_document(
    doc: ExtractedDoc,
    doc_id: str,
    chunk_chars: int = 1200,
    overlap: int = 150,
    descriptions: dict[str, str] | None = None,
) -> list[Chunk]:
    """Produit tous les morceaux du document, triés par page."""
    chunks = _text_chunks(doc, doc_id, chunk_chars, overlap)
    chunks += _table_chunks(doc, doc_id)
    chunks += _image_chunks(doc, doc_id, descriptions or {})

    order = {"text": 0, "table": 1, "image": 2}
    chunks.sort(key=lambda chunk: (chunk.metadata["page"], order[chunk.metadata["kind"]]))
    return chunks
