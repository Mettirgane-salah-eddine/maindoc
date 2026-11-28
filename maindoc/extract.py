"""Extraction d'un PDF : texte, tableaux et images.

- LlamaIndex (PyMuPDFReader) : analyse du PDF, texte page par page ;
- PyMuPDF (fitz)             : blocs de texte et images, avec coordonnées ;
- pdfplumber                 : tableaux, convertis en Markdown pour rester
                              lisibles par un modèle de langage.

Le texte LlamaIndex sert de référence par page : s'il manque des blocs
au découpage structurel, la page est complétée avec ce texte.

Les blocs de texte situés dans un tableau sont ignorés : le tableau est
indexé une seule fois, en Markdown, plutôt que dupliqué en texte brut.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
import pymupdf as fitz
from llama_index.readers.file import PyMuPDFReader

BBox = tuple[float, float, float, float]


@dataclass
class TextBlock:
    page: int
    text: str
    size: float
    bbox: BBox
    heading: bool = False


@dataclass
class TableItem:
    page: int
    index: int
    markdown: str


@dataclass
class ImageItem:
    page: int
    xref: int
    path: Path
    width: int
    height: int


@dataclass
class ExtractedDoc:
    path: Path
    pages: int
    blocks: list[TextBlock] = field(default_factory=list)
    tables: list[TableItem] = field(default_factory=list)
    images: list[ImageItem] = field(default_factory=list)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _rows_to_markdown(rows: list[list[str | None]]) -> str:
    """Convertit les lignes d'un tableau en tableau Markdown."""
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [_clean(cell or "").replace("|", "\\|") for cell in row]
        if any(cells):
            cleaned.append(cells)

    if len(cleaned) < 2:
        return ""

    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]

    header, *body = cleaned
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * width) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _intersection_ratio(bbox: BBox, boxes: list[BBox]) -> float:
    """Part de la surface du bloc couverte par les tableaux de la page."""
    x0, y0, x1, y1 = bbox
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0:
        return 0.0

    covered = 0.0
    for tx0, ty0, tx1, ty1 in boxes:
        ix0, iy0 = max(x0, tx0), max(y0, ty0)
        ix1, iy1 = min(x1, tx1), min(y1, ty1)
        if ix1 > ix0 and iy1 > iy0:
            covered += (ix1 - ix0) * (iy1 - iy0)

    return covered / area


def _mark_headings(blocks: list[TextBlock]) -> None:
    """Marque comme titre les blocs nettement plus grands que le corps de texte."""
    if not blocks:
        return

    weighted_sizes: list[float] = []
    for block in blocks:
        weight = max(1, min(len(block.text), 120) // 20)
        weighted_sizes.extend([block.size] * weight)

    body_size = statistics.median(weighted_sizes)
    if body_size <= 0:
        return

    for block in blocks:
        block.heading = block.size >= body_size * 1.12 and len(block.text) <= 120


def llamaindex_pages(pdf_path: Path) -> dict[int, str]:
    """Analyse le PDF avec LlamaIndex et retourne le texte de chaque page."""
    documents = PyMuPDFReader().load_data(file_path=str(pdf_path))
    pages: dict[int, str] = {}
    for document in documents:
        try:
            number = int(document.metadata.get("source", 0))
        except (TypeError, ValueError):
            number = len(pages) + 1
        if number > 0:
            pages[number] = _clean(document.text)
    return pages


def extract_pdf(pdf_path: Path, images_dir: Path) -> ExtractedDoc:
    """Extrait texte, tableaux et images d'un PDF."""
    pdf_path = Path(pdf_path)
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    # LlamaIndex analyse le PDF et fournit le texte de référence par page.
    li_pages = llamaindex_pages(pdf_path)

    tables: list[TableItem] = []
    table_boxes: dict[int, list[BBox]] = {}

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            for table_index, table in enumerate(page.find_tables()):
                markdown = _rows_to_markdown(table.extract())
                if not markdown:
                    continue
                tables.append(TableItem(page_no, table_index, markdown))
                table_boxes.setdefault(page_no, []).append(tuple(table.bbox))

    blocks: list[TextBlock] = []
    images: list[ImageItem] = []
    seen_xrefs: set[int] = set()

    with fitz.open(str(pdf_path)) as doc:
        pages = max(doc.page_count, len(li_pages))

        for page_no, page in enumerate(doc, start=1):
            data = page.get_text("dict")

            for block in data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                spans = [
                    span
                    for line in block.get("lines", [])
                    for span in line.get("spans", [])
                ]
                text = _clean(" ".join(span.get("text", "") for span in spans))
                if not text:
                    continue

                bbox: BBox = tuple(block["bbox"])
                if _intersection_ratio(bbox, table_boxes.get(page_no, [])) > 0.5:
                    continue

                size = max((span.get("size", 0.0) for span in spans), default=0.0)
                blocks.append(TextBlock(page_no, text, size, bbox))

            # Filet de sécurité : le texte LlamaIndex complète une page dont
            # le découpage structurel n'a extrait que peu ou pas de texte.
            reference = li_pages.get(page_no, "")
            extracted = sum(
                len(block.text) for block in blocks if block.page == page_no
            )
            if reference and extracted < 0.6 * len(reference):
                blocks.append(
                    TextBlock(page_no, reference, 12.0, (0.0, 0.0, 0.0, 0.0))
                )

            for image in page.get_images(full=True):
                xref = image[0]
                if xref in seen_xrefs:
                    continue

                info = doc.extract_image(xref)
                width, height = info.get("width", 0), info.get("height", 0)
                if width < 80 or height < 80:
                    continue

                ext = info.get("ext", "png")
                if ext in {"jpx", "jbig2", "jb2"}:
                    pixmap = fitz.Pixmap(doc, xref)
                    path = images_dir / f"p{page_no:03d}_x{xref}.png"
                    pixmap.save(str(path))
                else:
                    path = images_dir / f"p{page_no:03d}_x{xref}.{ext}"
                    path.write_bytes(info["image"])

                seen_xrefs.add(xref)
                images.append(ImageItem(page_no, xref, path, width, height))

    _mark_headings(blocks)

    return ExtractedDoc(
        path=pdf_path,
        pages=pages,
        blocks=blocks,
        tables=tables,
        images=images,
    )
