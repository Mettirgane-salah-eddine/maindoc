"""Descriptions d'images hors ligne, via un modèle de vision Ollama.

Ce traitement se fait en lot, une seule fois : au moment de la question,
seul le modèle de texte est chargé. C'est ce qui permet de tenir sur 8 Go
de VRAM.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx

from .config import IMAGES_DIR, settings

SUPPORTED = {".png", ".jpg", ".jpeg", ".webp"}

PROMPT = """Décris cette image technique en français, en 3 phrases maximum.
Dis ce qui est visible : objet, panneau, voyants, symboles, légendes, schéma.
Ne suppose rien. Si l'image est illisible, dis-le."""


def ollama_ready() -> bool:
    try:
        response = httpx.get(f"{settings.ollama_url}/api/tags", timeout=5)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def describe_image(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    payload = {
        "model": settings.vision_model,
        "prompt": PROMPT,
        "images": [encoded],
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }

    response = httpx.post(
        f"{settings.ollama_url}/api/generate",
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def describe_document(doc_id: str, force: bool = False) -> dict[str, str]:
    """Décrit toutes les images d'un document, en reprenant là où on s'est arrêté."""
    folder = IMAGES_DIR / doc_id
    if not folder.exists():
        raise FileNotFoundError(f"Aucune image pour le document '{doc_id}' : {folder}")

    output = folder / "descriptions.json"
    descriptions: dict[str, str] = {}
    if output.exists() and not force:
        descriptions = json.loads(output.read_text(encoding="utf-8"))

    images = sorted(
        path for path in folder.iterdir() if path.suffix.lower() in SUPPORTED
    )

    for index, image in enumerate(images, start=1):
        if image.name in descriptions and descriptions[image.name]:
            continue

        print(f"[{index}/{len(images)}] {image.name}", flush=True)
        descriptions[image.name] = describe_image(image)
        output.write_text(
            json.dumps(descriptions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return descriptions
