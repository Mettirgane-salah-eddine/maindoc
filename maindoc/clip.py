"""Recherche d'images par CLIP (modèle open source HuggingFace).

Les images extraites des PDF sont vectorsées avec CLIP une fois (à
l'ingestion) puis comparées à une requête texte ou à une photo fournie par
le technicien. Les descriptions Ollama restent le texte indexé ; CLIP apporte
la similarité visuelle demandée dans l'énoncé.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .config import IMAGES_DIR, ROOT

MODEL_NAME = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")


@lru_cache(maxsize=1)
def _model():
    """Charge CLIP une seule fois par processus."""
    model = CLIPModel.from_pretrained(MODEL_NAME).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    return model, processor


def _unit(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


def _features(output) -> "torch.Tensor":
    """Compatibilité : selon les versions, CLIP renvoie un tenseur ou une sortie."""
    return getattr(output, "pooler_output", output)


@torch.no_grad()
def embed_texts(texts: list[str]) -> np.ndarray:
    """Embeddings CLIP normalisés pour une liste de textes."""
    model, processor = _model()
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    vectors = _features(model.get_text_features(**inputs))
    return _unit(vectors.float().numpy())


@torch.no_grad()
def embed_images(paths: list[Path]) -> np.ndarray:
    """Embeddings CLIP normalisés pour une liste de fichiers image."""
    model, processor = _model()
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    inputs = processor(images=images, return_tensors="pt", padding=True)
    vectors = _features(model.get_image_features(**inputs))
    return _unit(vectors.float().numpy())


def index_dir(doc_id: str) -> Path:
    return IMAGES_DIR / doc_id


def build_index(doc_id: str, image_paths: list[Path]) -> int:
    """Calcule et sauvegarde les vecteurs CLIP des images d'un document."""
    if not image_paths:
        return 0
    folder = index_dir(doc_id)
    folder.mkdir(parents=True, exist_ok=True)
    vectors = embed_images(image_paths)
    np.save(folder / "clip_vectors.npy", vectors)
    (folder / "clip_names.json").write_text(
        json.dumps([p.name for p in image_paths], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(image_paths)


def _load_doc(doc_id: str) -> tuple[np.ndarray | None, list[str], dict[str, str]]:
    folder = index_dir(doc_id)
    vector_file = folder / "clip_vectors.npy"
    names_file = folder / "clip_names.json"
    desc_file = folder / "descriptions.json"
    if not vector_file.exists() or not names_file.exists():
        return None, [], {}
    vectors = np.load(vector_file)
    names = json.loads(names_file.read_text(encoding="utf-8"))
    descriptions = {}
    if desc_file.exists():
        descriptions = json.loads(desc_file.read_text(encoding="utf-8"))
    return vectors, names, descriptions


def page_of(filename: str) -> int:
    match = re.search(r"p(\d+)_", filename)
    return int(match.group(1)) if match else 0


def search(
    query: str | None = None,
    image: Path | None = None,
    top_k: int = 5,
) -> list[dict]:
    """Images les plus proches d'une requête texte ou d'une photo.

    Chaque résultat contient : page, chemin, description, score.
    """
    if bool(query) == bool(image):
        raise ValueError("Fournir soit une requête texte, soit une image.")

    if query:
        vector = embed_texts([query])[0]
    else:
        vector = embed_images([image])[0]

    results: list[dict] = []
    for folder in sorted(IMAGES_DIR.glob("*")):
        if not folder.is_dir():
            continue
        vectors, names, descriptions = _load_doc(folder.name)
        if vectors is None or not names:
            continue
        scores = _unit(vectors) @ vector
        for position in np.argsort(-scores)[:top_k]:
            name = names[int(position)]
            results.append(
                {
                    "doc_id": folder.name,
                    "page": page_of(name),
                    "image_path": str((folder / name).relative_to(ROOT)).replace("\\", "/"),
                    "description": descriptions.get(name, "").strip(),
                    "score": float(scores[int(position)]),
                }
            )

    results.sort(key=lambda item: -item["score"])
    results = results[:top_k]

    # Une photo appartient à un document : on ne mélange pas les numéros de
    # page de deux PDF différents dans une même réponse.
    if image and results:
        best_doc = results[0]["doc_id"]
        results = [item for item in results if item["doc_id"] == best_doc]

    return results


def format_results(results: list[dict]) -> str:
    """Format lisible, avec des références [page N] pour la citation."""
    if not results:
        return "Aucune image similaire trouvée."
    blocks = []
    for rank, item in enumerate(results, start=1):
        blocks.append(
            f"[{rank}] [page {item['page']} · {item['doc_id']}] image : {item['image_path']} "
            f"(score CLIP {item['score']:.3f})\n{item['description'] or 'sans description'}"
        )
    return "\n\n".join(blocks)
