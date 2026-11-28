"""Génération d'une réponse sourcée à partir des passages retrouvés.

Le LLM ne reçoit que les extraits issus de l'index. Il n'a aucun accès au
PDF, à la base ou à un outil d'écriture : il ne peut que reformuler ce
qu'on lui donne.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from pathlib import Path

from . import clip
from .config import settings
from .describe import describe_image
from .security import validate_question
from .store import retrieve

SYSTEM_PROMPT = """Tu es un assistant documentaire pour techniciens de maintenance.

Règles absolues :
- Réponds en français, uniquement à partir des extraits fournis.
- Chaque affirmation importante est suivie de sa référence sous la forme [p.12],
  en précisant le document quand plusieurs documents sont indexés.
- Si l'information n'est pas dans les extraits, réponds exactement :
  "Je ne trouve pas cette information dans le document fourni."
- Ne devine pas, n'ajoute pas de connaissance externe, ne invente aucune référence.
- Sois concis et concret."""


def _drop_contradictory_not_found(text: str) -> str:
    """Retire un 'je ne trouve pas' ajouté après une réponse déjà sourcée."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any("[p." in line for line in lines) and any(
        line.startswith("Je ne trouve pas") for line in lines
    ):
        lines = [line for line in lines if not line.startswith("Je ne trouve pas")]
    return "\n".join(lines)


def _sanitize_citations(text: str, sources: list["Source"]) -> str:
    """Supprime les références qui ne pointent pas vers une source récupérée."""
    valid_pages = {source.page for source in sources}

    def keep(match: re.Match) -> str:
        return match.group(0) if int(match.group(1)) in valid_pages else ""

    cleaned = re.sub(r"p\.(\d+)", keep, text)
    cleaned = re.sub(r"\[\s*,", "[", cleaned)
    cleaned = re.sub(r",\s*\]", "]", cleaned)
    cleaned = re.sub(r",\s*,", ",", cleaned).replace("[]", "").strip()

    if "[p." not in cleaned and valid_pages and "Je ne trouve pas" not in cleaned:
        cleaned += "\n\nSources consultées : " + ", ".join(
            f"p.{page}" for page in sorted(valid_pages)
        ) + "."

    return cleaned


@dataclass
class Source:
    page: int
    kind: str
    section: str
    text: str
    image_path: str | None = None


@dataclass
class Answer:
    text: str
    sources: list[Source]


def _build_context(nodes: list, max_chars: int = 6000) -> tuple[str, list[Source]]:
    parts: list[str] = []
    sources: list[Source] = []
    used = 0

    for node in nodes:
        metadata = node.metadata
        content = node.get_content().strip()
        header = (
            f"[{len(sources) + 1}] page {metadata.get('page')} "
            f"| document {metadata.get('source_doc_id', 'inconnu')} "
            f"| {metadata.get('kind')} "
            f"| {metadata.get('section', '')}"
        )
        image_path = metadata.get("image_path")
        if image_path:
            header += f" | image : {image_path}"

        block = f"{header}\n{content}"
        if used + len(block) > max_chars:
            break

        parts.append(block)
        sources.append(
            Source(
                page=int(metadata.get("page", 0)),
                kind=str(metadata.get("kind", "text")),
                section=str(metadata.get("section", "")),
                text=content,
                image_path=image_path,
            )
        )
        used += len(block)

    return "\n\n".join(parts), sources


def answer_question(
    query: str,
    top_k: int = 8,
    image_path: str | Path | None = None,
) -> Answer:
    """Récupère les passages pertinents puis fait générer une réponse par Ollama.

    Si une photo est fournie, elle est décrite puis comparée aux images du
    corpus avec CLIP ; les résultats sont ajoutés au contexte sourcé.
    """
    query = validate_question(query)
    nodes = retrieve(query, top_k=top_k)

    extra: list[Source] = []
    photo_block = ""
    if image_path:
        photo = Path(image_path)
        description = describe_image(photo)
        similar = clip.search(image=photo, top_k=3)
        lines = [f"Photo fournie par le technicien : {description}"]
        lines.append("Images du document les plus proches (CLIP) :")
        lines.append(clip.format_results(similar))
        photo_block = "\n".join(lines) + "\n\n"
        for item in similar:
            if item["page"]:
                extra.append(
                    Source(
                        page=item["page"],
                        kind="image-clip",
                        section="recherche visuelle",
                        text=item["description"] or item["image_path"],
                        image_path=item["image_path"],
                    )
                )

    if not nodes and not extra:
        return Answer(
            "Aucun passage pertinent n'a été trouvé dans le document indexé.",
            [],
        )

    context, sources = _build_context(nodes)
    sources.extend(extra)
    prompt = (
        f"Question du technicien : {query}\n\n"
        f"{photo_block}"
        f"Extraits du document :\n{context}\n\n"
        "Réponse :"
    )

    response = httpx.post(
        f"{settings.ollama_url}/api/generate",
        json={
            "model": settings.text_model,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192},
        },
        timeout=300,
    )
    response.raise_for_status()
    text = response.json().get("response", "").strip()

    cleaned = _sanitize_citations(text, sources)
    return Answer(_drop_contradictory_not_found(cleaned), sources)
