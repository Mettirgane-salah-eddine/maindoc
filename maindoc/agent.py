"""Couche agentique LangChain : l'agent choisit lui-même ses outils.

Outils disponibles :
- chercher_texte : passages de texte et tableaux ;
- chercher_image : images décrites ;
- lire_page : contenu complet d'une page citée.

Chaque appel est journalisé pour rendre le raisonnement visible dans
l'interface. L'agent n'a aucun outil d'écriture.
"""

from __future__ import annotations

import re

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from sqlalchemy import create_engine, text as sql_text

from pathlib import Path

from . import clip, trace
from .config import settings
from .db import database_url
from .describe import describe_image
from .mcp_client import detail_intervention, historique_interventions, preparer_ticket
from .security import validate_question
from .store import _physical_table, retrieve

_agent = None


def _drop_contradictory_not_found(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any("[p." in line for line in lines) and any(
        line.startswith("Je ne trouve pas") for line in lines
    ):
        lines = [line for line in lines if not line.startswith("Je ne trouve pas")]
    return "\n".join(lines)


SYSTEM_PROMPT = """Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance.

Tu dois TOUJOURS appeler au moins un outil avant de répondre :
- pour une question sur le texte ou un tableau, appelle chercher_texte ;
- pour une question sur une image, un schéma ou une figure, appelle chercher_image ;
- pour retrouver une image ressemblant à une description ou à une photo,
  appelle images_similaires (recherche CLIP) ;
- pour une page précise, appelle lire_page ;
- pour l'historique des interventions, appelle historique_interventions ;
- pour le détail d'une intervention, appelle detail_intervention ;
- si le contexte justifie une action (cause récurrente, risque, arrêt en cours),
  appelle preparer_ticket pour préparer un brouillon ; tu ne le crées pas définitivement.

Tu ne peux pas approuver un ticket : seul un humain le peut.
Réponds en français, uniquement à partir de ce que les outils te renvoient.
Cite chaque affirmation importante avec [p.numéro].
Si l'information n'est pas dans le document, dis : "Je ne trouve pas cette information dans le document fourni."
Tu ne pilotes aucun équipement et tu ne crées aucun ticket."""


def tool_calls():
    """Copie des appels d'outils de la dernière question."""
    return trace.calls()


def reset_tool_calls() -> None:
    trace.reset()


def _retrieve(query: str, kinds: set[str] | None, top_k: int = 8):
    nodes = retrieve(query, top_k=20)
    if kinds:
        nodes = [node for node in nodes if node.metadata.get("kind") in kinds]
    return nodes[:top_k]


def _format(nodes) -> str:
    blocks = []
    for node in nodes:
        metadata = node.metadata
        header = (
            f"[page {metadata.get('page')} | {metadata.get('source_doc_id', 'inconnu')} "
            f"| {metadata.get('kind')} | {metadata.get('section', '')}]"
        )
        if metadata.get("image_path"):
            header += f" | image : {metadata['image_path']}"
        blocks.append(f"{header}\n{node.get_content()}")
    return "\n\n".join(blocks) if blocks else "Aucun passage trouvé."


@tool
def chercher_texte(query: str) -> str:
    """Recherche des passages de texte et des tableaux dans le document indexé."""
    result = _format(_retrieve(query, {"text", "table"}))
    trace.record("chercher_texte", query, result)
    return result


@tool
def chercher_image(query: str) -> str:
    """Recherche des images décrites dans le document indexé."""
    result = _format(_retrieve(query, {"image"}))
    trace.record("chercher_image", query, result)
    return result


@tool
def images_similaires(requete: str) -> str:
    """Trouve les images du corpus les plus proches d'une description (CLIP)."""
    results = clip.search(query=requete, top_k=5)
    text = clip.format_results(results)
    trace.record("images_similaires", requete, text)
    return text


@tool
def lire_page(page: int) -> str:
    """Lit tout le contenu indexé d'une page précise du document."""
    engine = create_engine(database_url())
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                sql_text(
                    f'SELECT text FROM "{_physical_table()}" '
                    "WHERE metadata_->>'page' = :page ORDER BY id"
                ),
                {"page": str(page)},
            ).fetchall()
    finally:
        engine.dispose()

    result = "\n".join(row[0] for row in rows)
    result = f"[page {page}]\n" + (result or "Aucun contenu pour cette page.")
    trace.record("lire_page", str(page), result)
    return result


def get_agent():
    """Construit l'agent une seule fois."""
    global _agent
    if _agent is None:
        model = ChatOllama(
            model=settings.text_model,
            base_url=settings.ollama_url,
            temperature=0.1,
            num_ctx=8192,
        )
        _agent = create_agent(
            model=model,
            tools=[
                chercher_texte,
                chercher_image,
                images_similaires,
                lire_page,
                historique_interventions,
                detail_intervention,
                preparer_ticket,
            ],
            system_prompt=SYSTEM_PROMPT,
        )
    return _agent


def ask(
    query: str,
    image_path: str | Path | None = None,
) -> tuple[str, list[ToolCall]]:
    """Pose une question à l'agent, avec une photo optionnelle."""
    query = validate_question(query)
    reset_tool_calls()

    if image_path:
        photo = Path(image_path)
        description = describe_image(photo)
        similar = clip.search(image=photo, top_k=3)
        report = (
            f"Photo fournie : {description}\n\n"
            f"Images similaires du document (CLIP) :\n{clip.format_results(similar)}"
        )
        trace.record("analyser_photo", str(photo), report)
        query = f"{query}\n\n[Analyse de la photo fournie]\n{report}"

    result = get_agent().invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    messages = result.get("messages", [])
    answer = messages[-1].content if messages else ""
    calls = tool_calls()

    pages = sorted({page for call in calls for page in call.pages})

    def keep(match: re.Match) -> str:
        return match.group(0) if int(match.group(1)) in pages else ""

    answer = re.sub(r"p\.(\d+)", keep, answer)
    answer = re.sub(r"\[\s*,", "[", answer)
    answer = re.sub(r",\s*\]", "]", answer)
    answer = re.sub(r",\s*,", ",", answer).replace("[]", "").strip()

    if "[p." not in answer and pages and "Je ne trouve pas" not in answer:
        answer += "\n\nSources consultées : " + ", ".join(
            f"p.{page}" for page in pages
        ) + "."

    return _drop_contradictory_not_found(answer), calls
