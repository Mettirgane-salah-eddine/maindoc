"""Outils LangChain qui parlent au serveur MCP.

Le client MCP est ouvert pour chaque appel : c'est une connexion réelle au
serveur, pas un accès direct à la base. L'agent ne voit aucun outil
d'approbation.
"""

from __future__ import annotations

import asyncio

from langchain_core.tools import tool
from mcp.client import Client

from . import trace
from .config import settings


def _call(name: str, arguments: dict) -> str:
    async def run() -> str:
        async with Client(settings.mcp_url) as client:
            result = await client.call_tool(name, arguments)
            return "\n".join(
                item.text
                for item in result.content
                if getattr(item, "text", None)
            )

    return asyncio.run(run())


@tool
def historique_interventions(query: str) -> str:
    """Consulte l'historique des interventions de maintenance via MCP."""
    result = _call("search_interventions", {"query": query})
    trace.record("historique_interventions", query, result)
    return result


@tool
def detail_intervention(intervention_id: int) -> str:
    """Retourne le détail d'une intervention de maintenance via MCP."""
    result = _call("get_intervention", {"intervention_id": intervention_id})
    trace.record("detail_intervention", str(intervention_id), result)
    return result


@tool
def preparer_ticket(
    title: str,
    equipment: str,
    description: str,
    priority: str = "moyenne",
) -> str:
    """Prépare un brouillon de ticket via MCP, sans le créer définitivement."""
    result = _call(
        "prepare_ticket",
        {
            "title": title,
            "equipment": equipment,
            "description": description,
            "priority": priority,
        },
    )
    trace.record("preparer_ticket", title, result)
    return result
