"""Serveur MCP MaintiDoc.

Expose uniquement :
- lecture de l'historique des interventions ;
- préparation d'un ticket (brouillon).

L'approbation et le rejet ne sont PAS exposés ici : ce sont des actions
humaines, accessibles seulement depuis l'interface Streamlit.
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from maindoc import ops

server = MCPServer(
    name="MaintiDoc",
    instructions=(
        "Historique des interventions de maintenance et préparation de tickets. "
        "La préparation ne crée pas le ticket définitif : un humain doit valider."
    ),
)


@server.tool()
def search_interventions(query: str) -> str:
    """Recherche dans l'historique des interventions de maintenance.

    Args:
        query: mots-clés décrivant le symptôme, l'équipement ou la cause.
    """
    return ops.search_interventions(query)


@server.tool()
def get_intervention(intervention_id: int) -> str:
    """Retourne le détail d'une intervention par son identifiant."""
    return ops.get_intervention(intervention_id)


@server.tool()
def prepare_ticket(
    title: str,
    equipment: str,
    description: str,
    priority: str = "moyenne",
) -> str:
    """Prépare un ticket de maintenance en brouillon, sans le créer définitivement.

    Args:
        title: court titre du ticket.
        equipment: équipement concerné.
        description: ce qui a été observé et ce qui est proposé.
        priority: faible, moyenne ou haute.
    """
    return ops.prepare_ticket(title, equipment, description, priority)


if __name__ == "__main__":
    ops.init_db()
    host = os.getenv("MCP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_PORT", "8000"))
    print(f"Serveur MCP MaintiDoc sur http://{host}:{port}/mcp", flush=True)
    server.run(transport="streamable-http", host=host, port=port)
