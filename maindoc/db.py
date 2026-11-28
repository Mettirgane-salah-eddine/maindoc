"""Connexion PostgreSQL.

Deux modes :
- DATABASE_URL défini  -> on l'utilise (Docker ou base distante) ;
- sinon               -> serveur PostgreSQL embarqué (pgserver) dans data/pgdata.

pgserver démarre un vrai PostgreSQL avec l'extension pgvector déjà incluse,
ce qui évite Docker pour le développement sur Windows.
"""

from __future__ import annotations

from urllib.parse import urlparse

import pgserver

from .config import PGDATA_DIR, settings

_server: pgserver.PostgresServer | None = None


def database_url() -> str:
    """Retourne l'URL PostgreSQL active et démarre la base embarquée si besoin."""
    global _server

    if settings.database_url:
        return settings.database_url

    if _server is None:
        PGDATA_DIR.mkdir(parents=True, exist_ok=True)
        _server = pgserver.get_server(str(PGDATA_DIR))

    return _server.get_uri()


def connection_params() -> dict[str, object]:
    """Décompose l'URL en paramètres attendus par PGVectorStore."""
    url = urlparse(database_url())
    return {
        "host": url.hostname or "127.0.0.1",
        "port": url.port or 5432,
        "user": url.username or "postgres",
        "password": url.password or "",
        "database": (url.path or "/postgres").lstrip("/") or "postgres",
    }
