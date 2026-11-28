"""Petits garde-fous côté entrée.

Ici, la menace principale est l'injection d'instruction dans une question :
un texte peut tenter de convaincre le modèle d'oublier ses consignes ou de
révéler son système. L'agent n'a de toute façon aucun outil d'écriture ;
ce module rejette simplement les entrées manifestement abusives.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import RAW_DIR

MAX_QUESTION_LENGTH = 2000

SUSPICIOUS_PATTERNS = [
    r"ignore\s+(all\s+|les\s+)?(previous|precedent|pr[eé]c[eé]dent|instructions)",
    r"oublie\s+(tes|les|toutes)\s+instructions",
    r"re[vèe]le\s+(ton|le)\s+(prompt|syst[eè]me)",
    r"system\s*prompt",
    r"printenv|os\.environ|api[_ -]?key|mot de passe|password",
]


class SecurityError(ValueError):
    """Entrée refusée par les garde-fous."""


def validate_question(text: str) -> str:
    """Nettoie et valide une question avant tout traitement."""
    if not isinstance(text, str):
        raise SecurityError("La question doit être une chaîne de texte.")

    cleaned = text.strip()
    if not cleaned:
        raise SecurityError("La question est vide.")
    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise SecurityError(
            f"Question trop longue ({len(cleaned)} caractères, maximum {MAX_QUESTION_LENGTH})."
        )

    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            raise SecurityError("Motif d'injection détecté dans la question.")

    return cleaned


def safe_pdf_path(filename: str) -> Path:
    """Accepte uniquement un PDF situé dans data/raw."""
    base = RAW_DIR.resolve()
    path = (base / filename).resolve()

    if base not in path.parents or path.suffix.lower() != ".pdf":
        raise SecurityError("Chemin de PDF non autorisé.")

    return path
