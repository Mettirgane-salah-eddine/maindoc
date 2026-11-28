"""Historique des interventions et tickets.

Ces données ne sont pas vectorielles : elles vivent dans un SQLite local,
ce qui évite qu'un second processus ouvre la base PostgreSQL embarquée.
Les vecteurs, eux, restent dans PGVector.

Séparation des responsabilités :
- le serveur MCP expose la lecture et la préparation de brouillon ;
- l'approbation et le rejet ne sont exposés que dans l'interface, à un humain.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import DATA_DIR

DB_PATH = DATA_DIR / "ops.db"

SEED = [
    (
        "2026-09-04", "Convoyeur C3", "Voyant orange allumé au panneau de commande",
        "Capteur de porte fatigué : contact intermittent",
        "Remplacement du capteur de porte A17", "Mettirgane", "Capteur A17", 45,
    ),
    (
        "2026-09-11", "Convoyeur C3", "Arrêt sur voyant orange après 2 h de marche",
        "Pression d'air insuffisante sur le vérin de blocage",
        "Réglage du détendeur à 6 bar et contrôle de fuite", "Assad", "Joint 8 mm", 30,
    ),
    (
        "2026-09-22", "Presse P1", "Voyant orange + perte de cadence",
        "Courroie d'entraînement désalignée",
        "Réalignement et retensionnement de la courroie", "Mettirgane", "Courroie B42", 70,
    ),
    (
        "2026-10-02", "Convoyeur C3", "Message 'Surcharge' au démarrage",
        "Capteur de poids non étalonné après maintenance",
        "Recalibration du capteur de poids", "Assad", "Aucune", 25,
    ),
    (
        "2026-10-15", "Panneau commande C3", "Voyant orange clignotant, aucun défaut affiché",
        "Connecteur du faisceau oxydé",
        "Nettoyage des contacts et remplacement du connecteur", "Mettirgane", "Connecteur 12 p.", 55,
    ),
    (
        "2026-10-28", "Presse P1", "Voyant orange au changement d'outil",
        "Fin de course mal positionné",
        "Repositionnement du fin de course et test sur 3 cycles", "Assad", "Aucune", 40,
    ),
    (
        "2026-11-06", "Convoyeur C3", "Voyant orange intermittent par temps froid",
        "Alimentation 24 V instable sur l'armoire",
        "Remplacement de l'alimentation 24 V", "Mettirgane", "Alim 24 V / 5 A", 90,
    ),
    (
        "2026-11-19", "Convoyeur C3", "Voyant orange permanent, tapis arrêté",
        "Détecteur de présence encrassé",
        "Nettoyage du détecteur et contrôle du câblage", "Assad", "Aucune", 20,
    ),
]


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def init_db() -> None:
    """Crée les tables et charge les interventions de démonstration."""
    with connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                equipment TEXT NOT NULL,
                symptom TEXT NOT NULL,
                cause TEXT NOT NULL,
                action TEXT NOT NULL,
                technician TEXT NOT NULL,
                parts TEXT,
                downtime_min INTEGER
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                equipment TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'en_attente',
                prepared_by TEXT NOT NULL,
                approved_by TEXT,
                approved_at TEXT,
                rejection_reason TEXT
            )
            """
        )

        count = connection.execute("SELECT count(*) FROM interventions").fetchone()[0]
        if count == 0:
            connection.executemany(
                """
                INSERT INTO interventions
                (date, equipment, symptom, cause, action, technician, parts, downtime_min)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                SEED,
            )


def _format_intervention(row: sqlite3.Row) -> str:
    return (
        f"Intervention #{row['id']} — {row['date']} — {row['equipment']}\n"
        f"  Symptôme : {row['symptom']}\n"
        f"  Cause : {row['cause']}\n"
        f"  Action : {row['action']}\n"
        f"  Technicien : {row['technician']} — pièces : {row['parts']} "
        f"— arrêt : {row['downtime_min']} min"
    )


def search_interventions(query: str, limit: int = 5) -> str:
    """Recherche simple dans l'historique, avec scored par mots-clés."""
    init_db()
    terms = [term.lower() for term in query.split() if len(term) > 2]
    if not terms:
        terms = [query.lower()]

    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM interventions ORDER BY date DESC"
        ).fetchall()

    scored = []
    for row in rows:
        haystack = " ".join(
            str(row[key] or "").lower()
            for key in ("equipment", "symptom", "cause", "action", "parts")
        )
        score = sum(1 for term in terms if term in haystack)
        if score:
            scored.append((score, row))

    scored.sort(key=lambda item: -item[0])
    if not scored:
        return "Aucune intervention correspondante dans l'historique."

    return "\n\n".join(
        _format_intervention(row) for _, row in scored[:limit]
    )


def get_intervention(intervention_id: int) -> str:
    init_db()
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM interventions WHERE id = ?", (intervention_id,)
        ).fetchone()
    return _format_intervention(row) if row else "Intervention introuvable."


def prepare_ticket(
    title: str,
    equipment: str,
    description: str,
    priority: str = "moyenne",
) -> str:
    """Crée un brouillon. Aucune création définitive, aucune approbation."""
    init_db()
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO tickets
            (created_at, equipment, title, description, priority, status, prepared_by)
            VALUES (?, ?, ?, ?, ?, 'en_attente', 'agent')
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                equipment,
                title,
                description,
                priority,
            ),
        )
        ticket_id = cursor.lastrowid

    return (
        f"Ticket #{ticket_id} préparé (statut : en attente de validation). "
        "Il n'est pas créé définitivement : un humain doit l'approuver."
    )


def list_tickets() -> list[sqlite3.Row]:
    init_db()
    with connect() as connection:
        return connection.execute(
            "SELECT * FROM tickets ORDER BY id DESC"
        ).fetchall()


def approve_ticket(ticket_id: int, approver: str) -> str:
    """Action humaine : approbation nominative d'un ticket préparé."""
    init_db()
    with connect() as connection:
        row = connection.execute(
            "SELECT status FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        if not row:
            return "Ticket introuvable."
        if row["status"] != "en_attente":
            return f"Ticket #{ticket_id} : statut {row['status']}, approbation impossible."

        connection.execute(
            """
            UPDATE tickets
            SET status = 'approuve', approved_by = ?, approved_at = ?
            WHERE id = ?
            """,
            (
                approver.strip(),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ticket_id,
            ),
        )
    return f"Ticket #{ticket_id} approuvé par {approver.strip()}."


def reject_ticket(ticket_id: int, approver: str, reason: str) -> str:
    """Action humaine : rejet motivé d'un ticket préparé."""
    init_db()
    if not reason.strip():
        return "Un motif de rejet est obligatoire."

    with connect() as connection:
        row = connection.execute(
            "SELECT status FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        if not row:
            return "Ticket introuvable."
        if row["status"] != "en_attente":
            return f"Ticket #{ticket_id} : statut {row['status']}, rejet impossible."

        connection.execute(
            """
            UPDATE tickets
            SET status = 'rejete', approved_by = ?, rejection_reason = ?
            WHERE id = ?
            """,
            (approver.strip(), reason.strip(), ticket_id),
        )
    return f"Ticket #{ticket_id} rejeté par {approver.strip()}."
