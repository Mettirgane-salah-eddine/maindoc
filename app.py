"""Interface Streamlit minimale : charger un PDF, poser une question, voir les sources."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from maindoc.agent import ask as ask_agent  # noqa: E402
from maindoc.answer import answer_question  # noqa: E402
from maindoc.config import RAW_DIR, ROOT  # noqa: E402
from maindoc import ops  # noqa: E402
from maindoc.ingest import IngestStats, ingest_pdf  # noqa: E402
from maindoc.store import count_chunks  # noqa: E402

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")
st.title("MaintiDoc")
st.caption(
    "Assistant documentaire : les réponses sont fondées sur le document indexé. "
    "Le système ne pilote aucun équipement."
)

with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Charger un PDF", type=["pdf"])

    if uploaded is not None:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        destination = RAW_DIR / uploaded.name
        if destination.exists() and not st.button("Remplacer le fichier"):
            st.info(f"Fichier déjà présent : {uploaded.name}")
        else:
            destination.write_bytes(uploaded.getvalue())
            st.success(f"Enregistré : {uploaded.name}")

    if st.button("Indexer le document", type="primary"):
        pdfs = sorted(RAW_DIR.glob("*.pdf"))
        if not pdfs:
            st.error("Chargez d'abord un PDF.")
        else:
            with st.spinner("Extraction, embeddings et indexation..."):
                started = time.perf_counter()
                try:
                    stats: IngestStats = ingest_pdf(pdfs[0], reset=True)
                except Exception as error:
                    st.error(f"Échec de l'indexation : {error}")
                else:
                    st.success(
                        f"{stats.chunks} morceaux indexés en "
                        f"{time.perf_counter() - started:.1f} s"
                    )
                    st.json(
                        {
                            "pages": stats.pages,
                            "tableaux": stats.tables,
                            "images": stats.images,
                            "images décrites": stats.described_images,
                        }
                    )

    st.divider()
    st.checkbox("Mode agent (LangChain)", value=False, key="agent_mode")
    st.metric("Morceaux en base", count_chunks())

question = st.text_input(
    "Question",
    placeholder="Que signifie ce voyant orange ? Consulte les dernières interventions.",
)

photo = st.file_uploader(
    "Photo du panneau de commande (optionnelle)",
    type=["png", "jpg", "jpeg"],
)
photo_path = None
if photo is not None:
    queries_dir = ROOT / "data" / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)
    photo_path = queries_dir / photo.name
    photo_path.write_bytes(photo.getvalue())
    st.image(str(photo_path), caption="Photo transmise à l'assistant", width=320)

if question:
    with st.spinner("Recherche et génération..."):
        try:
            if st.session_state.agent_mode:
                text, calls = ask_agent(question, image_path=photo_path)
            else:
                result = answer_question(question, image_path=photo_path)
                text = result.text
        except Exception as error:
            st.error(f"Erreur : {error}")
        else:
            st.subheader("Réponse")
            st.write(text)

            if st.session_state.agent_mode:
                st.subheader("Outils utilisés")
                if not calls:
                    st.info("Aucun outil appelé.")
                for call in calls:
                    st.write(
                        f"- **{call.name}** — `{call.argument}` "
                        f"— pages {call.pages or '—'}"
                    )
            else:
                st.subheader("Sources vérifiables")
                if not result.sources:
                    st.info("Aucune source.")
                for index, source in enumerate(result.sources, start=1):
                    with st.expander(
                        f"{index}. page {source.page} — {source.kind}"
                        + (f" — {source.section}" if source.section else "")
                    ):
                        st.write(source.text)
                        if source.image_path:
                            image = ROOT / source.image_path
                            if image.exists():
                                st.image(str(image), caption=source.image_path)

st.divider()
st.subheader("Tickets préparés")
st.caption(
    "L'agent prépare un brouillon. Seule une personne peut l'approuver "
    "ou le rejeter. L'agent n'a aucun accès à ces boutons."
)

tickets = ops.list_tickets()
if not tickets:
    st.info("Aucun ticket préparé pour le moment.")

for ticket in tickets:
    label = (
        f"#{ticket['id']} — {ticket['title']} — "
        f"{ticket['status']} — {ticket['equipment']}"
    )
    with st.expander(label):
        st.write(f"**Description** : {ticket['description']}")
        st.write(f"**Priorité** : {ticket['priority']}")
        st.write(f"**Préparé par** : {ticket['prepared_by']}")
        if ticket["approved_by"]:
            st.write(f"**Décision par** : {ticket['approved_by']}")
        if ticket["rejection_reason"]:
            st.write(f"**Motif du rejet** : {ticket['rejection_reason']}")

        if ticket["status"] == "en_attente":
            approver = st.text_input(
                "Nom de la personne qui valide",
                key=f"approver_{ticket['id']}",
            )
            reason = st.text_input(
                "Motif obligatoire en cas de rejet",
                key=f"reason_{ticket['id']}",
            )
            col_ok, col_no = st.columns(2)
            with col_ok:
                if st.button("Approuver", key=f"approve_{ticket['id']}"):
                    if not approver.strip():
                        st.error("Indiquez le nom de la personne qui valide.")
                    else:
                        st.success(ops.approve_ticket(ticket["id"], approver))
                        st.rerun()
            with col_no:
                if st.button("Rejeter", key=f"reject_{ticket['id']}"):
                    if not approver.strip() or not reason.strip():
                        st.error("Nom et motif de rejet sont obligatoires.")
                    else:
                        st.success(
                            ops.reject_ticket(ticket["id"], approver, reason)
                        )
                        st.rerun()
