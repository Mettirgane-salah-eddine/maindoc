"""Stockage vectoriel : embeddings et PGVector."""

from __future__ import annotations

import hashlib
import re

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from rank_bm25 import BM25Okapi
from sqlalchemy import create_engine, text

from .chunking import Chunk
from .config import settings
from .db import connection_params, database_url

_embed_model: HuggingFaceEmbedding | None = None


def get_embed_model() -> HuggingFaceEmbedding:
    """Modèle d'embeddings open source, chargé une seule fois."""
    global _embed_model
    if _embed_model is None:
        _embed_model = HuggingFaceEmbedding(
            model_name=settings.embed_model,
            device="cpu",
            embed_batch_size=8,
            max_length=512,
        )
    return _embed_model


def _physical_table() -> str:
    """PGVectorStore préfixe le nom de table configuré par 'data_'."""
    return f"data_{settings.table_name}"


def _drop_table() -> None:
    engine = create_engine(database_url())
    with engine.begin() as connection:
        for name in {settings.table_name, _physical_table()}:
            connection.execute(text(f'DROP TABLE IF EXISTS "{name}" CASCADE'))
    engine.dispose()


def get_vector_store(reset: bool = False) -> PGVectorStore:
    """Ouvre (ou recrée) la table PGVector."""
    params = connection_params()
    if reset:
        _drop_table()

    return PGVectorStore.from_params(
        database=params["database"],
        host=params["host"],
        password=params["password"],
        port=params["port"],
        user=params["user"],
        table_name=settings.table_name,
        embed_dim=settings.embed_dim,
        use_jsonb=True,
    )


def build_nodes(chunks: list[Chunk]) -> list[TextNode]:
    """Transforme les morceaux en noeuds LlamaIndex.

    Les métadonnées ne sont pas incluses dans l'embedding (le texte suffit),
    mais restent attachées au noeud pour la citation dans la réponse.
    """
    nodes: list[TextNode] = []

    for chunk in chunks:
        node = TextNode(text=chunk.text, metadata=chunk.metadata)
        node.excluded_embed_metadata_keys = list(chunk.metadata.keys())
        node.excluded_llm_metadata_keys = []
        nodes.append(node)

    return nodes


def index_chunks(chunks: list[Chunk], reset: bool = False) -> VectorStoreIndex:
    """Calcule les embeddings et insère les morceaux dans PostgreSQL."""
    store = get_vector_store(reset=reset)
    storage_context = StorageContext.from_defaults(vector_store=store)

    return VectorStoreIndex(
        nodes=build_nodes(chunks),
        storage_context=storage_context,
        embed_model=get_embed_model(),
        show_progress=True,
    )


def load_index() -> VectorStoreIndex:
    """Recharge l'index existant, sans recalculer les embeddings."""
    return VectorStoreIndex.from_vector_store(
        get_vector_store(),
        embed_model=get_embed_model(),
    )


def _tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9à-ÿ]+", value.lower())


def _key(text: str) -> str:
    """Clé stable pour fusionner les résultats des deux retrievers."""
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def all_nodes() -> list[TextNode]:
    """Recharge tous les morceaux stockés pour la recherche BM25."""
    engine = create_engine(database_url())
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(f'SELECT text, metadata_ FROM "{_physical_table()}"')
            ).fetchall()
    except Exception:
        return []
    finally:
        engine.dispose()

    nodes = []
    for content, metadata in rows:
        meta = dict(metadata or {})
        meta.pop("doc_id", None)
        nodes.append(TextNode(text=content, metadata=meta))
    return nodes


def retrieve(query: str, top_k: int = 8, hybrid: bool = True) -> list[NodeWithScore]:
    """Recherche hybride BM25 + vecteurs, fusionnée par RRF.

    La recherche vectorielle seule reste le fallback si BM25 échoue.
    """
    index = load_index()
    vector_hits = index.as_retriever(
        similarity_top_k=max(top_k * 3, 20)
    ).retrieve(query)

    if not hybrid:
        return vector_hits[:top_k]
    try:
        nodes = all_nodes()
        if not nodes:
            return vector_hits[:top_k]

        tokenized = [_tokens(node.get_content()) for node in nodes]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(_tokens(query))
        order = sorted(range(len(nodes)), key=lambda i: -scores[i])

        fused: dict[str, float] = {}
        by_key: dict[str, TextNode] = {}
        for rank, hit in enumerate(vector_hits, start=1):
            key = _key(hit.node.get_content())
            fused[key] = fused.get(key, 0.0) + 1.0 / (60 + rank)
            by_key[key] = hit.node
        for rank, position in enumerate(order[: max(top_k * 3, 20)], start=1):
            if scores[position] <= 0:
                continue
            key = _key(nodes[position].get_content())
            fused[key] = fused.get(key, 0.0) + 1.0 / (60 + rank)
            by_key.setdefault(key, nodes[position])

        ranked = sorted(fused.items(), key=lambda item: -item[1])[:top_k]
        return [NodeWithScore(node=by_key[key], score=score) for key, score in ranked]
    except Exception:
        return vector_hits[:top_k]


def count_chunks() -> int:
    """Nombre de morceaux stockés (0 si la table n'existe pas encore)."""
    engine = create_engine(database_url())
    try:
        with engine.connect() as connection:
            return int(
                connection.execute(
                    text(f'SELECT count(*) FROM "{_physical_table()}"')
                ).scalar_one()
            )
    except Exception:
        return 0
    finally:
        engine.dispose()
