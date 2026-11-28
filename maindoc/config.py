"""Configuration centralisée du projet MaintiDoc."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
PGDATA_DIR = DATA_DIR / "pgdata"

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str | None
    table_name: str
    embed_model: str
    embed_dim: int
    chunk_chars: int
    chunk_overlap: int
    ollama_url: str
    mcp_url: str
    text_model: str
    vision_model: str


def load_settings() -> Settings:
    return Settings(
        database_url=os.getenv("DATABASE_URL") or None,
        table_name=os.getenv("PGVECTOR_TABLE", "chunks"),
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-m3"),
        embed_dim=int(os.getenv("EMBED_DIM", "1024")),
        chunk_chars=int(os.getenv("CHUNK_CHARS", "1200")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        mcp_url=os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp"),
        text_model=os.getenv("TEXT_MODEL", "qwen2.5:7b"),
        vision_model=os.getenv("VISION_MODEL", "qwen2.5vl:3b"),
    )


settings = load_settings()
