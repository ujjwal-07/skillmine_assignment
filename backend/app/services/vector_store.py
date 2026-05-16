"""
ChromaDB vector store singleton.
Persists to disk so the index survives restarts.
"""
from pathlib import Path
from typing import Optional

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_vector_store: Optional[Chroma] = None
_embeddings: Optional[HuggingFaceEmbeddings] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Lazy-load sentence-transformers embeddings.
    Using 'all-MiniLM-L6-v2' — fast, local, free, good quality.
    Replace with OpenAIEmbeddings() if you prefer.
    """
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("embeddings_loaded", model="all-MiniLM-L6-v2")
    return _embeddings


async def init_vector_store() -> None:
    """Called at app startup to ensure ChromaDB is ready."""
    global _vector_store
    persist_dir = Path(settings.CHROMA_PERSIST_DIR)
    persist_dir.mkdir(parents=True, exist_ok=True)

    _vector_store = Chroma(
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_dir),
    )
    count = _vector_store._collection.count()
    logger.info("chroma_ready", collection=settings.CHROMA_COLLECTION_NAME, vectors=count)


async def get_vector_store() -> Chroma:
    """Return the initialized vector store instance."""
    if _vector_store is None:
        await init_vector_store()
    return _vector_store  # type: ignore
