"""
Document ingestion service.

Pipeline:
  1. Load document (PDF/DOCX/TXT/MD) using appropriate loader
  2. Split into chunks with RecursiveCharacterTextSplitter
  3. Embed chunks using sentence-transformers
  4. Persist to ChromaDB with metadata (doc_id, filename, page, chunk_index)
"""
from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader
import pymupdf4llm
from markitdown import MarkItDown
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import get_logger
from app.services.vector_store import get_vector_store

logger = get_logger(__name__)


def _load_document(file_path: Path) -> List[Document]:
    """Load a document preserving tables and layout via Markdown conversion."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        logger.info("loading_pdf_with_pymupdf", path=str(file_path))
        # Extracts tables, headers, and formatting directly to Markdown
        md_text = pymupdf4llm.to_markdown(str(file_path))
        docs = [Document(page_content=md_text, metadata={"source": str(file_path)})]
        
    elif suffix in (".docx", ".xlsx", ".pptx", ".csv"):
        logger.info("loading_office_with_markitdown", path=str(file_path))
        # Handles complex DOCX/Excel tables seamlessly
        md = MarkItDown()
        result = md.convert(str(file_path))
        docs = [Document(page_content=result.text_content, metadata={"source": str(file_path)})]
        
    elif suffix in (".txt", ".md"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
    else:
        raise ValueError(f"No robust markdown loader configured for extension: {suffix}")

    logger.info("document_loaded", path=str(file_path))
    return docs


async def ingest_document(
    doc_id: str,
    file_path: Path,
    original_name: str,
) -> int:
    """
    Full ingestion pipeline for a single document.
    Returns the number of chunks created.
    """
    # 1. Load
    raw_docs = _load_document(file_path)

    # 2. Enrich metadata
    for doc in raw_docs:
        doc.metadata.update({
            "doc_id": doc_id,
            "filename": original_name,
            "source_type": "document",
        })

    # 3. Chunk — RecursiveCharacterTextSplitter for semantic chunking
    # We prioritize splitting on Markdown headers so tables (which use newlines) stay intact
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    # Add chunk index to metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    logger.info("document_chunked", doc_id=doc_id, chunk_count=len(chunks))

    # 4. Embed & store in ChromaDB
    vs = await get_vector_store()
    vs.add_documents(chunks)

    logger.info("document_embedded", doc_id=doc_id, chunks=len(chunks))
    return len(chunks)
