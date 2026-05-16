"""
Document upload & management endpoints.
POST /documents/upload  — upload a file, ingest into vector store
GET  /documents/        — list all uploaded documents
DELETE /documents/{id}  — remove a document from vector store
"""
import os
import uuid
import time
from pathlib import Path
from typing import List

import aiofiles
from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import get_logger
from app.models.schemas import DocumentResponse, DocumentListResponse
from app.services.ingestion import ingest_document

logger = get_logger(__name__)
router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# In-memory document registry (replace with a DB for production)
_documents: dict[str, dict] = {}


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Accept a document upload, save it to disk, and trigger async ingestion
    into the vector store.
    """
    # Validate extension
    logger.info(
    "document_received herer",
            )
    print("Data we have received")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Validate size
    content = await file.read()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.MAX_UPLOAD_SIZE_MB} MB",
        )

    # Save to disk
    doc_id = str(uuid.uuid4())
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / f"{doc_id}{suffix}"

    async with aiofiles.open(save_path, "wb") as f:
        await f.write(content)

    logger.info(
        "document_saved",
        doc_id=doc_id,
        filename=file.filename,
        size_bytes=len(content),
    )

    # Register document
    doc_record = {
        "id": doc_id,
        "filename": file.filename,
        "file_type": suffix.lstrip("."),
        "size_bytes": len(content),
        "file_path": str(save_path),
        "status": "processing",
        "uploaded_at": time.time(),
        "chunk_count": 0,
    }
    _documents[doc_id] = doc_record

    # Trigger background ingestion
    background_tasks.add_task(_ingest_background, doc_id, save_path, file.filename or "")

    return DocumentResponse(**doc_record)


async def _ingest_background(doc_id: str, file_path: Path, original_name: str):
    """Background task to chunk and embed the document."""
    try:
        chunk_count = await ingest_document(
            doc_id=doc_id,
            file_path=file_path,
            original_name=original_name,
        )
        _documents[doc_id]["status"] = "ready"
        _documents[doc_id]["chunk_count"] = chunk_count
        logger.info("document_ingested", doc_id=doc_id, chunks=chunk_count)
    except Exception as e:
        _documents[doc_id]["status"] = "error"
        _documents[doc_id]["error"] = str(e)
        logger.error("document_ingestion_failed", doc_id=doc_id, error=str(e))


@router.get("/", response_model=DocumentListResponse)
async def list_documents():
    """Return all uploaded documents and their ingestion status."""
    return DocumentListResponse(
        documents=[DocumentResponse(**doc) for doc in _documents.values()],
        total=len(_documents),
    )


@router.get("/{doc_id}", response_model=DocumentResponse)
async def get_document(doc_id: str):
    """Get a specific document by ID."""
    doc = _documents.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentResponse(**doc)


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document from the registry and remove its vectors from ChromaDB."""
    doc = _documents.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove file
    try:
        os.remove(doc["file_path"])
    except FileNotFoundError:
        pass

    # TODO: Remove vectors from ChromaDB by doc_id metadata filter
    # await vector_store.delete(where={"doc_id": doc_id})

    del _documents[doc_id]
    logger.info("document_deleted", doc_id=doc_id)
    return {"message": "Document deleted", "doc_id": doc_id}
