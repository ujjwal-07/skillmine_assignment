"""
ResearchMind Backend — FastAPI Application Entry Point
"""
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.logging import get_logger, setup_logging
from app.services.vector_store import init_vector_store

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — startup & shutdown hooks."""
    setup_logging()
    logger.info("Starting ResearchMind backend", env=settings.APP_ENV)

    # Initialize ChromaDB (creates/loads the persistent collection)
    await init_vector_store()
    logger.info("Vector store initialized", persist_dir=settings.CHROMA_PERSIST_DIR)

    yield

    logger.info("Shutting down ResearchMind backend")


app = FastAPI(
    title="ResearchMind API",
    description="AI-powered multi-source research assistant using LangGraph agents",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REQUEST LOGGING MIDDLEWARE ─────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "http_request",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=round(latency_ms, 2),
    )
    return response


# ── HEALTH CHECK ───────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "version": "1.0.0"}


# ── API ROUTES ─────────────────────────────────────────────────────────────────
app.include_router(api_router)
