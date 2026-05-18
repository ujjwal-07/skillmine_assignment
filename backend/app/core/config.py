"""Application configuration — reads from .env file."""
from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    # LLM Providers
    GROQ_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""   # ← add this

    # Cost-aware model routing
    PLANNING_MODEL: str = "groq/llama-3.1-8b-instant"   #groq/llama-3.3-70b-versatile
    SYNTHESIS_MODEL: str = "groq/llama-3.3-70b-versatile" #groq/llama-3.3-70b-versatile

    # Web search
    TAVILY_API_KEY: str = ""

    # Vector Store
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    CHROMA_COLLECTION_NAME: str = "research_documents"

    # File storage
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_SIZE_MB: int = 50

    # Caching
    REDIS_URL: str = ""

    # Agent config
    MAX_CRITIC_ITERATIONS: int = 2
    MAX_TOKENS_PER_QUERY: int = 4096

    # CORS — accepts a comma-separated string from .env OR a list
    ALLOWED_ORIGINS: Union[List[str], str] = [
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
    ]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_allowed_origins(cls, v):
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    # Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RESULTS: int = 10


settings = Settings()
