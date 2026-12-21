"""Application configuration loaded from environment variables."""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_db_path() -> str:
    return "/tmp/documind.db" if os.getenv("VERCEL") else "./data/documind.db"


class Settings(BaseSettings):
    app_env: str = "development"
    log_level: str = "INFO"
    database_path: str = _default_db_path()
    chunk_size: int = 450
    chunk_overlap: int = 80
    top_k_default: int = 3
    rrf_k: int = 60
    gemini_api_key: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
