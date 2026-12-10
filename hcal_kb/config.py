import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass
class Settings:
    arcadedb_url: str
    arcadedb_database: str
    arcadedb_user: str
    arcadedb_password: str
    litellm_base_url: str
    litellm_api_key: str
    chat_model: str
    embedding_model: str
    embedding_dimensions: int
    llm_timeout_seconds: int
    llm_max_retries: int
    llm_batch_size: int
    sso_cookie_file: str
    crawl_delay_seconds: float
    crawl_timeout_seconds: int
    max_pages: int
    user_agent: str
    data_dir: Path
    chunk_size_chars: int
    chunk_overlap_chars: int


def load_settings():
    load_dotenv()
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    llm_batch_size = int(os.getenv("LLM_BATCH_SIZE", "3"))
    if llm_batch_size < 1:
        raise ValueError("LLM_BATCH_SIZE must be at least 1")
    return Settings(
        arcadedb_url=os.getenv("ARCADEDB_URL", "http://localhost:2480").rstrip("/"),
        arcadedb_database=os.getenv("ARCADEDB_DATABASE", "hcal_ops"),
        arcadedb_user=os.getenv("ARCADEDB_USER", "root"),
        arcadedb_password=os.getenv("ARCADEDB_PASSWORD", ""),
        litellm_base_url=os.getenv("LITELLM_BASE_URL", "").rstrip("/"),
        litellm_api_key=os.getenv("LITELLM_API_KEY", ""),
        chat_model=os.getenv("LITELLM_CHAT_MODEL", "qwen3.8-27b-fp16"),
        embedding_model=os.getenv("LITELLM_EMBEDDING_MODEL", "e5-large-v2"),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "90")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
        llm_batch_size=llm_batch_size,
        sso_cookie_file=os.getenv("SSO_COOKIE_FILE", ""),
        crawl_delay_seconds=float(os.getenv("CRAWL_DELAY_SECONDS", "3")),
        crawl_timeout_seconds=int(os.getenv("CRAWL_TIMEOUT_SECONDS", "30")),
        max_pages=int(os.getenv("MAX_PAGES", "5")),
        user_agent=os.getenv(
            "USER_AGENT", "HCAL-Ops-KB-PoC/0.1 (contact: unset)"
        ),
        data_dir=data_dir,
        chunk_size_chars=int(os.getenv("CHUNK_SIZE_CHARS", "3500")),
        chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "300")),
    )


def load_sources(path):
    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    return config.get("sources", [])
