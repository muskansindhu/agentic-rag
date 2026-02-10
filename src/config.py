import os
from dataclasses import dataclass


@dataclass
class Settings:
    data_dir: str = os.getenv("DATA_DIR", "data")
    persist_dir: str = os.getenv("VECTOR_DB_DIR", ".vector_store")
    collection_name: str = os.getenv("VECTOR_DB_COLLECTION", "agentic_rag")
    vector_backend: str = os.getenv("VECTOR_BACKEND", "milvus")
    milvus_host: str = os.getenv("MILVUS_HOST", "127.0.0.1")
    milvus_port: str = os.getenv("MILVUS_PORT", "19530")
    milvus_collection: str = os.getenv("MILVUS_COLLECTION", "")

    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    enable_lexical: bool = os.getenv("ENABLE_LEXICAL", "1") == "1"
    lexical_top_k: int = int(os.getenv("LEXICAL_TOP_K", "5"))
