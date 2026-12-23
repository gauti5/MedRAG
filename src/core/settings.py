# Environment Variables

from functools import lru_cache # cache the variables inside the cache memory and App work faster
from dotenv import load_dotenv
import os

from pathlib import Path
from __future__ import annotations
from dataclasses import dataclass

load_dotenv()

# configuration of RAG pipeline
@dataclass(frozen=True)
class AppSettings:
    active_project: str
    qdrant_host: str
    qdrant_port: int
    groq_model: str
    embedding_model: str
    embedding_output_dimensionality: int
    embedding_batch_size: int
    chunk_size: int
    chunk_overlap: int
    query_mode: str
    similarity_top_k: int
    sparse_top_k: int
    hybrid_alpha: float
    
    @classmethod
    def from_env(cls) -> "AppSettings":
        return cls(
            active_project=os.getenv("ACTIVE_PROJECT", "medrag"),
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            groq_model=os.getenv("GROQ_MODEL", "GROQ_MODEL=openai/gpt-oss-120b"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            embedding_output_dimensionality=int(
                os.getenv("EMBEDDING_OUTPUT_DIMENSIONALITY", "384")
            ),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1024")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
            query_mode=os.getenv("VECTOR_STORE_QUERY_MODE", "default"),
            similarity_top_k=int(os.getenv("SIMILARITY_TOP_K", "8")),
            sparse_top_k=int(os.getenv("SPARSE_TOP_K", "8")),
            hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.5")),
        )
        
@lru_cache(maxsize=1) # stores latest results (if two times run, then stores 2nd one (latest))
def get_settings() -> AppSettings:
    return AppSettings.from_env()

def project_root() -> Path:
    return Path(__file__).resolve().parent[2]


    