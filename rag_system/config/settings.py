import os
from dataclasses import dataclass
from typing import Optional
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

# Ensure a default USER_AGENT is present for Google SDKs if not set in environment
if not os.getenv("USER_AGENT"):
    os.environ["USER_AGENT"] = "AIAnalyst/1.0 (LangChain; Windows)"
@dataclass
class Config:
    # Gemini Settings
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "AIzaSyDaGOn9OI3gj-PRAdGpqLkNCK0GB--k72w")
    GEMINI_MODEL: str = "gemini-2.5-flash"
    
    # ChromaDB Settings
    QDRANT_PERSIST_DIR: str = "./qdrant_db"
    QDRANT_COLLECTION_NAME: str = "rag_collection"
    
    # AWS Kendra Settings (Optional)
    AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
    KENDRA_INDEX_ID: Optional[str] = os.getenv("KENDRA_INDEX_ID")
    
    # Memory Settings
    MEMORY_TYPE: str = os.getenv("MEMORY_TYPE", "sqlite")  # sqlite or postgres
    SQLITE_DB_PATH: str = "./checkpoints.db"
    POSTGRES_URL: str = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost/ragdb")
    
    # Retrieval Settings
    TOP_K: int = 5
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Embedding model
    EMBEDDING_MODEL: str = "models/text-embedding-004"

config = Config()
