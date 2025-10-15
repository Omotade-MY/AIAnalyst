from typing import List, Optional
import time
import uuid
import signal
import os
from langchain.schema import Document
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import AmazonKendraRetriever
from langchain.retrievers import EnsembleRetriever
from rag_system.config.settings import config
import logging

logger = logging.getLogger(__name__)

class TimeoutError(Exception):
    """Custom timeout exception"""
    pass

class TimeoutHandler:
    """Context manager for timeout operations"""
    def __init__(self, timeout_seconds):
        self.timeout_seconds = timeout_seconds
        self.old_handler = None
        self.start_time = None
    
    def __enter__(self):
        if os.name != 'nt':  # Unix-like systems
            self.old_handler = signal.signal(signal.SIGALRM, self._timeout_handler)
            signal.alarm(self.timeout_seconds)
        else:  # Windows
            self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if os.name != 'nt' and self.old_handler:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self.old_handler)
    
    def _timeout_handler(self, signum, frame):
        raise TimeoutError(f"Operation timed out after {self.timeout_seconds} seconds")
    
    def check_timeout(self):
        """Check if timeout has been reached (Windows fallback)"""
        if os.name == 'nt' and self.start_time:
            if time.time() - self.start_time > self.timeout_seconds:
                raise TimeoutError(f"Operation timed out after {self.timeout_seconds} seconds")

class RetrieverManager:
    def __init__(self, use_kendra: bool = False):
        """Initialize retriever manager with ChromaDB and optionally Kendra"""
        
        # Initialize embeddings
        logger.info(f"Initializing embeddings with model: {config.EMBEDDING_MODEL}")
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            google_api_key=config.GOOGLE_API_KEY
        )
        if not config.GOOGLE_API_KEY:
            logger.warning("GOOGLE_API_KEY is empty; embeddings will fail. Set it in .env")
        
        # Initialize ChromaDB with a fresh start
        self._initialize_qdrant_fresh()
        
        # Initialize retrievers list
        retrievers = []
        
        # Add Qdrant retriever
        self.qdrant_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.TOP_K}
        )
        retrievers.append(self.qdrant_retriever)
        
        # Add Kendra retriever if configured
        self.kendra_retriever = None
        if use_kendra and config.KENDRA_INDEX_ID:
            try:
                self.kendra_retriever = AmazonKendraRetriever(
                    index_id=config.KENDRA_INDEX_ID,
                    region_name=config.AWS_REGION,
                    top_k=3
                )
                retrievers.append(self.kendra_retriever)
                logger.info("Kendra retriever initialized")
            except Exception as e:
                logger.error(f"Failed to initialize Kendra: {e}")
        
        # Create ensemble retriever if we have multiple sources
        if len(retrievers) > 1:
            self.retriever = EnsembleRetriever(
                retrievers=retrievers,
                weights=[0.7, 0.3]  # Prioritize ChromaDB over Kendra
            )
        else:
            self.retriever = self.qdrant_retriever
    
    def _initialize_qdrant_fresh(self):
        """Initialize ChromaDB with a fresh, clean state"""
        logger.info("Getting or Initializing Qdrant DB with fresh state...")
        
        # Initialize fresh qdrant client

        try:
            client = QdrantClient(path=config.QDRANT_PERSIST_DIR)
            try:
            
                client.get_collection(collection_name=config.QDRANT_COLLECTION_NAME)
            except:
                client.create_collection(
                    collection_name=config,
                    vectors_config=VectorParams(size=768, distance=Distance.COSINE)  # text-embedding-004 produces 768-dim vectors
                )
                logger.info("Qdrant DB created successfully")
            
            self.vectorstore = Qdrant(
                client=client,
                collection_name=config.QDRANT_COLLECTION_NAME,
                embeddings=self.embeddings
            )
            
            logger.info("Qdrant DB initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize Qdrant DB: {e}")
            raise 
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to ChromaDB using the simplest, most reliable method"""
        if not documents:
            return
        
        total = len(documents)
        logger.info(f"Adding {total} documents to ChromaDB...")
        start_time = time.time()
        
        try:
            # Use the simplest method - let ChromaDB handle everything
            logger.info("Using vectorstore.add_documents() method...")
            print("Adding documents...")
            self.vectorstore.add_documents(documents)
            print("Documents added.")
            logger.info(f"Successfully added {total} documents in {time.time() - start_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to add documents with standard method: {e}")
            logger.info("Trying fallback method with smaller batches...")
            
            # Fallback: try with very small batches
            batch_size = 1  # Process one document at a time
            successful_adds = 0
            
            for i, doc in enumerate(documents, 1):
                try:
                    logger.info(f"Adding document {i}/{total}...")
                    self.vectorstore.add_documents([doc])
                    successful_adds += 1
                    logger.info(f"Document {i} added successfully")
                except Exception as doc_err:
                    logger.error(f"Failed to add document {i}: {doc_err}")
                    # Continue with remaining documents
                    continue
            
            logger.info(f"Fallback completed: {successful_adds}/{total} documents added successfully")
    
    
    def get_retriever(self):
        """Get the configured retriever"""
        return self.retriever
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Direct similarity search"""
        return self.vectorstore.similarity_search(query, k=k)
    
    def clear_vectorstore(self) -> None:
        """Clear the ChromaDB collection"""
        try:
            self._initialize_qdrant_fresh()
            logger.info("ChromaDB collection cleared and reinitialized")
        except Exception as e:
            logger.error(f"Error clearing ChromaDB: {e}")
