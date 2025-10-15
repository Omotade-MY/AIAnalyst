from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain.vectorstores import Chroma
from langchain.embeddings import GoogleGenerativeAIEmbeddings  # for Gemini embeddings
from langchain.schema import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

# If you plan to use a chat / LLM for generation:
from langchain.chat_models import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA, ConversationalRetrievalChain

# ========== Vector Store Abstraction ==========

class BaseVectorStore(ABC):
    """Abstract base class for vector stores to allow interchangeability."""
    
    @abstractmethod
    def add_documents(self, docs: List[Document]) -> None:
        """Add documents / embeddings to the store."""
        ...
    
    @abstractmethod
    def as_retriever(self, **kwargs) -> Any:
        """Return a LangChain Retriever (or equivalent) interface."""
        ...
    
    @abstractmethod
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Direct similarity search fallback."""
        ...

class ChromaVectorStore(BaseVectorStore):
    def __init__(
        self,
        collection_name: str = "rag_collection",
        persist_directory: str = "./chroma_db",
        embedding_model: Optional[Any] = None,
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model or GoogleGenerativeAIEmbeddings()
        # initialize or load
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embedding_model,
            persist_directory=persist_directory,
        )

    def add_documents(self, docs: List[Document]) -> None:
        self.vectorstore.add_documents(docs)

    def as_retriever(self, **kwargs) -> Any:
        # You can pass search_kwargs, for example {"k": 4}
        return self.vectorstore.as_retriever(**kwargs)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        return self.vectorstore.similarity_search(query, k=k)

# (You can add other implementations, e.g. for other vector DBs, by extending BaseVectorStore)

# ========== Document Loading & Chunking ==========

class DocumentLoader:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

    def load_from_web(self, urls: List[str]) -> List[Document]:
        docs: List[Document] = []
        for url in urls:
            try:
                loader = WebBaseLoader(url)
                loaded = loader.load()
                docs.extend(loaded)
                print(f"✓ Loaded from web: {url}")
            except Exception as e:
                print(f"✗ Failed to load {url}: {e}")
        return self.text_splitter.split_documents(docs)

    def load_from_folder(self, folder_path: str) -> List[Document]:
        docs: List[Document] = []
        folder = Path(folder_path)
        if not folder.exists():
            raise ValueError(f"Folder not found: {folder_path}")

        ext_loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": Docx2txtLoader,
            ".doc": Docx2txtLoader,
        }

        for file_path in folder.rglob("*"):
            if file_path.is_file():
                ext = file_path.suffix.lower()
                if ext in ext_loaders:
                    try:
                        loader = ext_loaders[ext](str(file_path))
                        loaded = loader.load()
                        docs.extend(loaded)
                        print(f"✓ Loaded file: {file_path.name}")
                    except Exception as e:
                        print(f"✗ Failed to load {file_path.name}: {e}")

        return self.text_splitter.split_documents(docs)

    def load_from_file(self, file_path: str) -> List[Document]:
        path = Path(file_path)
        ext = path.suffix.lower()
        ext_loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": Docx2txtLoader,
            ".doc": Docx2txtLoader,
        }
        if ext not in ext_loaders:
            raise ValueError(f"Unsupported file type: {ext}")

        loader = ext_loaders[ext](file_path)
        docs = loader.load()
        return self.text_splitter.split_documents(docs)

# ========== Retriever / RAG Orchestration ==========

class RAGRetriever:
    def __init__(
        self,
        vector_store: BaseVectorStore,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.vector_store = vector_store
        self.doc_loader = DocumentLoader(chunk_size, chunk_overlap)

    def ingest_documents(
        self,
        folder_path: Optional[str] = None,
        web_urls: Optional[List[str]] = None,
        file_paths: Optional[List[str]] = None,
    ) -> int:
        all_docs: List[Document] = []

        if folder_path:
            print(f"📁 Loading from folder: {folder_path}")
            docs = self.doc_loader.load_from_folder(folder_path)
            all_docs.extend(docs)
            print(f"Loaded {len(docs)} document chunks from folder.")

        if web_urls:
            print(f"🌐 Loading {len(web_urls)} web URLs")
            docs = self.doc_loader.load_from_web(web_urls)
            all_docs.extend(docs)
            print(f"Loaded {len(docs)} chunks from web URLs.")

        if file_paths:
            print(f"📄 Loading individual files: {file_paths}")
            for path in file_paths:
                try:
                    docs = self.doc_loader.load_from_file(path)
                    all_docs.extend(docs)
                    print(f"✓ Loaded file: {Path(path).name}")
                except Exception as e:
                    print(f"✗ Failed to load {path}: {e}")

        if all_docs:
            print(f"💾 Adding {len(all_docs)} chunks to vector store...")
            self.vector_store.add_documents(all_docs)
            print("✓ Ingestion done.")

        return len(all_docs)

    def get_retriever(self, search_kwargs: Optional[Dict[str, Any]] = None):
        search_kwargs = search_kwargs or {"k": 4}
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

    def search(self, query: str, k: int = 4) -> List[Document]:
        return self.vector_store.similarity_search(query, k=k)
