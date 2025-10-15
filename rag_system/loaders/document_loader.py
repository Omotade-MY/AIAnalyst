from typing import List, Dict
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
    DirectoryLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import logging

logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_documents(self, sources: Dict[str, List[str]]) -> List[Document]:
        """Load documents from multiple sources
        
        Args:
            sources: Dict with keys 'pdfs', 'texts', 'urls', 'directories'
        """
        all_documents = []
        
        # Load PDFs
        for pdf_path in sources.get('pdfs', []):
            try:
                loader = PyPDFLoader(pdf_path)
                docs = loader.load()
                all_documents.extend(self.text_splitter.split_documents(docs))
                print("###################LOADED###################")
                logger.info(f"Loaded PDF: {pdf_path}")
            except Exception as e:
                logger.error(f"Error loading PDF {pdf_path}: {e}")
        
        # Load text files
        for text_path in sources.get('texts', []):
            try:
                loader = TextLoader(text_path)
                docs = loader.load()
                all_documents.extend(self.text_splitter.split_documents(docs))
                logger.info(f"Loaded text file: {text_path}")
            except Exception as e:
                logger.error(f"Error loading text {text_path}: {e}")
        
        # Load web pages
        if urls := sources.get('urls', []):
            try:
                loader = WebBaseLoader(urls)
                docs = loader.load()
                all_documents.extend(self.text_splitter.split_documents(docs))
                logger.info(f"Loaded {len(urls)} web pages")
            except Exception as e:
                logger.error(f"Error loading web pages: {e}")
        
        # Load entire directories
        for directory in sources.get('directories', []):
            try:
                loader = DirectoryLoader(
                    directory,
                    glob="**/*.txt",
                    loader_cls=TextLoader
                )
                docs = loader.load()
                all_documents.extend(self.text_splitter.split_documents(docs))
                logger.info(f"Loaded directory: {directory}")
            except Exception as e:
                logger.error(f"Error loading directory {directory}: {e}")
        
        logger.info(f"Total documents loaded: {len(all_documents)}")
        return all_documents
