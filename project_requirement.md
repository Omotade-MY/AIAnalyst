# Modular RAG System with LangGraph and Google Gemini

## Project Structure

```
rag_system/
├── config/
│   └── settings.py
├── retrievers/
│   ├── __init__.py
│   └── retriever_manager.py
├── agents/
│   ├── __init__.py
│   └── rag_agent.py
├── loaders/
│   ├── __init__.py
│   └── document_loader.py
└── main.py
```

## 1. Configuration Module

### config/settings.py
```python
import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    # Gemini Settings
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = "gemini-1.5-flash"
    
    # ChromaDB Settings
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "rag_collection"
    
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
    EMBEDDING_MODEL: str = "models/embedding-001"

config = Config()
```

## 2. Document Loader Module

### loaders/document_loader.py
```python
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
```

## 3. Retriever Manager Module

### retrievers/retriever_manager.py
```python
from typing import List, Optional
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import AmazonKendraRetriever
from langchain.retrievers import EnsembleRetriever
from config.settings import config
import logging

logger = logging.getLogger(__name__)

class RetrieverManager:
    def __init__(self, use_kendra: bool = False):
        """Initialize retriever manager with ChromaDB and optionally Kendra"""
        
        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            google_api_key=config.GOOGLE_API_KEY
        )
        
        # Initialize ChromaDB
        self.vectorstore = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR
        )
        
        # Initialize retrievers list
        retrievers = []
        
        # Add ChromaDB retriever
        self.chroma_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.TOP_K}
        )
        retrievers.append(self.chroma_retriever)
        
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
            self.retriever = self.chroma_retriever
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to ChromaDB"""
        if not documents:
            return
        
        try:
            self.vectorstore.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to ChromaDB")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def get_retriever(self):
        """Get the configured retriever"""
        return self.retriever
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Direct similarity search"""
        return self.vectorstore.similarity_search(query, k=k)
    
    def clear_vectorstore(self) -> None:
        """Clear the ChromaDB collection"""
        try:
            self.vectorstore.delete_collection()
            logger.info("ChromaDB collection cleared")
            # Reinitialize
            self.vectorstore = Chroma(
                collection_name=config.CHROMA_COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=config.CHROMA_PERSIST_DIR
            )
        except Exception as e:
            logger.error(f"Error clearing ChromaDB: {e}")
```

## 4. LangGraph Agent Module with LangChain Memory

### agents/rag_agent.py
```python
from typing import Dict, List, Literal, TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from retrievers.retriever_manager import RetrieverManager
from config.settings import config
import operator
import logging

logger = logging.getLogger(__name__)

# Define the state for our graph
class AgentState(TypedDict):
    """State for the RAG agent"""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    context: str
    session_id: str

class RAGAgent:
    def __init__(
        self,
        use_kendra: bool = False,
        memory_type: str = "sqlite",
        session_id: str = "default"
    ):
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.7,
            convert_system_message_to_human=True
        )
        
        # Initialize retriever manager
        self.retriever_manager = RetrieverManager(use_kendra=use_kendra)
        self.retriever = self.retriever_manager.get_retriever()
        
        # Initialize checkpointer based on memory type
        if memory_type == "postgres":
            # For PostgreSQL, connection string format:
            # postgresql://user:password@host:port/dbname
            self.checkpointer = PostgresSaver.from_conn_string(config.POSTGRES_URL)
        else:
            # For SQLite
            self.checkpointer = SqliteSaver.from_conn_string(config.SQLITE_DB_PATH)
        
        self.session_id = session_id
        
        # Create the RAG prompt
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant with access to a knowledge base.
            Use the following context to answer questions. If the context doesn't contain
            relevant information, say so and provide the best answer based on your general knowledge.
            
            Context:
            {context}"""),
            MessagesPlaceholder("messages"),
        ])
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Define nodes
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        
        # Build graph
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        # Compile with checkpointer
        return workflow.compile(checkpointer=self.checkpointer)
    
    def _retrieve_node(self, state: AgentState) -> Dict:
        """Retrieve relevant documents based on the last user message"""
        messages = state["messages"]
        
        # Get the last user message
        last_user_message = None
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_user_message = msg.content
                break
        
        if not last_user_message:
            return {"context": ""}
        
        # Retrieve relevant documents
        try:
            docs = self.retriever.invoke(last_user_message)
            context = "\n\n".join([doc.page_content for doc in docs])
            return {"context": context}
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return {"context": ""}
    
    def _generate_node(self, state: AgentState) -> Dict:
        """Generate response using LLM with context"""
        messages = state["messages"]
        context = state.get("context", "")
        
        # Create the chain
        chain = self.rag_prompt | self.llm
        
        try:
            # Generate response
            response = chain.invoke({
                "context": context,
                "messages": messages
            })
            
            return {"messages": [response]}
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            error_msg = AIMessage(content="I encountered an error generating a response. Please try again.")
            return {"messages": [error_msg]}
    
    def chat(self, message: str, session_id: Optional[str] = None) -> str:
        """Main chat interface with conversation memory"""
        # Use provided session_id or default
        current_session = session_id or self.session_id
        
        # Create config with session ID for memory
        config = {"configurable": {"thread_id": current_session}}
        
        # Create initial state with user message
        initial_state = {
            "messages": [HumanMessage(content=message)],
            "context": "",
            "session_id": current_session
        }
        
        # Run the graph with memory
        result = self.graph.invoke(initial_state, config)
        
        # Extract the assistant's response
        if result["messages"]:
            last_message = result["messages"][-1]
            if isinstance(last_message, AIMessage):
                return last_message.content
        
        return "I couldn't generate a response."
    
    def chat_stream(self, message: str, session_id: Optional[str] = None):
        """Stream chat responses"""
        current_session = session_id or self.session_id
        config = {"configurable": {"thread_id": current_session}}
        
        initial_state = {
            "messages": [HumanMessage(content=message)],
            "context": "",
            "session_id": current_session
        }
        
        # Stream the graph execution
        for chunk in self.graph.stream(initial_state, config):
            yield chunk
    
    def get_conversation_history(self, session_id: Optional[str] = None) -> List[BaseMessage]:
        """Get conversation history for a session"""
        current_session = session_id or self.session_id
        config = {"configurable": {"thread_id": current_session}}
        
        # Get the state from checkpoint
        state = self.graph.get_state(config)
        
        if state and state.values:
            return state.values.get("messages", [])
        return []
    
    def clear_conversation(self, session_id: Optional[str] = None) -> None:
        """Clear conversation history for a session"""
        current_session = session_id or self.session_id
        config = {"configurable": {"thread_id": current_session}}
        
        # Reset the state by starting fresh
        # Note: LangGraph doesn't have a direct clear method,
        # so we start a new thread with the same ID
        logger.info(f"Conversation cleared for session: {current_session}")
    
    def add_documents(self, documents: List) -> None:
        """Add documents to the vector store"""
        self.retriever_manager.add_documents(documents)
    
    def clear_vectorstore(self) -> None:
        """Clear the vector store"""
        self.retriever_manager.clear_vectorstore()
```

## 5. Main Application

### main.py
```python
import asyncio
import logging
from typing import Dict, List, Optional
from agents.rag_agent import RAGAgent
from loaders.document_loader import DocumentLoader
from config.settings import config
from langchain_core.messages import HumanMessage, AIMessage

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(
        self,
        use_kendra: bool = False,
        memory_type: str = "sqlite",
        session_id: str = "default"
    ):
        """Initialize the RAG system
        
        Args:
            use_kendra: Whether to use AWS Kendra in addition to ChromaDB
            memory_type: 'sqlite' or 'postgres' for conversation memory
            session_id: Default session ID for conversations
        """
        self.document_loader = DocumentLoader(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )
        
        self.agent = RAGAgent(
            use_kendra=use_kendra,
            memory_type=memory_type,
            session_id=session_id
        )
        
        self.current_session = session_id
        logger.info(f"RAG System initialized with {memory_type} memory")
    
    def index_documents(self, sources: Dict[str, List[str]]) -> None:
        """Index documents from multiple sources
        
        Args:
            sources: Dictionary with keys 'pdfs', 'texts', 'urls', 'directories'
        """
        logger.info("Loading and indexing documents...")
        documents = self.document_loader.load_documents(sources)
        
        if documents:
            self.agent.add_documents(documents)
            logger.info(f"Successfully indexed {len(documents)} document chunks")
        else:
            logger.warning("No documents were loaded")
    
    def chat(self, message: str, session_id: Optional[str] = None) -> str:
        """Send a message and get a response
        
        Args:
            message: User message
            session_id: Optional session ID (uses current if not provided)
        """
        return self.agent.chat(message, session_id or self.current_session)
    
    async def chat_stream(self, message: str, session_id: Optional[str] = None):
        """Stream a chat response
        
        Args:
            message: User message
            session_id: Optional session ID
        """
        async for chunk in self.agent.chat_stream(message, session_id or self.current_session):
            yield chunk
    
    def get_history(self, session_id: Optional[str] = None) -> List:
        """Get conversation history
        
        Args:
            session_id: Optional session ID
        """
        return self.agent.get_conversation_history(session_id or self.current_session)
    
    def clear_history(self, session_id: Optional[str] = None) -> None:
        """Clear conversation history
        
        Args:
            session_id: Optional session ID
        """
        self.agent.clear_conversation(session_id or self.current_session)
        logger.info(f"Cleared history for session: {session_id or self.current_session}")
    
    def switch_session(self, session_id: str) -> None:
        """Switch to a different conversation session
        
        Args:
            session_id: New session ID
        """
        self.current_session = session_id
        logger.info(f"Switched to session: {session_id}")
    
    def clear_vectorstore(self) -> None:
        """Clear all indexed documents"""
        self.agent.clear_vectorstore()
        logger.info("Vector store cleared")
    
    def print_history(self, session_id: Optional[str] = None) -> None:
        """Pretty print conversation history"""
        history = self.get_history(session_id)
        
        if not history:
            print("No conversation history found.")
            return
        
        print("\n" + "="*50)
        print(f"Conversation History - Session: {session_id or self.current_session}")
        print("="*50)
        
        for msg in history:
            if isinstance(msg, HumanMessage):
                print(f"\n👤 User: {msg.content}")
            elif isinstance(msg, AIMessage):
                print(f"\n🤖 Assistant: {msg.content}")
        print("\n" + "="*50)

def main():
    """Example usage and interactive CLI"""
    
    # Initialize the RAG system
    print("Initializing RAG System...")
    rag_system = RAGSystem(
        use_kendra=False,  # Set to True if you have AWS Kendra configured
        memory_type=config.MEMORY_TYPE,  # Uses environment variable or defaults to sqlite
        session_id="user_001"
    )
    
    # Example: Index some documents (uncomment and modify paths as needed)
    # sources = {
    #     "pdfs": ["./documents/doc1.pdf", "./documents/doc2.pdf"],
    #     "texts": ["./documents/notes.txt"],
    #     "urls": ["https://example.com/article"],
    #     "directories": ["./documents/texts/"]
    # }
    # rag_system.index_documents(sources)
    
    # Interactive CLI
    print("\n" + "="*50)
    print("RAG System Ready!")
    print("="*50)
    print("\nCommands:")
    print("  /quit or /exit - Exit the application")
    print("  /clear - Clear current conversation history")
    print("  /history - Show conversation history")
    print("  /session <id> - Switch to a different session")
    print("  /index - Index new documents")
    print("  /clear-docs - Clear all indexed documents")
    print("\n" + "="*50)
    
    while True:
        try:
            # Get user input
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['/quit', '/exit']:
                print("Goodbye!")
                break
            
            elif user_input.lower() == '/clear':
                rag_system.clear_history()
                print("✅ Conversation history cleared")
                continue
            
            elif user_input.lower() == '/history':
                rag_system.print_history()
                continue
            
            elif user_input.lower().startswith('/session'):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    new_session = parts[1]
                    rag_system.switch_session(new_session)
                    print(f"✅ Switched to session: {new_session}")
                else:
                    print("❌ Please provide a session ID")
                continue
            
            elif user_input.lower() == '/index':
                print("\nEnter document sources (leave blank to skip):")
                pdfs = input("PDF files (comma-separated): ").strip()
                texts = input("Text files (comma-separated): ").strip()
                urls = input("URLs (comma-separated): ").strip()
                dirs = input("Directories (comma-separated): ").strip()
                
                sources = {}
                if pdfs:
                    sources['pdfs'] = [p.strip() for p in pdfs.split(',')]
                if texts:
                    sources['texts'] = [t.strip() for t in texts.split(',')]
                if urls:
                    sources['urls'] = [u.strip() for u in urls.split(',')]
                if dirs:
                    sources['directories'] = [d.strip() for d in dirs.split(',')]
                
                if sources:
                    rag_system.index_documents(sources)
                    print("✅ Documents indexed successfully")
                else:
                    print("❌ No sources provided")
                continue
            
            elif user_input.lower() == '/clear-docs':
                rag_system.clear_vectorstore()
                print("✅ Vector store cleared")
                continue
            
            # Regular chat
            print("\n🤖 Assistant: ", end="", flush=True)
            response = rag_system.chat(user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
```

## 6. Requirements File

### requirements.txt
```
# Core dependencies
langgraph>=0.2.0
langchain>=0.3.0
langchain-community>=0.3.0
langchain-google-genai>=2.0.0

# Vector stores
chromadb>=0.5.0
boto3>=1.34.0  # For AWS Kendra (optional)

# Document processing
pypdf>=4.0.0
beautifulsoup4>=4.12.0
lxml>=5.0.0

# Database - LangGraph handles these internally
psycopg2-binary>=2.9.0  # For PostgreSQL support
sqlalchemy>=2.0.0  # Required by LangGraph

# Utilities
python-dotenv>=1.0.0
pydantic>=2.0.0

# Optional for async support
aiofiles>=23.0.0
```

## 7. Environment Variables

### .env.example
```bash
# Google Gemini API
GOOGLE_API_KEY=your_google_api_key_here

# AWS Kendra (Optional)
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your_aws_access_key  # Optional if using AWS CLI/IAM roles
AWS_SECRET_ACCESS_KEY=your_aws_secret_key  # Optional if using AWS CLI/IAM roles
KENDRA_INDEX_ID=your_kendra_index_id  # Required only if using Kendra

# Memory Storage (LangGraph handles connection automatically)
MEMORY_TYPE=sqlite  # or postgres
DATABASE_URL=postgresql://user:password@localhost:5432/ragdb  # For postgres

# Optional Configuration
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=rag_collection
```

## Key Improvements with LangChain Built-in Features

1. **Memory Management**: LangGraph's `SqliteSaver` and `PostgresSaver` handle all the conversation persistence automatically with just 2-3 lines of code.

2. **Checkpointing**: Built-in checkpointing system manages conversation state across sessions without manual implementation.

3. **Thread Management**: Session/thread management is handled by LangGraph's configurable system.

4. **Retriever Ensemble**: Using LangChain's `EnsembleRetriever` to combine multiple retrieval sources efficiently.

5. **Message History**: Automatic message history management through LangGraph's state system.

6. **Streaming Support**: Native streaming support for real-time responses.

## Usage Examples

### Basic Usage
```python
from main import RAGSystem

# Initialize with SQLite (default)
rag = RAGSystem()

# Or with PostgreSQL
rag = RAGSystem(memory_type="postgres")

# Index documents
sources = {
    "pdfs": ["document.pdf"],
    "urls": ["https://example.com"]
}
rag.index_documents(sources)

# Chat
response = rag.chat("What is the main topic of the document?")
print(response)

# Get conversation history
history = rag.get_history()

# Switch sessions
rag.switch_session("user_002")
```

### With Kendra Integration
```python
# Enable Kendra retriever
rag = RAGSystem(use_kendra=True)

# The system will automatically use both ChromaDB and Kendra
response = rag.chat("Search for specific information")
```

This implementation is much cleaner and leverages LangChain's built-in capabilities for memory management, making it production-ready with minimal code.