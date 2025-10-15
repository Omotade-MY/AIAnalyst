import asyncio
import logging
from typing import Dict, List, Optional
from rag_system.agents.rag_agent import RAGAgent
from rag_system.loaders.document_loader import DocumentLoader
from rag_system.config.settings import config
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
    sources = {
        # "pdfs": ["./documents/doc1.pdf", "./documents/doc2.pdf"],
        # "texts": ["./documents/history_of_amazon.pdf"],
        "urls": ["https://www.aboutamazon.com/about-us"],
        # "directories": ["./documents/texts/"]
    }
    rag_system.index_documents(sources)
    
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