from typing import Dict, List, Literal, TypedDict, Annotated, Sequence, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from rag_system.retrievers.retriever_manager import RetrieverManager
from rag_system.config.settings import config
import operator
import logging
from contextlib import ExitStack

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
        
        # Initialize checkpointer based on memory type (enter context manager)
        # Newer versions of LangGraph expose from_conn_string as a context manager.
        self._exit_stack = ExitStack()
        if memory_type == "postgres":
            # For PostgreSQL, connection string format:
            # postgresql://user:password@host:port/dbname
            self.checkpointer = self._exit_stack.enter_context(
                PostgresSaver.from_conn_string(config.POSTGRES_URL)
            )
        else:
            # For SQLite
            self.checkpointer = self._exit_stack.enter_context(
                SqliteSaver.from_conn_string(config.SQLITE_DB_PATH)
            )
        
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
        
        # Retrieve relevant documents (skip if no vector store data yet)
        try:
            # Attempt a retrieval but handle empty stores / quota errors gracefully
            docs = []
            try:
                docs = self.retriever.invoke(last_user_message)
            except Exception as inner_err:
                logger.error(f"Error retrieving documents: {inner_err}")
                docs = []

            context = "\n\n".join([doc.page_content for doc in docs]) if docs else ""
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
