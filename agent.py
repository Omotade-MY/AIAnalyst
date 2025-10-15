"""
react_agent.py
Agentic RAG with LangGraph using your retriever system.
"""

import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_gemini import ChatGoogleGenerativeAI
from langchain.schema import Document
from langgraph.graph import Graph, END
from langgraph.prebuilt import ToolNode

from retriever import ChromaVectorStore, RAGRetriever

# Load environment
load_dotenv()

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", model_provider="google_genai"
)

# --- Initialize Retriever ---
chroma_store = ChromaVectorStore(
    collection_name="my_rag_collection",
    persist_directory="./chroma_db"
)
retriever = RAGRetriever(vector_store=chroma_store)

# --- Ensure documents are available ---
if not os.path.exists("./chroma_db") or not os.listdir("./chroma_db"):
    print("🧩 Index not found, ingesting documents...")
    retriever.ingest_documents(folder_path="./documents")

# --- Define Retriever Tool ---
def retrieve_tool(query: str) -> List[Document]:
    """Retriever tool for the agent to fetch documents."""
    results = retriever.search(query, k=4)
    return results

# --- Create Tool Node ---
tool_node = ToolNode(tools={"retrieve_docs": retrieve_tool})

# --- Define the Agent Nodes ---
def think_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Agent thinks about what to do next (ReAct style reasoning)."""
    query = state["input"]
    reasoning_prompt = f"""
You are an AI Research Assistant with retrieval capabilities.
You can use a tool called 'retrieve_docs' to look up information from documents and the web.

Query: {query}

Decide what to do next:
- If you can answer from memory or general reasoning, just answer.
- If not, call 'retrieve_docs' to get supporting documents first.
"""
    thought = llm.invoke(reasoning_prompt)
    state["plan"] = thought.content
    return state


def retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """If retrieval is needed, call the retriever tool."""
    plan = state["plan"].lower()
    query = state["input"]

    if "retrieve_docs" in plan or "search" in plan or "document" in plan:
        results = retrieve_tool(query)
        retrieved_texts = "\n\n".join([doc.page_content for doc in results])
        state["context"] = retrieved_texts
    else:
        state["context"] = None

    return state


def answer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate final answer using retrieved context (if any)."""
    query = state["input"]
    context = state.get("context", None)

    if context:
        final_prompt = f"""
You are an expert assistant answering based on context.
Question: {query}

Context from retrieved docs:
{context[:4000]}

Provide a concise, factual, and contextual answer:
"""
    else:
        final_prompt = f"Answer the question directly: {query}"

    response = llm.invoke(final_prompt)
    state["output"] = response.content
    return state


# --- Build LangGraph Pipeline ---
graph = Graph()

# Nodes
graph.add_node("think", think_node)
graph.add_node("retrieve", retrieval_node)
graph.add_node("answer", answer_node)

# Edges
graph.set_entry_point("think")
graph.add_edge("think", "retrieve")
graph.add_edge("retrieve", "answer")
graph.add_edge("answer", END)

agent_executor = graph.compile()

# --- Run Example ---
if __name__ == "__main__":
    print("\n🚀 Starting ReAct-style Agentic RAG...\n")

    query = "Summarize the policies discussed in the company strategy document."
    result = agent_executor.invoke({"input": query})

    print("\n🧩 Agent Thought Process:")
    print(result.get("plan", ""))

    print("\n📚 Retrieved Context Snippet:")
    if result.get("context"):
        print(result["context"][:400])
    else:
        print("No retrieval needed.")

    print("\n💡 Final Answer:")
    print(result["output"])
