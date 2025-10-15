#!/usr/bin/env python3
"""
Example usage of the RAG System
"""

from main import RAGSystem
import os

def example_basic_usage():
    """Basic RAG system usage example"""
    print("=== Basic RAG System Example ===\n")
    
    # Initialize the RAG system
    rag = RAGSystem(
        use_kendra=False,
        memory_type="sqlite",
        session_id="example_session"
    )
    
    # Example document sources (modify paths as needed)
    sources = {
        "texts": ["README.md"],  # Using the README as example
        # "pdfs": ["./documents/manual.pdf"],
        # "urls": ["https://example.com/article"],
        # "directories": ["./documents/texts/"]
    }
    
    print("Indexing documents...")
    rag.index_documents(sources)
    
    print("\nStarting conversation...")
    print("=" * 50)
    
    # Example questions
    questions = [
        "What is this project about?",
        "What are the main features?",
        "How do I install the system?",
        "What dependencies are required?"
    ]
    
    for question in questions:
        print(f"\n👤 User: {question}")
        response = rag.chat(question)
        print(f"🤖 Assistant: {response}")
        print("-" * 30)
    
    # Show conversation history
    print("\n=== Conversation History ===")
    rag.print_history()

def example_session_management():
    """Example of session management"""
    print("\n=== Session Management Example ===\n")
    
    rag = RAGSystem(session_id="session_1")
    
    # Chat in first session
    print("Session 1:")
    response1 = rag.chat("Hello, I'm user from session 1")
    print(f"Response: {response1}")
    
    # Switch to different session
    rag.switch_session("session_2")
    print("\nSession 2:")
    response2 = rag.chat("Hello, I'm user from session 2")
    print(f"Response: {response2}")
    
    # Switch back to first session
    rag.switch_session("session_1")
    print("\nBack to Session 1:")
    response3 = rag.chat("Do you remember me?")
    print(f"Response: {response3}")
    
    # Show history for both sessions
    print("\nSession 1 History:")
    rag.print_history("session_1")
    
    print("\nSession 2 History:")
    rag.print_history("session_2")

def example_error_handling():
    """Example of error handling"""
    print("\n=== Error Handling Example ===\n")
    
    # Try to initialize without API key (should handle gracefully)
    original_key = os.environ.get("GOOGLE_API_KEY")
    if original_key:
        del os.environ["GOOGLE_API_KEY"]
    
    try:
        rag = RAGSystem()
        print("⚠️  Warning: System initialized without API key")
        print("Please set GOOGLE_API_KEY environment variable")
    except Exception as e:
        print(f"❌ Error initializing system: {e}")
    finally:
        # Restore original key if it existed
        if original_key:
            os.environ["GOOGLE_API_KEY"] = original_key

def main():
    """Run all examples"""
    print("RAG System Examples")
    print("=" * 50)
    
    # Check if API key is available
    if not os.environ.get("GOOGLE_API_KEY"):
        print("⚠️  Warning: GOOGLE_API_KEY not set!")
        print("Please set your Google API key to run the examples.")
        print("You can set it by:")
        print("1. Creating a .env file with GOOGLE_API_KEY=your_key")
        print("2. Or setting environment variable: export GOOGLE_API_KEY=your_key")
        print("\nSkipping examples that require API key...")
        return
    
    try:
        # Run examples
        example_basic_usage()
        example_session_management()
        example_error_handling()
        
        print("\n✅ All examples completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("Please check your configuration and try again.")

if __name__ == "__main__":
    main()
