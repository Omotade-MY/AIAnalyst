# Modular RAG System with LangGraph and Google Gemini

A production-ready Retrieval-Augmented Generation (RAG) system built with LangGraph, LangChain, and Google Gemini. This system provides conversational AI with persistent memory, document indexing, and multiple retrieval strategies.

## Features

- **LangGraph Integration**: Advanced workflow management with built-in memory and checkpointing
- **Google Gemini Integration**: Uses Google's latest Gemini models for generation
- **Multiple Document Sources**: Support for PDFs, text files, web pages, and directories
- **Vector Storage**: ChromaDB for efficient similarity search
- **Optional AWS Kendra**: Enterprise-grade search capabilities
- **Persistent Memory**: SQLite or PostgreSQL conversation memory
- **Session Management**: Multiple conversation sessions with history
- **Streaming Support**: Real-time response streaming
- **Interactive CLI**: User-friendly command-line interface

## Project Structure

```
rag_system/
├── config/
│   ├── __init__.py
│   └── settings.py          # Configuration management
├── retrievers/
│   ├── __init__.py
│   └── retriever_manager.py # Vector store and retrieval management
├── agents/
│   ├── __init__.py
│   └── rag_agent.py         # LangGraph RAG agent implementation
├── loaders/
│   ├── __init__.py
│   └── document_loader.py   # Document loading and processing
└── utils/                   # Utility functions (if needed)
    └── __init__.py
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AIAnalyst
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp env.example .env
# Edit .env with your API keys and configuration
```
## Getting Started

Follow these steps to set up and start the AIAnalyst app:

### 1. Install `uv`

Install the [uv](https://github.com/astral-sh/uv) tool for fast Python dependency management:

```bash
pip install uv
```

### 2. Navigate to the Project Root

Change directory to the project root (where `main.py` is located):

```bash
cd AIAnalyst
```

### 3. Create a Virtual Environment

Use `uv` to create a new virtual environment:

```bash
uv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```powershell
.\.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

Install all required dependencies using `uv sync`:

```bash
uv sync
```

### 6. Get a Google API Key

Sign up for a Google API key at [Google AI Studio](https://aistudio.google.com/).

### 7. Set the Google API Key as an Environment Variable

Copy the key and set it as an environment variable. Refer to `env.example` for the variable name and format.

**Windows (PowerShell):**

```powershell
$env:GOOGLE_API_KEY="your-api-key-here"
```

**Linux/macOS:**

```bash
export GOOGLE_API_KEY="your-api-key-here"
```

### 8. Start the Application

Run the main file:

```bash
python main.py
```

You can modify `main.py` to include links or paths to your documents for indexing.

---

For more details, see the comments and examples in `main.py` and review the `env.example` file for environment variable setup.

## Configuration

### Required Environment Variables

- `GOOGLE_API_KEY`: Your Google Gemini API key

### Optional Environment Variables

- `MEMORY_TYPE`: Memory storage type (`sqlite` or `postgres`)
- `DATABASE_URL`: PostgreSQL connection string (if using postgres)
- `AWS_REGION`: AWS region for Kendra (optional)
- `KENDRA_INDEX_ID`: AWS Kendra index ID (optional)
- `QDRANT_PERSIST_DIR`: ChromaDB persistence directory
- `QDRANT_COLLECTION_NAME`: ChromaDB collection name

## Usage

### Basic Usage

```python
from main import RAGSystem

# Initialize the RAG system
rag = RAGSystem(
    use_kendra=False,  # Set to True if you have AWS Kendra
    memory_type="sqlite",  # or "postgres"
    session_id="user_001"
)

# Index documents
sources = {
    "pdfs": ["document.pdf"],
    "texts": ["notes.txt"],
    "urls": ["https://example.com/article"],
    "directories": ["./documents/"]
}
rag.index_documents(sources)

# Chat with the system
response = rag.chat("What is the main topic of the document?")
print(response)

# Get conversation history
history = rag.get_history()

# Switch to a different session
rag.switch_session("user_002")
```

### Interactive CLI

Run the main script for an interactive command-line interface:

```bash
python main.py
```

Available commands:
- `/quit` or `/exit` - Exit the application
- `/clear` - Clear current conversation history
- `/history` - Show conversation history
- `/session <id>` - Switch to a different session
- `/index` - Index new documents interactively
- `/clear-docs` - Clear all indexed documents

### With AWS Kendra Integration

```python
# Enable Kendra retriever
rag = RAGSystem(use_kendra=True)

# The system will automatically use both ChromaDB and Kendra
response = rag.chat("Search for specific information")
```

### Streaming Responses

```python
# Stream responses for real-time interaction
async for chunk in rag.chat_stream("Tell me about the document"):
    print(chunk, end="", flush=True)
```

## Key Features

### 1. LangGraph Memory Management
- Automatic conversation persistence with SQLite or PostgreSQL
- Session-based memory isolation
- Built-in checkpointing for conversation state

### 2. Document Processing
- Support for multiple document formats (PDF, TXT, web pages)
- Intelligent text chunking with overlap
- Directory-based bulk loading

### 3. Retrieval Strategies
- ChromaDB vector similarity search
- Optional AWS Kendra integration
- Ensemble retrieval combining multiple sources

### 4. Production Ready
- Comprehensive error handling and logging
- Modular architecture for easy extension
- Environment-based configuration

## Advanced Configuration

### Custom Embeddings
The system uses Google's `models/embedding-001` by default. You can modify this in `config/settings.py`:

```python
EMBEDDING_MODEL = "models/embedding-001"  # Change to your preferred model
```

### Memory Configuration
For PostgreSQL memory storage, ensure your database is set up and accessible:

```python
DATABASE_URL = "postgresql://user:password@localhost:5432/ragdb"
MEMORY_TYPE = "postgres"
```

### Retrieval Parameters
Customize retrieval behavior in `config/settings.py`:

```python
TOP_K = 5              # Number of documents to retrieve
CHUNK_SIZE = 1000      # Document chunk size
CHUNK_OVERLAP = 200    # Overlap between chunks
```

## Dependencies

- `langgraph>=0.2.0` - Workflow and memory management
- `langchain>=0.3.0` - Core LangChain functionality
- `langchain-community>=0.3.0` - Community integrations
- `langchain-google-genai>=2.0.0` - Google Gemini integration
- `chromadb>=0.5.0` - Vector database
- `boto3>=1.34.0` - AWS services (optional)
- `psycopg2-binary>=2.9.0` - PostgreSQL support
- `pypdf>=4.0.0` - PDF processing
- `beautifulsoup4>=4.12.0` - Web scraping
- `python-dotenv>=1.0.0` - Environment management

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For support, please open an issue on GitHub or contact the development team.