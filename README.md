# Donut RAG Chat Bot 🍩

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the Donut document understanding model. This project uses ChromaDB for vector storage, Ollama for embeddings and language modeling, and LangChain for document processing and retrieval.

## Features

- **Multi-format Document Support**: Load and process PDF, PPTX, and Markdown files
- **Intelligent Chunking**: Automatically chunks documents by markdown-style headings for better context preservation
- **Text Normalization**: Removes references/appendix sections and cleans up whitespace
- **Vector Search**: Uses ChromaDB with Ollama embeddings for semantic search
- **Conversational Interface**: Interactive chat with conversation history support
- **Context-Aware Answers**: Retrieves relevant document chunks to provide accurate, context-based responses

## Prerequisites

- Python 3.8 or higher
- [Ollama](https://ollama.ai/) installed and running locally
- Required Ollama models:
  - `nomic-embed-text` (for embeddings)
  - `llama3.1` (for language model)

### Installing Ollama Models

```bash
ollama pull nomic-embed-text
ollama pull llama3.1
```

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd rag-bot
```

2. Install the required dependencies:
```bash
pip install langchain-pymupdf4llm langchain-text-splitters unstructured chromadb langchain-community langchain-ollama langchain-classic langchain-core
```

Or create a `requirements.txt` file with:
```
langchain-pymupdf4llm
langchain-text-splitters
unstructured
chromadb
langchain-community
langchain-ollama
langchain-classic
langchain-core
```

Then install:
```bash
pip install -r requirements.txt
```

## Project Structure

```
rag-bot/
├── index.py              # Main RAG implementation with document processing
├── main.py              # Alternative script for document processing
├── donut.md             # Markdown documentation about Donut
├── donut_paper.pdf      # PDF paper about Donut
├── donut.pptx           # PowerPoint presentation about Donut
└── README.md            # This file
```

## Usage

### Basic Usage

Run the interactive chat bot:

```bash
python index.py
```

The bot will:
1. Load documents from `donut_paper.pdf`, `donut.pptx`, and `donut.md`
2. Process and chunk the documents
3. Create a vector store in ChromaDB
4. Start an interactive chat session

### Interactive Commands

- **Ask a question**: Type your question and press Enter
- **Clear history**: Type `clear` to reset the conversation history
- **Exit**: Type `quit`, `exit`, or `q` to exit the program

### Example Session

```
Welcome to the Donut RAG Chat Bot!
======================================================================

Ask me questions about the Donut document understanding model.
Commands:
  - Type your question and press Enter
  - Type 'quit', 'exit', or 'q' to exit
  - Type 'clear' to clear chat history
======================================================================

You: What is Donut?
Bot:
----------------------------------------------------------------------
Donut is a Document Understanding Transformer, an OCR-free end-to-end 
Transformer model for document understanding tasks...
----------------------------------------------------------------------
```

## Customization

### Using Different Documents

Modify the `main()` function in `index.py` to use your own documents:

```python
qa_chain, chat_history = initialize_qa_chain(
    pdf_file="your_document.pdf",
    pptx_file="your_presentation.pptx",
    md_file="your_documentation.md"
)
```

### Changing the Collection Name

You can specify a custom ChromaDB collection name:

```python
qa_chain, chat_history = initialize_qa_chain(
    pdf_file="donut_paper.pdf",
    collection_name="my_custom_collection"
)
```

### Adjusting Retrieval Parameters

Modify the retriever settings in `initialize_qa_chain()`:

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 6}  # Change k to retrieve more/fewer chunks
)
```

## How It Works

1. **Document Loading**: 
   - PDFs are loaded using PyMuPDF and normalized (references/appendix removed)
   - PPTX files are processed using Unstructured
   - Markdown files are parsed and chunked

2. **Text Processing**:
   - Documents are chunked by markdown-style headings (##, ###, etc.)
   - Text is normalized to remove noise and preserve structure

3. **Vector Storage**:
   - Chunks are embedded using Ollama's `nomic-embed-text` model
   - Embedded chunks are stored in ChromaDB with metadata

4. **Retrieval & Generation**:
   - User queries are embedded and used to retrieve relevant chunks
   - Retrieved context is combined with chat history
   - Ollama's `llama3.1` model generates answers based on the context

## Technical Details

- **Embedding Model**: `nomic-embed-text` (via Ollama)
- **LLM**: `llama3.1` (via Ollama)
- **Vector Store**: ChromaDB (in-memory)
- **Chunking Strategy**: Title-based chunking with min/max size limits
- **Retrieval**: Similarity search with top-k retrieval (default k=6)

## Troubleshooting

### Ollama Not Running
Make sure Ollama is running before starting the bot:
```bash
ollama serve
```

### Model Not Found
Ensure you've pulled the required models:
```bash
ollama pull nomic-embed-text
ollama pull llama3.1
```

### Empty Documents
If documents fail to load, check:
- File paths are correct
- Files are not corrupted
- Files contain readable text content

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- [Donut Paper](https://arxiv.org/abs/2111.15664) - Original Donut research paper
- [LangChain](https://www.langchain.com/) - Framework for LLM applications
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [Ollama](https://ollama.ai/) - Local LLM runtime
