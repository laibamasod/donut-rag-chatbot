from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from unstructured.partition.pptx import partition_pptx
from unstructured.partition.md import partition_md

import chromadb
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
import re


# ============================================================================
# Normalization Functions
# ============================================================================

def remove_references_and_appendix(text: str) -> str:
    """
    Remove References and Appendix sections from text.
    Uses simple string methods (no regex) to find keywords and cut text.
    
    Args:
        text: Input text to clean
        
    Returns:
        Cleaned text with references/appendix removed
    """
    text_lower = text.lower()
    keywords = ["references", "appendix"]
    
    # Find the earliest occurrence of any keyword
    cut_position = None
    for keyword in keywords:
        pos = text_lower.find(keyword)
        if pos != -1:
            # Check if it's likely a section header (on its own line)
            if pos == 0 or text_lower[pos-1] in '\n\r':
                if cut_position is None or pos < cut_position:
                    cut_position = pos
                    break
    
    if cut_position:
        return text[:cut_position]
    return text


def identify_headings(text: str) -> list[dict]:
    """
    Identify section headings/titles in text using markdown-style headings.
    
    Detects only markdown-style headings (##, ###, ####, etc.)
    
    Args:
        text: Input text to analyze
        
    Returns:
        List of dictionaries with 'position', 'text', 'type', and 'line_index' keys
    """
    lines = text.splitlines()
    headings = []
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if not line_stripped:
            continue
        
        # Markdown-style headings (##, ###, ####, etc.)
        if line_stripped.startswith('##'):
            # Calculate position in original text
            position = sum(len(lines[j]) + 1 for j in range(i))
            headings.append({
                'position': position,
                'text': line_stripped,
                'type': 'markdown',
                'line_index': i
            })
    
    return headings


def normalize_pdf_text(text: str) -> str:
    """
    Main normalization function that orchestrates text cleaning.
    
    Steps:
    1. Remove references/appendix sections
    2. Clean up excessive whitespace
    3. Preserve identified headings
    
    Args:
        text: Raw PDF text
        
    Returns:
        Normalized text
    """
    # Remove references and appendix
    text = remove_references_and_appendix(text)
    
    # Clean up excessive whitespace (more than 2 consecutive newlines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Remove trailing whitespace from each line
    lines = [line.rstrip() for line in text.splitlines()]
    text = '\n'.join(lines)
    
    return text.strip()


# ============================================================================
# Chunking Functions
# ============================================================================

def chunk_by_title(text: str, min_chunk_size: int = 100, max_chunk_size: int = 2000) -> list[str]:
    """
    Split text into chunks based on markdown-style headings (##, ###, etc.).
    
    Uses identify_headings() to find section boundaries and preserves
    headings with their content. Handles chunk size limits.
    
    Args:
        text: Text to chunk
        min_chunk_size: Minimum size for a chunk
        max_chunk_size: Maximum size for a chunk
        
    Returns:
        List of text chunks
    """
    headings = identify_headings(text)
    lines = text.splitlines()
    chunks = []
    current_chunk = []
    current_title = None
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        
        # Check if this line is a heading
        is_heading = any(h['line_index'] == i for h in headings)
        
        if is_heading:
            # Save current chunk if it has content
            if current_chunk and len('\n'.join(current_chunk)) >= min_chunk_size:
                chunk_text = '\n'.join(current_chunk)
                if current_title:
                    chunk_text = f"{current_title}\n{chunk_text}"
                chunks.append(chunk_text)
            
            # Start new chunk with this title
            current_chunk = [line_stripped]
            current_title = line_stripped
        else:
            # Add to current chunk
            if line_stripped:
                current_chunk.append(line_stripped)
            
            # If chunk gets too large, split it
            current_text = '\n'.join(current_chunk)
            if len(current_text) > max_chunk_size:
                # Split the current chunk
                split_text = current_text[:max_chunk_size]
                if current_title:
                    split_text = f"{current_title}\n{split_text}"
                chunks.append(split_text)
                # Keep the rest for next chunk
                remaining = current_text[max_chunk_size:]
                current_chunk = [remaining] if remaining else []
    
    # Add final chunk
    if current_chunk:
        chunk_text = '\n'.join(current_chunk)
        if current_title:
            chunk_text = f"{current_title}\n{chunk_text}"
        if len(chunk_text) >= min_chunk_size:
            chunks.append(chunk_text)
    
    return chunks


# ============================================================================
# Document Loading Functions
# ============================================================================

def load_pdf(filename: str) -> list[Document]:
    """
    Load and normalize PDF file.
    
    Args:
        filename: Path to PDF file
        
    Returns:
        List of Document objects with normalized content
    """
    print(f"Loading PDF: {filename}...")
    loader = PyMuPDF4LLMLoader(filename, mode="single")
    pdf_docs = loader.load()
    
    if not pdf_docs or not pdf_docs[0].page_content.strip():
        raise ValueError(f"PDF {filename} is empty or could not be loaded")
    
    # Normalize the text
    normalized_text = normalize_pdf_text(pdf_docs[0].page_content)
    
    # Chunk by title
    print("Chunking PDF by title...")
    pdf_chunks = chunk_by_title(normalized_text)
    
    # Convert to LangChain Documents
    pdf_documents = []
    for i, chunk in enumerate(pdf_chunks):
        doc = Document(
            page_content=chunk,
            metadata={
                "source": filename,
                "chunk_index": i,
                "total_chunks": len(pdf_chunks),
                "file_type": "pdf"
            }
        )
        pdf_documents.append(doc)
    
    print(f"Created {len(pdf_documents)} chunks from PDF")
    return pdf_documents


def load_pptx(filename: str) -> list[Document]:
    """
    Load PPTX file.
    
    Args:
        filename: Path to PPTX file
        
    Returns:
        List of Document objects
    """
    print(f"Loading PPTX: {filename}...")
    pptx_elements = partition_pptx(filename=filename)
    print(f"Loaded {len(pptx_elements)} elements from PPTX")
    
    # Debug: Show element types
    element_types = {}
    for element in pptx_elements:
        element_type = getattr(element, 'category', 'Unknown')
        element_types[element_type] = element_types.get(element_type, 0) + 1
    
    if element_types:
        print(f"Element types found: {element_types}")
    
    documents = []
    skipped_count = 0
    for element in pptx_elements:
        # Check if element has text
        has_text = hasattr(element, 'text') and element.text and element.text.strip()
        
        if not has_text:
            element_type = getattr(element, 'category', 'Unknown')
            skipped_count += 1
            continue
        
        metadata = {}
        if hasattr(element, 'metadata') and element.metadata:
            metadata_dict = element.metadata.to_dict()
            if "filename" in metadata_dict:
                metadata["source"] = metadata_dict["filename"]
            else:
                metadata["source"] = filename
        else:
            metadata["source"] = filename
        
        metadata["file_type"] = "pptx"
        element_type = getattr(element, 'category', 'Unknown')
        metadata["element_type"] = element_type
        
        documents.append(Document(page_content=element.text, metadata=metadata))
    
    if skipped_count > 0:
        print(f"Skipped {skipped_count} elements without text (likely images or empty elements)")
    
    print(f"Created {len(documents)} documents from PPTX")
    return documents


def load_markdown(filename: str) -> list[Document]:
    """
    Load Markdown file.
    
    Args:
        filename: Path to Markdown file
        
    Returns:
        List of Document objects
    """
    print(f"Loading Markdown: {filename}...")
    md_elements = partition_md(filename=filename)
    print(f"Loaded {len(md_elements)} elements from Markdown")
    
    documents = []
    for element in md_elements:
        if not hasattr(element, 'text') or not element.text or not element.text.strip():
            continue
        
        metadata = {}
        if hasattr(element, 'metadata') and element.metadata:
            metadata_dict = element.metadata.to_dict()
            if "filename" in metadata_dict:
                metadata["source"] = metadata_dict["filename"]
            else:
                metadata["source"] = filename
        else:
            metadata["source"] = filename
        
        metadata["file_type"] = "markdown"
        
        documents.append(Document(page_content=element.text, metadata=metadata))
    
    print(f"Created {len(documents)} documents from Markdown")
    return documents


# ============================================================================
# Main Processing Function
# ============================================================================

def process_documents(pdf_file: str = None, pptx_file: str = None, md_file: str = None) -> list[Document]:
    """
    Main processing function that loads and combines all documents.
    
    Args:
        pdf_file: Path to PDF file (optional)
        pptx_file: Path to PPTX file (optional)
        md_file: Path to Markdown file (optional)
        
    Returns:
        Combined list of Document objects from all sources
    """
    all_documents = []
    
    if pdf_file:
        all_documents.extend(load_pdf(pdf_file))
    
    if pptx_file:
        all_documents.extend(load_pptx(pptx_file))
    
    if md_file:
        all_documents.extend(load_markdown(md_file))
    
    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents


# ============================================================================
# QA Chain Initialization
# ============================================================================

def initialize_qa_chain(
    pdf_file: str = None,
    pptx_file: str = None,
    md_file: str = None,
    collection_name: str = "donut_corpus"
):
    """
    Initialize and return the QA chain along with an empty chat history.
    
    Args:
        pdf_file: Path to PDF file (optional)
        pptx_file: Path to PPTX file (optional)
        md_file: Path to Markdown file (optional)
        collection_name: Name for the Chroma collection
        
    Returns:
        Tuple of (qa_chain, chat_history) where chat_history is an empty list
    """
    # Initialize Chroma client
    chroma_client = chromadb.Client()
    
    # Initialize Ollama embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Process documents
    documents = process_documents(
        pdf_file=pdf_file,
        pptx_file=pptx_file,
        md_file=md_file
    )
    
    # Create Chroma vector store with langchain
    print("\nCreating Chroma vector store...")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        client=chroma_client,
        collection_name=collection_name
    )
    
    print(f"Successfully stored {len(documents)} chunks in Chroma")
    print("Vector store created with source metadata for each document")
    
    # Initialize Ollama LLM with llama3.1
    print("Initializing Ollama LLM...")
    llm = OllamaLLM(model="llama3.1", temperature=0)
    
    # Create retriever
    print("Creating retriever...")
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )
    
    # Define system prompt template with chat history support
    system_prompt = """You are an AI assistant for answering questions about the Donut document understanding model.
    You are given the following extracted parts of a long document and a question. Provide a conversational answer.
    If you don't know the answer, just say "Hmm, I'm not sure." Don't try to make up an answer.
    If the question is not about Donut, politely inform them that you are tuned to only answer questions about Donut.

    Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.

    {context}"""
    
    # Create chat prompt template with placeholders for context and chat history
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])
    
    # Create document chain that combines retrieved documents into the prompt
    print("Creating document chain...")
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    # Create retrieval chain that chains the retriever with the document chain
    print("Creating retrieval chain...")
    qa_chain = create_retrieval_chain(retriever, document_chain)
    
    print("QA chain ready!\n")
    
    # Initialize empty chat history
    chat_history = []
    
    return qa_chain, chat_history


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main execution function with interactive chat loop"""
    # Initialize QA chain
    qa_chain, chat_history = initialize_qa_chain(
        pdf_file="donut_paper.pdf",
        pptx_file="donut.pptx",
        md_file="donut.md"
    )
    
    # Welcome message
    print("=" * 70)
    print("Welcome to the Donut RAG Chat Bot!")
    print("=" * 70)
    print("\nAsk me questions about the Donut document understanding model.")
    print("Commands:")
    print("  - Type your question and press Enter")
    print("  - Type 'quit', 'exit', or 'q' to exit")
    print("  - Type 'clear' to clear chat history")
    print("=" * 70)
    print()
    
    # Interactive loop
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            # Handle empty input
            if not user_input:
                continue
            
            # Handle exit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Handle clear history command
            if user_input.lower() == 'clear':
                chat_history = []
                print("Chat history cleared.\n")
                continue
            
            # Show loading indicator
            print("\nThinking... (this may take 30-60 seconds)")
            
            # Invoke QA chain
            result = qa_chain.invoke({
                "input": user_input,
                "chat_history": chat_history
            })
            
            # Get the answer
            answer = result.get("answer", "Sorry, I couldn't generate an answer.")
            
            # Display answer
            print("\nBot:")
            print("-" * 70)
            print(answer)
            print("-" * 70)
            print()
            
            # Update chat history
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=answer))
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again or type 'quit' to exit.\n")


if __name__ == "__main__":
    main()
