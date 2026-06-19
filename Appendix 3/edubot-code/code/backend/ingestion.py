# backend/ingestion.py
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_chunk_pdf(file_path):
    """Load and chunk a PDF with metadata."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # 1. Load PDF
    try:
        loader = PyPDFLoader(file_path)
        pages = loader.load()
    except Exception as e:
        raise Exception(f"Error reading PDF: {e}")

    # 2. Split text (chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(pages)

    print(f"✅ Processed: {file_path}")
    print(f"📄 Pages: {len(pages)}")
    print(f"🧩 Chunks: {len(chunks)}")

    return chunks
