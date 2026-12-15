"""Split PDFs into chunks, embed them with a local model and store them in ChromaDB.

    python -m app.ingest docs/your_file.pdf     # one file
    python -m app.ingest                        # every PDF in docs/
"""

import hashlib
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_store(persist_dir: str = PERSIST_DIR, embeddings=None) -> Chroma:
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings or get_embeddings())


def chunk_id(source: str, page: int, position: int, text: str) -> str:
    """Stable ID, so ingesting the same file again updates chunks instead of duplicating them."""
    return hashlib.sha256(f"{source}|{page}|{position}|{text}".encode()).hexdigest()


def ingest_docs(pdf_path: str, persist_dir: str = PERSIST_DIR, embeddings=None) -> int:
    """Store one PDF and return how many chunks it produced."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {pdf_path}")

    pages = PyPDFLoader(str(path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
    if not chunks:
        raise ValueError(f"No extractable text in {path.name}. Scanned PDFs need OCR first.")

    for chunk in chunks:
        chunk.metadata = {"source": path.name, "page": chunk.metadata.get("page", 0) + 1}
    ids = [
        chunk_id(c.metadata["source"], c.metadata["page"], i, c.page_content)
        for i, c in enumerate(chunks)
    ]
    store = get_store(persist_dir, embeddings)
    old = store.get(where={"source": path.name})["ids"]
    stale = list(set(old) - set(ids))
    store.add_documents(chunks, ids=ids)
    if stale:  # the file changed since it was last ingested
        store.delete(ids=stale)
    return len(chunks)


def ingest_folder(folder: str = "docs", persist_dir: str = PERSIST_DIR) -> int:
    """Store every PDF in a folder and return the total number of chunks."""
    pdfs = sorted(Path(folder).glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {Path(folder).resolve()}")
        return 0
    embeddings = get_embeddings()
    return sum(ingest_docs(str(p), persist_dir, embeddings) for p in pdfs)


if __name__ == "__main__":
    total = ingest_docs(sys.argv[1]) if len(sys.argv) > 1 else ingest_folder()
    print(f"Stored {total} chunks in {PERSIST_DIR}")
