import sys
import time
from pathlib import Path

# Add backend parent directory to Python path if run standalone
backend_dir = Path(__file__).resolve().parent
if str(backend_dir.parent) not in sys.path:
    sys.path.insert(0, str(backend_dir.parent))

from backend.config import config
from backend.embeddings import EmbeddingGenerator
from backend.retriever import DocumentLoader, Chunker, FAISSVectorStore


def run_ingestion():
    """Executes full document ingestion pipeline for UIAI Gym Knowledge Base."""
    print("=" * 60)
    print("      UIAI GYM RAG - DOCUMENT INGESTION PIPELINE")
    print("=" * 60)
    start_time = time.time()

    # Step 1: Check API Key
    if not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "your_gemini_api_key_here":
        print("\n[ERROR] GEMINI_API_KEY is not configured in backend/.env!")
        print("Please edit backend/.env and add your valid Gemini API Key before running ingestion.")
        sys.exit(1)

    # Step 2: Load Documents
    print(f"\n[1/5] Loading text files from: {config.DATA_DIR}")
    loader = DocumentLoader(data_dir=config.DATA_DIR)
    documents = loader.load_documents()
    print(f" -> Found {len(documents)} document(s).")
    for doc in documents:
        print(f"    - {doc['source']} ({len(doc['content'])} characters)")

    if not documents:
        print("[ERROR] No data documents found in data directory. Aborting.")
        sys.exit(1)

    # Step 3: Chunk Documents
    print(f"\n[2/5] Chunking documents (Chunk Size: {config.CHUNK_SIZE}, Overlap: {config.CHUNK_OVERLAP})...")
    chunker = Chunker(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = chunker.chunk_documents(documents)
    print(f" -> Created {len(chunks)} chunk(s).")

    # Step 4: Generate Embeddings
    print(f"\n[3/5] Generating normalized embeddings with model '{config.EMBEDDING_MODEL}'...")
    embedder = EmbeddingGenerator(api_key=config.GEMINI_API_KEY, model_name=config.EMBEDDING_MODEL)
    chunk_texts = [c["text"] for c in chunks]
    
    try:
        embeddings = embedder.embed_documents(chunk_texts)
        print(f" -> Generated embeddings matrix shape: {embeddings.shape}")
    except Exception as e:
        print(f"\n[ERROR] Embedding generation failed: {e}")
        sys.exit(1)

    # Step 5: Create & Save FAISS Index
    print("\n[4/5] Building FAISS Index (IndexFlatIP with normalized vectors)...")
    vector_store = FAISSVectorStore(index_path=config.INDEX_PATH, chunks_path=config.CHUNKS_PATH)
    vector_store.create_index(embeddings, chunks)

    print(f"\n[5/5] Saving index to: {config.INDEX_PATH}")
    vector_store.save()

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f" SUCCESS! Ingestion completed in {elapsed:.2f} seconds.")
    print(f" Index saved at: {config.INDEX_PATH}")
    print(f" Metadata saved at: {config.CHUNKS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    run_ingestion()
