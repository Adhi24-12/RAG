import json
import os
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import faiss

from backend.config import config
from backend.embeddings import EmbeddingGenerator


class DocumentLoader:
    """Loads raw document text files from the data directory."""
    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or config.DATA_DIR

    def load_documents(self) -> List[Dict[str, str]]:
        documents = []
        if not self.data_dir.exists():
            print(f"[WARNING] Data directory {self.data_dir} does not exist.")
            return documents

        for file_path in sorted(self.data_dir.glob("*.txt")):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        documents.append({
                            "source": file_path.name,
                            "content": content
                        })
            except Exception as e:
                print(f"[ERROR] Reading file {file_path}: {e}")
        return documents


class Chunker:
    """Splits documents into overlapping chunks with metadata."""
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        chunks = []
        global_chunk_id = 0

        for doc in documents:
            source = doc["source"]
            text = doc["content"]
            
            # Simple text splitting by character length with overlap
            start = 0
            doc_len = len(text)
            
            if doc_len == 0:
                continue

            while start < doc_len:
                end = start + self.chunk_size
                chunk_text = text[start:end].strip()

                if chunk_text:
                    chunks.append({
                        "source": source,
                        "chunk_id": global_chunk_id,
                        "text": chunk_text
                    })
                    global_chunk_id += 1

                start += (self.chunk_size - self.chunk_overlap)

        return chunks


class FAISSVectorStore:
    """Manages FAISS vector storage, loading, indexing, and search."""
    def __init__(self, index_path: Path = None, chunks_path: Path = None):
        self.index_path = index_path or config.INDEX_PATH
        self.chunks_path = chunks_path or config.CHUNKS_PATH
        self.index = None
        self.chunks: List[Dict[str, Any]] = []

    def create_index(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]]):
        """Creates FAISS IndexFlatIP (Inner Product) with normalized vectors."""
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        self.chunks = chunks

    def save(self):
        """Saves index.faiss and chunks.json to vectorstore folder."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)

    def load(self) -> bool:
        """Loads existing index.faiss and chunks.json if available."""
        if not self.index_path.exists() or not self.chunks_path.exists():
            return False
        try:
            self.index = faiss.read_index(str(self.index_path))
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load vector store: {e}")
            return False

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Searches top_k most similar chunks using inner product score."""
        if self.index is None or len(self.chunks) == 0:
            return []

        if query_vector.ndim == 1:
            query_vector = np.expand_dims(query_vector, axis=0)

        # FAISS search
        top_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks) and idx >= 0:
                chunk_meta = self.chunks[idx].copy()
                chunk_meta["score"] = float(score)
                results.append(chunk_meta)

        return results


class Retriever:
    """High-level retriever combining EmbeddingGenerator and FAISSVectorStore."""
    def __init__(self, embedding_generator: EmbeddingGenerator = None, vector_store: FAISSVectorStore = None):
        self.embedder = embedding_generator or EmbeddingGenerator()
        self.vector_store = vector_store or FAISSVectorStore()

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        top_k = top_k or config.TOP_K
        if not self.vector_store.index:
            loaded = self.vector_store.load()
            if not loaded:
                print("[WARNING] Vector store index not found. Please run ingest.py first.")
                return []

        query_vec = self.embedder.embed_text(query)
        return self.vector_store.search(query_vec, top_k=top_k)
