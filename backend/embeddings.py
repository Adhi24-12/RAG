import os
import numpy as np
from typing import List
from backend.config import config

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class EmbeddingGenerator:
    """
    Generates text embeddings using Google Gemini API and normalizes them for FAISS cosine similarity.
    """
    def __init__(self, api_key: str = None, model_name: str = None):
        self.api_key = api_key or config.GEMINI_API_KEY
        self.model_name = model_name or config.EMBEDDING_MODEL

        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            print("[WARNING] GEMINI_API_KEY is missing or unconfigured. Please add your key to backend/.env")

        self.client = None
        if GENAI_AVAILABLE and self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"[WARNING] Failed to initialize Gemini genai.Client: {e}")

    def normalize(self, vector: np.ndarray) -> np.ndarray:
        """Normalizes a 1D or 2D numpy array to unit length (L2 norm)."""
        if vector.ndim == 1:
            norm = np.linalg.norm(vector)
            if norm == 0:
                return vector
            return vector / norm
        else:
            norms = np.linalg.norm(vector, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return vector / norms

    def embed_text(self, text: str) -> np.ndarray:
        """Generates a normalized embedding for a single text string."""
        if not self.client:
            raise ValueError(
                "Gemini API client is not initialized. Please set a valid GEMINI_API_KEY in backend/.env"
            )

        try:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=text,
            )
            # Extract float vector
            embedding_vals = response.embeddings[0].values
            vector = np.array(embedding_vals, dtype=np.float32)
            return self.normalize(vector)
        except Exception as e:
            # Fallback model check if model prefix differs
            if "not found" in str(e).lower() and self.model_name != "models/gemini-embedding-001":
                print("[INFO] Retrying embedding with 'models/gemini-embedding-001'...")
                response = self.client.models.embed_content(
                    model="models/gemini-embedding-001",
                    contents=text,
                )
                embedding_vals = response.embeddings[0].values
                vector = np.array(embedding_vals, dtype=np.float32)
                return self.normalize(vector)
            raise e

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Generates normalized embeddings for a list of document texts."""
        embeddings = []
        for idx, text in enumerate(texts):
            vec = self.embed_text(text)
            embeddings.append(vec)
        return np.vstack(embeddings).astype(np.float32)
