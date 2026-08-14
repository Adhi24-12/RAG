import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure root directory is in sys.path
backend_dir = Path(__file__).resolve().parent
if str(backend_dir.parent) not in sys.path:
    sys.path.insert(0, str(backend_dir.parent))

from backend.config import config
from backend.rag import RAGGenerator

# Initialize FastAPI App
app = FastAPI(
    title="UIAI Gym RAG AI Assistant API",
    description="Production-ready RAG backend using Gemini Embeddings, FAISS Vector Search, and Gemini LLM.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production as needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG Generator Instance
rag_generator: Optional[RAGGenerator] = None

@app.on_event("startup")
def startup_event():
    global rag_generator
    try:
        rag_generator = RAGGenerator()
        print("[INFO] RAG Generator service initialized successfully.")
    except Exception as e:
        print(f"[WARNING] Startup initialization notice: {e}")

# Request & Response Schemas
class ChatMessage(BaseModel):
    role: str = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., description="Message text content")

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User's query message")
    chat_history: Optional[List[ChatMessage]] = Field(default=[], description="Recent conversation history")

class SourceItem(BaseModel):
    source: str
    display_name: str
    score: float

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]

class HealthResponse(BaseModel):
    status: str
    vectorstore_ready: bool


@app.get("/api/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint to verify backend service status."""
    is_index_ready = config.INDEX_PATH.exists() and config.CHUNKS_PATH.exists()
    return {
        "status": "ok",
        "vectorstore_ready": is_index_ready
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """
    RAG Chat endpoint answering user questions about UIAI Gym.
    """
    global rag_generator
    user_query = request.message.strip()
    
    if not user_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty."
        )

    if not rag_generator:
        rag_generator = RAGGenerator()

    # Convert Pydantic history objects to dicts
    history_dicts = [{"role": msg.role, "content": msg.content} for msg in request.chat_history] if request.chat_history else []

    try:
        result = rag_generator.generate_response(query=user_query, chat_history=history_dicts)
        return result
    except Exception as e:
        print(f"[ERROR] API Chat Error: {e}")
        return {
            "answer": "Sorry, I'm having trouble connecting right now. Please try again or contact UIAI Gym directly.",
            "sources": []
        }
