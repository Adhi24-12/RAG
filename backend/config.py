import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory: backend/
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env file
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path)

class Config:
    # API Settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # Model Settings
    # Prompt requests gemini-embedding-001
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    # Prompt requests gemini-2.5-flash
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")

    # RAG / Retrieval Parameters
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # File & Directory Paths
    DATA_DIR: Path = BASE_DIR / "data"
    VECTORSTORE_DIR: Path = BASE_DIR / "vectorstore"
    INDEX_PATH: Path = VECTORSTORE_DIR / "index.faiss"
    CHUNKS_PATH: Path = VECTORSTORE_DIR / "chunks.json"

    # Display mappings for source transparency
    SOURCE_TITLE_MAP = {
        "gym_overview.txt": "UIAI Gym Overview",
        "membership.txt": "UIAI Membership Details",
        "pricing.txt": "UIAI Membership & Pricing",
        "timings.txt": "UIAI Gym Timings & Schedule",
        "classes.txt": "UIAI Fitness Classes",
        "trainers.txt": "UIAI Personal Trainers",
        "equipment.txt": "UIAI Equipment & Zones",
        "rules.txt": "UIAI Gym Rules & Policies",
        "facilities.txt": "UIAI Gym Facilities",
        "faq.txt": "UIAI Frequently Asked Questions"
    }

config = Config()
