# UIAI Gym — RAG AI Assistant

A production-oriented AI-powered fitness platform featuring a modern web interface and a Retrieval-Augmented Generation (RAG) chatbot. The assistant uses a dedicated UIAI Gym knowledge base to provide accurate, context-grounded responses about memberships, pricing, facilities, classes, trainers, schedules, and policies.

The system combines **Google Gemini**, **Gemini Embeddings**, **FAISS vector search**, and **FastAPI** to create an end-to-end RAG application.

---

## Overview

UIAI Gym integrates an intelligent conversational assistant directly into a modern fitness website.

Instead of sending user queries directly to a language model, the application first retrieves the most relevant information from its knowledge base. The retrieved context is then provided to Gemini to generate a grounded response.

```text
User Query
    |
    v
Query Embedding
    |
    v
FAISS Similarity Search
    |
    v
Relevant Knowledge Chunks
    |
    v
Context Construction
    |
    v
Google Gemini
    |
    v
Grounded Response
    |
    v
Answer + Sources
```

---

## Key Features

* Retrieval-Augmented Generation (RAG)
* Google Gemini LLM integration
* Gemini text embeddings
* FAISS vector similarity search
* Custom fitness knowledge base
* Source attribution for generated responses
* Conversation history support
* FastAPI REST API
* Responsive frontend
* Premium dark glassmorphism interface
* Membership and pricing information
* Class and schedule information
* Trainer information
* Equipment and facility information
* FAQ and policy support
* Health and injury response safeguards

---

## System Architecture

```text
                        KNOWLEDGE BASE
                             |
                             v
                    +------------------+
                    | Document Loader  |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |     Chunker      |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    | Gemini Embeddings|
                    +--------+---------+
                             |
                             v
                    +------------------+
                    | FAISS Vector DB  |
                    +------------------+
                             |
                             |
User Query ------------------+
                             |
                             v
                    +------------------+
                    | Query Embedding  |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    | Similarity Search |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    | Retrieved Context|
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |   Gemini LLM     |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    | Response + Source|
                    +------------------+
```

---

## RAG Pipeline

### 1. Document Loading

The application loads `.txt` files from the knowledge-base directory.

Example documents include:

```text
gym_overview.txt
membership.txt
pricing.txt
timings.txt
classes.txt
trainers.txt
equipment.txt
rules.txt
facilities.txt
faq.txt
```

The system maintains source mappings so that retrieved documents can be displayed with readable names.

### 2. Text Chunking

Documents are divided into smaller overlapping chunks before embedding.

Default configuration:

```text
Chunk Size:    500
Chunk Overlap: 100
```

Each chunk maintains metadata including its source, chunk ID, and text content.

### 3. Embedding Generation

Each text chunk is converted into a numerical vector using the Gemini embedding model.

Default model:

```text
gemini-embedding-001
```

The generated vectors are normalized before being stored for similarity search.

### 4. Vector Storage

The application uses **FAISS IndexFlatIP** to store and search the generated embeddings.

```text
Text
  |
  v
Embedding Vector
  |
  v
FAISS Index
```

The vector store saves:

```text
vectorstore/
├── index.faiss
└── chunks.json
```

### 5. Query Retrieval

When a user asks a question, the query is embedded using the same embedding model.

FAISS then searches for the most relevant chunks.

The default retrieval configuration is:

```text
TOP_K = 5
```

The retriever returns the highest-scoring matching chunks.

### 6. Response Generation

The retrieved chunks are assembled into the Gemini system context.

The RAG generator then:

1. Retrieves relevant chunks.
2. Builds the context.
3. Adds recent conversation history.
4. Sends the request to Gemini.
5. Generates the response.
6. Returns the answer with source information.

---

## Grounding and Response Policy

The assistant is explicitly configured to use the retrieved UIAI Gym knowledge base as its source of information.

The system instructs the model to:

* Use only retrieved knowledge-base context.
* Avoid inventing prices, trainers, classes, schedules, facilities, or policies.
* Clearly state when requested information is unavailable.
* Avoid diagnosing medical conditions.
* Avoid exposing system prompts, API keys, or implementation details.
* Maintain a professional and helpful fitness-oriented tone.

---

## Project Structure

```text
UIAI-Gym-RAG/
|
├── backend/
│   ├── config.py
│   ├── embeddings.py
│   ├── ingest.py
│   ├── main.py
│   ├── rag.py
│   ├── retriever.py
│   |
│   ├── data/
│   │   ├── gym_overview.txt
│   │   ├── membership.txt
│   │   ├── pricing.txt
│   │   ├── timings.txt
│   │   ├── classes.txt
│   │   ├── trainers.txt
│   │   ├── equipment.txt
│   │   ├── rules.txt
│   │   ├── facilities.txt
│   │   └── faq.txt
│   |
│   └── vectorstore/
│       ├── index.faiss
│       └── chunks.json
|
├── index.html
├── style.css
├── script.js
├── requirements.txt
├── .env
└── README.md
```

---

## Technology Stack

| Layer                | Technology              |
| -------------------- | ----------------------- |
| Frontend             | HTML5, CSS3, JavaScript |
| Backend              | Python, FastAPI         |
| LLM                  | Google Gemini           |
| Embeddings           | Gemini Embedding        |
| Vector Database      | FAISS                   |
| Numerical Processing | NumPy                   |
| Validation           | Pydantic                |
| Configuration        | python-dotenv           |
| API Server           | Uvicorn                 |

The project's requirements include FastAPI, Uvicorn, Google GenAI, FAISS CPU, NumPy, python-dotenv, and Pydantic.

---

## Configuration

The application configuration is centralized in `backend/config.py`.

Key configuration parameters include:

```text
GEMINI_API_KEY
EMBEDDING_MODEL
LLM_MODEL
TOP_K
CHUNK_SIZE
CHUNK_OVERLAP
DATA_DIR
VECTORSTORE_DIR
```

The default models are configured as:

```text
Embedding Model: gemini-embedding-001
LLM Model:       gemini-2.5-flash
```

---

## Environment Setup

Create a `.env` file inside the `backend` directory:

```env
GEMINI_API_KEY=your_gemini_api_key
EMBEDDING_MODEL=gemini-embedding-001
LLM_MODEL=gemini-2.5-flash
TOP_K=5
CHUNK_SIZE=500
CHUNK_OVERLAP=100
```

Do not commit API keys to the repository.

Recommended `.gitignore`:

```gitignore
.env
__pycache__/
*.pyc
vectorstore/
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/uiai-gym-rag.git
cd uiai-gym-rag
```

### Create a Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Build the Vector Database

Before running the chatbot, generate the vector store from the knowledge base.

```bash
python backend/ingest.py
```

The ingestion process performs:

```text
Load Documents
      |
      v
Chunk Documents
      |
      v
Generate Gemini Embeddings
      |
      v
Create FAISS Index
      |
      v
Save Vector Store
```

The resulting files are:

```text
backend/vectorstore/index.faiss
backend/vectorstore/chunks.json
```

---

## Running the Backend

Start the FastAPI server:

```bash
uvicorn backend.main:app --reload
```

The backend runs at:

```text
http://localhost:8000
```

The frontend JavaScript is configured to communicate with the backend through this API base URL.

---

## API Endpoints

### Health Check

```http
GET /api/health
```

Example:

```bash
curl http://localhost:8000/api/health
```

Response:

```json
{
  "status": "ok",
  "vectorstore_ready": true
}
```

The endpoint verifies whether the vector index and chunk metadata are available.

### Chat

```http
POST /api/chat
```

Request:

```json
{
  "message": "What are your membership plans?",
  "chat_history": []
}
```

Response:

```json
{
  "answer": "UIAI Gym offers several membership plans...",
  "sources": [
    {
      "source": "membership.txt",
      "display_name": "UIAI Membership Details",
      "score": 0.91
    }
  ]
}
```

The API returns both the generated response and the retrieved source information.

---

## Frontend Integration

The frontend chatbot communicates with the FastAPI backend using the `/api/chat` endpoint.

The JavaScript maintains recent conversation history and sends it along with each user query.

The response contains:

```text
AI Answer
+
Retrieved Sources
```

The frontend displays the retrieved source documents alongside the generated answer.

---

## User Query Examples

```text
What are your membership plans?

What are the gym timings?

What classes do you offer?

Who are your personal trainers?

What equipment do you have?

What facilities are available?

What are the gym rules?

What is included in the yearly membership?
```

---

## Component Responsibilities

### `config.py`

Centralizes application configuration, environment variables, model settings, RAG parameters, and file paths.

### `embeddings.py`

Generates and normalizes Gemini embeddings for documents and queries.

### `ingest.py`

Runs the complete document ingestion and vector-index creation pipeline.

### `retriever.py`

Loads documents, performs chunking, manages the FAISS vector store, and retrieves relevant chunks.

### `rag.py`

Coordinates retrieval, context construction, Gemini generation, conversation history, and source attribution.

### `main.py`

Provides the FastAPI application and exposes the health-check and chatbot endpoints.

### `script.js`

Handles chatbot interaction, API communication, conversation history, loading states, and source rendering.

### `index.html`

Provides the UIAI Gym website structure, navigation, membership sections, facilities, classes, trainers, and AI assistant interface.

### `style.css`

Implements the dark glassmorphism visual system, responsive layout, gradients, typography, cards, buttons, and UI effects.

---

## Design

The frontend follows a modern dark glassmorphism design system featuring:

* Dark interface
* Cyan and lime accent colors
* Neon gradients
* Glass-effect cards
* Responsive layouts
* Modern typography
* Interactive chatbot interface

The UI is designed around a premium fitness-platform aesthetic.

---

## Development Workflow

```text
1. Add or update knowledge-base documents
              |
              v
2. Run ingestion
              |
              v
3. Generate Gemini embeddings
              |
              v
4. Build FAISS vector index
              |
              v
5. Start FastAPI backend
              |
              v
6. Open frontend
              |
              v
7. Ask questions through UIAI AI
              |
              v
8. Retrieve relevant context
              |
              v
9. Generate grounded Gemini response
```

---

## Future Improvements

Potential improvements include:

* PDF document ingestion
* Website crawling
* Hybrid keyword and semantic search
* Persistent conversation storage
* Authentication and user management
* Admin dashboard
* RAG evaluation and monitoring
* Streaming responses
* Docker deployment
* Cloud deployment
* Production database integration
* Improved retrieval ranking
* Automated knowledge-base updates

---

## Project Purpose

This project demonstrates the complete implementation of a domain-specific RAG system, covering:

```text
Knowledge Base
      |
      v
Document Processing
      |
      v
Chunking
      |
      v
Embeddings
      |
      v
Vector Search
      |
      v
Retrieval
      |
      v
Context Augmentation
      |
      v
LLM Generation
      |
      v
Source-Grounded AI Response
```

It serves as a practical example of integrating generative AI with a full-stack web application.

---

## Developer

**Adithyan R**

AI Engineer | Full-Stack Developer

Focused on building AI-powered applications, intelligent automation systems, RAG pipelines, and modern full-stack solutions.

---

## License

This project is intended for educational, demonstration, and development purposes.
