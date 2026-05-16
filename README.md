# ResearchMind

ResearchMind is an AI-powered research assistant designed to process complex queries, retrieve information from both private documents and the web, and provide grounded, well-cited answers. It also exposes a visible reasoning trace so you can see exactly how it arrived at its conclusions.

## Architecture Overview

The system uses a modern full-stack architecture separated into a Next.js frontend and a FastAPI backend, orchestrated by LangGraph.

### Frontend
- **Interface:** A React-based UI for chat interactions and document uploading.
- **Stream Consumer:** Handles server-sent events (SSE) for real-time streaming of answers.
- **Trace Panel:** Displays the agent's step-by-step reasoning and execution trace.

### Backend
- **API:** FastAPI endpoints managing document ingestion and chat interactions.
- **Agent Graph (LangGraph):**
  - **Planner:** Decomposes queries, detects adversarial inputs, and plans sub-questions.
  - **Retriever:** Executes hybrid search (Dense + BM25), cross-encoder reranking, and web search fallbacks.
  - **Synthesizer:** Generates grounded answers with inline citations.
  - **Critic:** Verifies citations, detects hallucinations, and triggers retry routing if necessary.
- **Storage:** Uses ChromaDB for persistent vector storage and local file storage for uploaded documents.

## Setup Instructions

### Prerequisites
- Python 3.11 or higher
- Node.js 20 or higher
- (Optional) Docker and Docker Compose

### 1. Clone the Repository

```bash
git clone <repo-url>
cd ujjwal-assignment-skillmine
```

### 2. Environment Configuration

**Backend:**
```bash
cp backend/.env.example backend/.env
```
Ensure you fill in your required API keys in the `.env` file (e.g., GROQ_API_KEY).

**Frontend:**
```bash
cp frontend/.env.local.example frontend/.env.local
```

### 3. Running the Application Locally

**Backend:**
```bash
cd backend
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
The API documentation will be available at http://localhost:8000/docs.

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```
The application will be accessible at http://localhost:3000.

### 4. Running with Docker

For a complete full-stack deployment, ensure your `backend/.env` is configured, then run:
```bash
docker compose up --build
```

## Retrieval Strategy

The application implements a hybrid search approach combining dense vector similarity (ChromaDB with all-MiniLM-L6-v2) and sparse keyword matching (BM25). These results are fused using Reciprocal Rank Fusion (RRF) to capture both semantic meaning and exact keyword matches. A cross-encoder reranking step is applied to the top results to ensure high precision before the context is passed to the generation phase.

## API Keys

For development, you can utilize the free tiers provided by:
- **Groq:** Fast LLM inference.
- **Tavily:** Search API for web grounding.

## Project Structure

The repository is organized as a monorepo containing both the frontend and backend applications. This makes it easier to manage dependencies, run end-to-end tests, and keep the application code synchronized.
- `/backend`: Contains the FastAPI application, LangGraph agent logic, and document ingestion services.
- `/frontend`: Contains the Next.js application, UI components, and streaming logic.
- `/data`: Used for local document storage and ChromaDB persistence.
- `/eval`: Contains evaluation datasets and testing scripts.
