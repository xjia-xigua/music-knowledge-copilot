# 🎵 Music Knowledge Copilot

An AI-powered music knowledge assistant that combines **RAG (Retrieval-Augmented Generation)** with **Knowledge Graph** to answer music-related questions with citations and graph-based evidence.

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────┐
│  User Query  │────▶│           LangGraph Router               │
└─────────────┘     │  Classifies query → Graph+RAG or RAG     │
                    └──────────┬───────────┬───────────────────┘
                               │           │
                    ┌──────────▼──┐  ┌─────▼──────────┐
                    │  Graph RAG   │  │   Vector RAG    │
                    │  (Neo4j)     │  │   (FAISS)       │
                    └──────────┬──┘  └─────┬──────────┘
                               │           │
                    ┌──────────▼───────────▼───────────┐
                    │     Response Generator            │
                    │  (Gemini + Citations + Evidence)  │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │     Recommendation Engine         │
                    │  (Graph-based music suggestions)  │
                    └──────────────────────────────────┘
```

## Tech Stack

- **LLM**: Google Gemini API
- **Embeddings**: Google Gemini Embedding
- **Vector Store**: FAISS
- **Knowledge Graph**: Neo4j
- **Orchestration**: LangGraph
- **API**: FastAPI
- **Database**: SQLite (conversation history)
- **Testing**: pytest

## Project Structure

```
music-knowledge-copilot/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration and environment variables
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py      # PDF reading and text extraction
│   │   ├── chunker.py         # Text chunking strategies
│   │   └── embedder.py        # Embedding generation
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py    # FAISS vector search
│   │   ├── graph_store.py     # Neo4j graph queries
│   │   └── hybrid.py          # Hybrid retrieval combining both
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── router.py          # LangGraph query router
│   │   ├── generator.py       # Response generation with citations
│   │   └── recommender.py     # Music recommendation engine
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py            # FastAPI endpoints
│   └── db/
│       ├── __init__.py
│       └── history.py         # SQLite conversation history
├── tests/
│   ├── __init__.py
│   ├── test_chunker.py
│   ├── test_vector_store.py
│   ├── test_router.py
│   └── test_generator.py
├── data/
│   └── pdfs/                  # Place your music PDF books here
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/music-knowledge-copilot.git
cd music-knowledge-copilot
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Start Neo4j

```bash
docker-compose up -d neo4j
```

### 4. Ingest PDF documents

```bash
python -m src.ingestion.pdf_loader --input data/pdfs/
```

### 5. Run the API

```bash
uvicorn src.api.main:app --reload
```

## Example Questions

- "What are the key characteristics of Baroque music?"
- "How did jazz influence rock and roll?"
- "Recommend me pieces similar to Debussy's Clair de Lune and explain why"
- "What is the relationship between Bach and the development of counterpoint?"

## License

MIT
