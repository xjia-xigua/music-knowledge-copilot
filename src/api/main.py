"""FastAPI application for Music Knowledge Copilot."""

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from src.agent.generator import generate_response
from src.agent.recommender import recommend
from src.agent.router import classify_query
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import generate_embeddings_batch, initialize_embeddings
from src.ingestion.pdf_loader import load_pdf
from src.retrieval.graph_store import GraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import VectorStore

app = FastAPI(
    title="Music Knowledge Copilot",
    description="AI-powered music knowledge assistant with RAG + Knowledge Graph",
    version="0.1.0",
)

# Global state
vector_store = VectorStore()
graph_store = None
hybrid_retriever = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    query_type: str
    citations: list[dict]
    graph_evidence: list[dict]


class RecommendRequest(BaseModel):
    query: str
    top_k: int = 5


@app.on_event("startup")
async def startup():
    """Initialize services on startup."""
    global graph_store, hybrid_retriever

    initialize_embeddings()

    graph_store = GraphStore()
    hybrid_retriever = HybridRetriever(vector_store, graph_store)

    # Try to load existing FAISS index
    try:
        vector_store.load("data/faiss_index")
    except FileNotFoundError:
        pass  # No index yet, will be created on first ingest


@app.on_event("shutdown")
async def shutdown():
    """Clean up on shutdown."""
    if graph_store:
        graph_store.close()


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "chunks_indexed": len(vector_store.chunks),
    }


@app.post("/ingest")
async def ingest_pdf(file: UploadFile):
    """Ingest a PDF document into the knowledge base."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save uploaded file temporarily
    temp_path = f"data/pdfs/{file.filename}"
    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # Load and chunk
    document = load_pdf(temp_path)
    chunks = chunk_document(document)

    # Generate embeddings
    texts = [c.text for c in chunks]
    embeddings = generate_embeddings_batch(texts)

    # Add to vector store
    vector_store.add_chunks(chunks, embeddings)
    vector_store.save("data/faiss_index")

    return {
        "message": f"Ingested {file.filename}",
        "chunks_created": len(chunks),
        "total_chunks": len(vector_store.chunks),
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Ask a question about music."""
    if not vector_store.chunks:
        raise HTTPException(status_code=400, detail="No documents ingested yet. Use /ingest first.")

    # Route the query
    decision = classify_query(request.question)

    # Retrieve context
    retrieval_result = hybrid_retriever.retrieve(
        query=request.question,
        query_type=decision.query_type,
        top_k=request.top_k,
    )

    # Generate response
    response = generate_response(request.question, retrieval_result)

    return QueryResponse(
        answer=response["answer"],
        query_type=response["query_type"],
        citations=response["citations"],
        graph_evidence=response["graph_evidence"],
    )


@app.post("/recommend")
async def recommend_music(request: RecommendRequest):
    """Get music recommendations."""
    result = recommend(
        query=request.query,
        graph_store=graph_store,
        vector_store=vector_store,
        top_k=request.top_k,
    )
    return result


@app.post("/graph/seed")
async def seed_graph():
    """Seed the knowledge graph with example data."""
    graph_store.seed_example_data()
    return {"message": "Graph seeded with example data"}
