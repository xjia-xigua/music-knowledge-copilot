"""Day 4 test script - Run this to verify the full pipeline works."""

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import initialize_embeddings, generate_embeddings_batch
from src.retrieval.vector_store import VectorStore
from src.retrieval.graph_store import GraphStore
from src.retrieval.hybrid import HybridRetriever
from src.agent.pipeline import init_pipeline, ask


def main():
    print("=== Setting up ===")

    # Initialize embeddings
    initialize_embeddings()

    # Load vector store
    store = VectorStore(dimension=3072)
    try:
        store.load("data/faiss_index")
        print(f"Loaded {len(store.chunks)} chunks from FAISS")
    except FileNotFoundError:
        print("No FAISS index found, creating from PDF...")
        doc = load_pdf("data/pdfs/Notes for Flutists A Guide to the Repertoire.pdf")
        chunks = chunk_document(doc)
        test_chunks = chunks[:50]
        texts = [c.text for c in test_chunks]
        embeddings = generate_embeddings_batch(texts)
        store.add_chunks(test_chunks, embeddings)
        store.save("data/faiss_index")
        print(f"Created index with {len(test_chunks)} chunks")

    # Initialize graph store
    graph = GraphStore()
    print("Connected to Neo4j")

    # Initialize pipeline
    retriever = HybridRetriever(store, graph)
    init_pipeline(retriever)
    print("Pipeline ready!\n")

    # Test three different query types
    test_queries = [
        "What are the characteristics of baroque flute music?",     # Should route to rag_only
        "What did Bach compose?",                                     # Should route to graph_only
        "How did Bach influence classical music development?",        # Should route to graph_rag
    ]

    for query in test_queries:
        print(f"{'=' * 60}")
        print(f"Q: {query}")
        print(f"{'=' * 60}")

        result = ask(query)

        print(f"Route: {result['query_type']} ({result['routing_reasoning']})")
        print(f"Citations: {len(result['citations'])}")
        print(f"Graph evidence: {len(result['graph_evidence'])}")
        print(f"\nAnswer:\n{result['answer'][:500]}...")
        print()


if __name__ == "__main__":
    main()
