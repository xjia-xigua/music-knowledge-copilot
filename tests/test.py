from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import initialize_embeddings, generate_embeddings_batch
from src.retrieval.vector_store import VectorStore
from src.retrieval.hybrid import RetrievalResult
from src.agent.generator import generate_response

# 加载数据
doc = load_pdf("data/pdfs/Notes for Flutists A Guide to the Repertoire.pdf")
chunks = chunk_document(doc)
initialize_embeddings()

# Embedding + FAISS
test_chunks = chunks[:50]
texts = [c.text for c in test_chunks]
embeddings = generate_embeddings_batch(texts)
store = VectorStore(dimension=3072)
store.add_chunks(test_chunks, embeddings)

# 搜索 + 生成回答
retrieval_result = RetrievalResult(
    vector_results=store.search("can you introduce Bach?", top_k=3),
    graph_results=[],
    query_type="rag_only",
)

response = generate_response("can you introduce Bach?", retrieval_result)
print(response["answer"])
