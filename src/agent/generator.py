"""Response generation with citations and graph evidence."""

import google.generativeai as genai

from src.config import settings
from src.retrieval.hybrid import RetrievalResult


def generate_response(query: str, retrieval_result: RetrievalResult) -> dict:
    """Generate a response with citations from retrieval results.

    Args:
        query: User's original question.
        retrieval_result: Combined vector and graph retrieval results.

    Returns:
        Dict with 'answer', 'citations', and 'graph_evidence'.
    """
    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel(settings.llm_model)

    # Build context from vector results
    vector_context = ""
    citations = []
    for i, result in enumerate(retrieval_result.vector_results):
        chunk = result["chunk"]
        vector_context += f"\n[Source {i + 1}] (from {chunk.source}, page {chunk.page_number}):\n{chunk.text}\n"
        citations.append({
            "index": i + 1,
            "source": chunk.source,
            "page": chunk.page_number,
            "chunk_id": chunk.chunk_id,
            "score": result["score"],
        })

    # Build context from graph results
    graph_context = ""
    graph_evidence = []
    for result in retrieval_result.graph_results:
        if result["type"] == "composer_info":
            graph_context += f"\n[Graph] Composer: {result['composer']}\n"
            if result["works"]:
                works_str = ", ".join(f"{w['title']} ({w['year']})" for w in result["works"])
                graph_context += f"  Works: {works_str}\n"
            if result["influences"]:
                if result["influences"]["influenced_by"]:
                    graph_context += f"  Influenced by: {', '.join(result['influences']['influenced_by'])}\n"
                if result["influences"]["influenced"]:
                    graph_context += f"  Influenced: {', '.join(result['influences']['influenced'])}\n"
            graph_evidence.append(result)

        elif result["type"] == "genre_info":
            graph_context += f"\n[Graph] Genre: {result['genre']}\n"
            if result["composers"]:
                composers_str = ", ".join(c["name"] for c in result["composers"])
                graph_context += f"  Composers: {composers_str}\n"
            graph_evidence.append(result)

    # Generate response
    prompt = f"""You are a knowledgeable music assistant. Answer the user's question based on the provided context.

IMPORTANT:
- Base your answer on the provided context
- When using information from a source, cite it as [Source N]
- When using graph data, mention it as [Graph]
- If the context doesn't contain enough information, say so
- Be accurate and informative

Context from documents:
{vector_context if vector_context else "No document context available."}

Context from knowledge graph:
{graph_context if graph_context else "No graph context available."}

User question: {query}

Provide a well-structured answer with citations:"""

    response = model.generate_content(prompt)

    return {
        "answer": response.text,
        "citations": citations,
        "graph_evidence": graph_evidence,
        "query_type": retrieval_result.query_type,
    }
