"""Music recommendation engine using graph + RAG."""

import google.generativeai as genai

from src.config import settings
from src.retrieval.graph_store import GraphStore
from src.retrieval.vector_store import VectorStore


def recommend(
    query: str,
    graph_store: GraphStore,
    vector_store: VectorStore,
    top_k: int = 5,
) -> dict:
    """Generate music recommendations with graph evidence and RAG citations.

    Args:
        query: User's recommendation request.
        graph_store: Neo4j graph store.
        vector_store: FAISS vector store.
        top_k: Number of recommendations.

    Returns:
        Dict with 'recommendations' list and 'reasoning'.
    """
    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel(settings.llm_model)

    # Step 1: Get vector context for the query
    vector_results = vector_store.search(query, top_k=3)
    vector_context = ""
    for i, result in enumerate(vector_results):
        chunk = result["chunk"]
        vector_context += f"[Source {i + 1}] ({chunk.source}, p.{chunk.page_number}): {chunk.text}\n\n"

    # Step 2: Use LLM to extract the reference work/composer from the query
    extract_prompt = f"""From this music recommendation request, extract the composer name or work title being referenced.
Respond with ONLY a JSON object: {{"composer": "name or null", "work": "title or null"}}

Request: {query}"""

    extract_response = model.generate_content(extract_prompt)

    import json

    try:
        text = extract_response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1].replace("json", "").strip()
        extracted = json.loads(text)
    except (json.JSONDecodeError, IndexError):
        extracted = {"composer": None, "work": None}

    # Step 3: Get graph-based recommendations
    graph_recommendations = []

    if extracted.get("work"):
        related = graph_store.find_related_works(extracted["work"])
        graph_recommendations.extend(related)

    if extracted.get("composer"):
        influences = graph_store.query_influences(extracted["composer"])
        for influenced_composer in influences.get("influenced", []):
            works = graph_store.query_composer_works(influenced_composer)
            for work in works:
                graph_recommendations.append({
                    "title": work["title"],
                    "composer": influenced_composer,
                    "reason": f"influenced_by_{extracted['composer']}",
                })

    # Step 4: Generate final recommendations with reasoning
    graph_context = ""
    if graph_recommendations:
        graph_context = "Graph-based related works:\n"
        for rec in graph_recommendations[:10]:
            graph_context += f"- {rec['title']} by {rec.get('composer', 'unknown')} (reason: {rec['reason']})\n"

    recommend_prompt = f"""You are a music recommendation expert. Based on the user's request and the provided context, 
recommend {top_k} musical works or pieces.

For each recommendation provide:
1. The work title and composer
2. Why it's recommended (based on graph relationships and/or document context)
3. What the listener might enjoy about it

User request: {query}

Document context:
{vector_context if vector_context else "No document context available."}

Knowledge graph context:
{graph_context if graph_context else "No graph recommendations available."}

Provide thoughtful recommendations with clear reasoning:"""

    response = model.generate_content(recommend_prompt)

    return {
        "recommendations": response.text,
        "graph_evidence": graph_recommendations[:top_k],
        "extracted_entities": extracted,
    }
