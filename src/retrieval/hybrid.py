"""Hybrid retrieval combining vector search and knowledge graph."""

import json
from dataclasses import dataclass

import google.generativeai as genai

from src.config import settings
from src.retrieval.graph_store import GraphStore
from src.retrieval.vector_store import VectorStore


@dataclass
class RetrievalResult:
    """Combined retrieval result from vector and graph sources."""

    vector_results: list[dict]
    graph_results: list[dict]
    query_type: str  # "rag_only", "graph_rag", "graph_only"


class HybridRetriever:
    """Combines FAISS vector search with Neo4j graph queries."""

    def __init__(self, vector_store: VectorStore, graph_store: GraphStore):
        self.vector_store = vector_store
        self.graph_store = graph_store

    def retrieve(self, query: str, query_type: str = "graph_rag", top_k: int = 5) -> RetrievalResult:
        """Retrieve relevant context using the specified strategy.

        Args:
            query: User query.
            query_type: One of "rag_only", "graph_rag", "graph_only".
            top_k: Number of vector results.

        Returns:
            RetrievalResult with both vector and graph results.
        """
        vector_results = []
        graph_results = []

        if query_type in ("rag_only", "graph_rag"):
            vector_results = self.vector_store.search(query, top_k=top_k)

        if query_type in ("graph_only", "graph_rag"):
            graph_results = self._query_graph(query)

        return RetrievalResult(
            vector_results=vector_results,
            graph_results=graph_results,
            query_type=query_type,
        )

    def _query_graph(self, query: str) -> list[dict]:
        """Use LLM to extract entities from query, then search the graph.

        Args:
            query: User's question.

        Returns:
            List of graph query results.
        """
        entities = self._extract_entities(query)
        results = []

        # Query graph for each extracted composer
        for composer in entities.get("composers", []):
            works = self.graph_store.query_composer_works(composer)
            influences = self.graph_store.query_influences(composer)
            if works or influences["influenced_by"] or influences["influenced"]:
                results.append({
                    "type": "composer_info",
                    "composer": composer,
                    "works": works,
                    "influences": influences,
                })

        # Query graph for each extracted genre
        for genre in entities.get("genres", []):
            composers = self.graph_store.query_genre_composers(genre)
            if composers:
                results.append({
                    "type": "genre_info",
                    "genre": genre,
                    "composers": composers,
                })

        # Query graph for each extracted work
        for work in entities.get("works", []):
            related = self.graph_store.find_related_works(work)
            if related:
                results.append({
                    "type": "work_info",
                    "work": work,
                    "related_works": related,
                })

        return results

    def _extract_entities(self, query: str) -> dict:
        """Use LLM to extract music entities from a query.

        Args:
            query: User's question.

        Returns:
            Dict with 'composers', 'genres', 'works' lists.
        """
        genai.configure(api_key=settings.google_api_key)
        model = genai.GenerativeModel(settings.llm_model)

        prompt = f"""Extract music entities from this query. Return ONLY a JSON object with these keys:
- "composers": list of full composer names mentioned or implied
- "genres": list of music genres mentioned
- "works": list of musical work titles mentioned

Use full names (e.g. "Johann Sebastian Bach" not "Bach").
If nothing is found for a category, use an empty list.

Query: {query}

JSON:"""

        response = model.generate_content(prompt)
        response_text = response.text.strip()

        # Clean up markdown formatting
        if response_text.startswith("```"):
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            response_text = response_text.strip()

        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            return {"composers": [], "genres": [], "works": []}
