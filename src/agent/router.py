"""LangGraph-based query router for hybrid retrieval."""

from dataclasses import dataclass
from typing import Literal

import google.generativeai as genai

from src.config import settings


@dataclass
class RouterDecision:
    """Router's decision on how to handle a query."""

    query_type: Literal["rag_only", "graph_rag", "graph_only"]
    reasoning: str


def classify_query(query: str) -> RouterDecision:
    """Use LLM to classify the query and decide retrieval strategy.

    Args:
        query: User's question.

    Returns:
        RouterDecision with query_type and reasoning.
    """
    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel(settings.llm_model)

    prompt = f"""You are a query classifier for a music knowledge system.
Given a user query, decide the best retrieval strategy:

1. "graph_rag" - Query involves specific entities (composers, genres, works) AND needs detailed context.
   Examples: "How did Bach influence Mozart's compositions?"
   
2. "graph_only" - Query is about relationships between known entities.
   Examples: "What did Beethoven compose?", "Who influenced Debussy?"
   
3. "rag_only" - Query is about general concepts, history, or theory without specific entity relationships.
   Examples: "What are the characteristics of sonata form?", "Explain the history of opera"

Respond with ONLY a JSON object:
{{"query_type": "graph_rag" | "graph_only" | "rag_only", "reasoning": "brief explanation"}}

User query: {query}
"""

    response = model.generate_content(prompt)
    response_text = response.text.strip()

    # Parse the JSON response
    import json

    # Clean up potential markdown formatting
    if response_text.startswith("```"):
        response_text = response_text.split("```")[1]
        if response_text.startswith("json"):
            response_text = response_text[4:]
        response_text = response_text.strip()

    try:
        parsed = json.loads(response_text)
        return RouterDecision(
            query_type=parsed.get("query_type", "rag_only"),
            reasoning=parsed.get("reasoning", ""),
        )
    except json.JSONDecodeError:
        # Fallback to rag_only if parsing fails
        return RouterDecision(
            query_type="rag_only",
            reasoning="Failed to parse router response, defaulting to RAG",
        )
