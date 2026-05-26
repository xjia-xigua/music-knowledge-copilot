"""LangGraph pipeline orchestrating the full RAG + Knowledge Graph flow."""

from typing import Any

# Any 表示：这个变量/参数/返回值可以是任何类型。
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

from src.agent.generator import generate_response
from src.agent.router import classify_query
from src.retrieval.hybrid import HybridRetriever


class PipelineState(TypedDict):
    """State passed between nodes in the pipeline."""

    query: str
    query_type: str
    routing_reasoning: str
    retrieval_result: Any  # RetrievalResult object
    response: dict


def route_query(state: PipelineState) -> PipelineState:
    """Node 1: Classify the query to decide retrieval strategy."""
    decision = classify_query(state["query"])
    return {
        **state,
        "query_type": decision.query_type,
        "routing_reasoning": decision.reasoning,
    }


def retrieve_rag_only(state: PipelineState) -> PipelineState:
    """Node 2a: Retrieve from vector store only."""
    retriever = _get_retriever()
    result = retriever.retrieve(
        query=state["query"],
        query_type="rag_only",
        top_k=5,
    )
    return {**state, "retrieval_result": result}


def retrieve_graph_only(state: PipelineState) -> PipelineState:
    """Node 2b: Retrieve from knowledge graph only."""
    retriever = _get_retriever()
    result = retriever.retrieve(
        query=state["query"],
        query_type="graph_only",
        top_k=5,
    )
    return {**state, "retrieval_result": result}


def retrieve_graph_rag(state: PipelineState) -> PipelineState:
    """Node 2c: Retrieve from both graph and vector store."""
    retriever = _get_retriever()
    result = retriever.retrieve(
        query=state["query"],
        query_type="graph_rag",
        top_k=5,
    )
    return {**state, "retrieval_result": result}


def generate(state: PipelineState) -> PipelineState:
    """Node 3: Generate response with citations."""
    response = generate_response(state["query"], state["retrieval_result"])
    return {**state, "response": response}


def route_decision(state: PipelineState) -> str:
    """Conditional edge: decide which retrieval node to go to."""
    query_type = state["query_type"]
    if query_type == "graph_only":
        return "retrieve_graph_only"
    elif query_type == "graph_rag":
        return "retrieve_graph_rag"
    else:
        return "retrieve_rag_only"


# --- Global retriever (initialized once) ---

_retriever: HybridRetriever | None = None


def init_pipeline(retriever: HybridRetriever):
    """Initialize the pipeline with a HybridRetriever instance.

    Must be called before running the pipeline.

    Args:
        retriever: Configured HybridRetriever with vector store and graph store.
    """
    global _retriever
    _retriever = retriever


def _get_retriever() -> HybridRetriever:
    """Get the global retriever instance."""
    if _retriever is None:
        raise RuntimeError("Pipeline not initialized. Call init_pipeline() first.")
    return _retriever


# --- Build the graph ---


def build_pipeline():
    """Build and compile the LangGraph pipeline.

    Returns:
        Compiled LangGraph application.
    """
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("route", route_query)
    graph.add_node("retrieve_rag_only", retrieve_rag_only)
    graph.add_node("retrieve_graph_only", retrieve_graph_only)
    graph.add_node("retrieve_graph_rag", retrieve_graph_rag)
    graph.add_node("generate", generate)

    # Set entry point
    graph.set_entry_point("route")

    # Conditional routing based on query type
    graph.add_conditional_edges(
        "route",
        route_decision,
        {
            "retrieve_rag_only": "retrieve_rag_only",
            "retrieve_graph_only": "retrieve_graph_only",
            "retrieve_graph_rag": "retrieve_graph_rag",
        },
    )

    # All retrieval nodes lead to generate
    graph.add_edge("retrieve_rag_only", "generate")
    graph.add_edge("retrieve_graph_only", "generate")
    graph.add_edge("retrieve_graph_rag", "generate")

    # Generate leads to end
    graph.add_edge("generate", END)

    return graph.compile()


# --- Convenience function ---


def ask(query: str) -> dict:
    """Run the full pipeline for a single query.

    Args:
        query: User's question.

    Returns:
        Dict with 'answer', 'query_type', 'routing_reasoning',
        'citations', and 'graph_evidence'.
    """
    pipeline = build_pipeline()

    initial_state: PipelineState = {
        "query": query,
        "query_type": "",
        "routing_reasoning": "",
        "retrieval_result": None,
        "response": {},
    }

    final_state = pipeline.invoke(initial_state)

    return {
        "answer": final_state["response"].get("answer", ""),
        "query_type": final_state["query_type"],
        "routing_reasoning": final_state["routing_reasoning"],
        "citations": final_state["response"].get("citations", []),
        "graph_evidence": final_state["response"].get("graph_evidence", []),
    }
