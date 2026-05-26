"""Tests for query router (offline tests without API calls)."""

from src.agent.router import RouterDecision


class TestRouterDecision:
    def test_router_decision_creation(self):
        decision = RouterDecision(query_type="rag_only", reasoning="General question")

        assert decision.query_type == "rag_only"
        assert decision.reasoning == "General question"

    def test_valid_query_types(self):
        valid_types = ["rag_only", "graph_rag", "graph_only"]

        for qt in valid_types:
            decision = RouterDecision(query_type=qt, reasoning="test")
            assert decision.query_type == qt
