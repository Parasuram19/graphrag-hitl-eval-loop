import uuid
from typing import Any, Dict, Optional

from langgraph.graph.state import CompiledStateGraph
from app.agents.graphrag_agent import GraphRAGState


class AgentService:
    def __init__(self, agent: CompiledStateGraph, cache_service=None, memory_service=None):
        self.agent = agent
        self.cache_service = cache_service
        self.memory_service = memory_service

    def run_query(
        self,
        query: str,
        user_id: Optional[str] = None,
        user_roles: Optional[list[str]] = None,
        top_k: int = 5,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        roles = user_roles or []
        user_preferences: Optional[Dict[str, Any]] = None

        if self.memory_service is not None and user_id:
            try:
                mem = self.memory_service.get_memory(user_id)
                user_preferences = mem.model_dump() if hasattr(mem, "model_dump") else dict(mem)
            except Exception:
                user_preferences = None

        if use_cache and self.cache_service is not None:
            cached = self.cache_service.get(
                query=query,
                user_roles=roles,
                user_preferences=user_preferences,
            )
            if cached is not None:
                return cached

        interaction_id = str(uuid.uuid4())

        initial_state: GraphRAGState = {
            "interaction_id": interaction_id,
            "query": query,
            "user_id": user_id,
            "user_roles": roles,
            "top_k": top_k,
            "user_preferences": user_preferences,
            "retrieved_results": [],
            "graph_evidence": [],
            "citations": [],
            "vector_hits": 0,
            "graph_hits": 0,
            "terms": [],
            "generated_answer": "",
            "confidence": 0.0,
            "reasoning": "",
            "error": None,
        }

        final_state = self.agent.invoke(initial_state)

        response = {
            "interaction_id": interaction_id,  # Always return the one we generated
            "query": final_state.get("query"),
            "answer": final_state.get("generated_answer"),
            "confidence": final_state.get("confidence"),
            "reasoning": final_state.get("reasoning"),
            "citations": final_state.get("citations", []),
            "graph_evidence": final_state.get("graph_evidence", []),
            "retrieval_stats": {
                "vector_hits": final_state.get("vector_hits", 0),
                "graph_hits": final_state.get("graph_hits", 0),
                "fused_results": len(final_state.get("retrieved_results", [])),
            },
            "cached": False,
            "error": final_state.get("error"),
        }

        if use_cache and self.cache_service is not None:
            self.cache_service.set(
                query=query,
                response=response,
                user_roles=roles,
                user_preferences=user_preferences,
            )

        return response