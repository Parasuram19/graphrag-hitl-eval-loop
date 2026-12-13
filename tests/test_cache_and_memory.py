from unittest.mock import MagicMock

from app.config import Settings
from app.repositories.neo4j_repository import Neo4jRepository
from app.schemas.memory import UserMemoryRequest
from app.services.agent_service import AgentService
from app.services.cache_service import SemanticCacheService
from app.services.embedding_service import EmbeddingService
from app.services.memory_service import UserMemoryService


def test_semantic_cache_enforces_strict_acl_isolation():
    settings = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9)
    embedding_service = EmbeddingService(settings)
    cache = SemanticCacheService(embedding_service=embedding_service, settings=settings)

    hr_response = {
        "interaction_id": "int-hr",
        "query": "What is the senior salary?",
        "answer": "$120,000 - $160,000",
        "citations": ["Employee Compensation Policy"],
        "error": None,
    }
    cache.set(query="What is the senior salary?", response=hr_response, user_roles=["HR"])

    # Same role hits cache
    hit = cache.get(query="What is the senior salary?", user_roles=["HR"])
    assert hit is not None
    assert hit["cached"] is True

    # Unauthorized role MUST NOT get HR's cached response
    miss = cache.get(query="What is the senior salary?", user_roles=["Engineering"])
    assert miss is None


def test_agent_service_loads_user_memory_and_uses_cache():
    settings = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.95)
    embedding_service = EmbeddingService(settings)
    cache = SemanticCacheService(embedding_service=embedding_service, settings=settings)

    mock_repo = MagicMock()
    mock_repo.get_user_memory.return_value = {
        "user_id": "u-1",
        "response_style": "concise",
        "tone": "executive",
        "preferred_format": "bullet_points",
        "custom_instructions": "Keep under 3 bullets",
    }
    memory_service = UserMemoryService(repository=mock_repo)

    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "query": "Who owns Data Retention Policy?",
        "generated_answer": "- Security Team owns it [Data Retention Policy].",
        "confidence": 0.95,
        "reasoning": "Matched policy chunk.",
        "citations": ["Data Retention Policy"],
        "graph_evidence": [],
        "retrieved_results": [{"chunk_id": "c1"}],
        "vector_hits": 1,
        "graph_hits": 1,
        "error": None,
    }

    service = AgentService(agent=mock_agent, cache_service=cache, memory_service=memory_service)

    first = service.run_query(query="Who owns Data Retention Policy?", user_id="u-1", user_roles=["Engineering"])
    assert first["cached"] is False
    invoked_state = mock_agent.invoke.call_args[0][0]
    assert invoked_state["user_preferences"]["response_style"] == "concise"

    second = service.run_query(query="Who owns Data Retention Policy?", user_id="u-1", user_roles=["Engineering"])
    assert second["cached"] is True
    assert mock_agent.invoke.call_count == 1


def test_acl_cypher_uses_strict_match_not_optional_match():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    repo = Neo4jRepository(
        driver=mock_driver,
        database="neo4j",
        vector_index_name="chunk_embedding",
        embedding_dimension=384,
    )
    repo.vector_search(embedding=[0.1] * 384, limit=5, user_roles=["Engineering"])
    vec_cypher = mock_session.run.call_args[0][0]
    assert "MATCH (d:Document" in vec_cypher
    assert "OPTIONAL MATCH (d:Document" not in vec_cypher

    repo.graph_search(terms=["salary"], limit=5, user_roles=["Engineering"])
    graph_cypher = mock_session.run.call_args[0][0]
    assert "MATCH (d:Document" in graph_cypher
    assert "OPTIONAL MATCH (d:Document" not in graph_cypher
