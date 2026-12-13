import pytest
from fastapi import HTTPException
from unittest.mock import MagicMock

from app.config import Settings
from app.repositories.neo4j_repository import Neo4jRepository
from app.schemas.remediation import ReviewIssueRequest
from app.services.remediation_service import RemediationService


@pytest.mark.parametrize(
    "unsafe_cypher",
    [
        "MATCH (n) DETACH DELETE n",
        "DROP INDEX chunk_embedding_384",
        "MATCH (e:Entity) DELETE e",
        "CALL dbms.security.listUsers()",
    ],
)
def test_validate_safe_cypher_blocks_destructive_queries(unsafe_cypher):
    with pytest.raises(ValueError):
        Neo4jRepository.validate_safe_cypher(unsafe_cypher)


def test_validate_safe_cypher_allows_merge_and_set():
    Neo4jRepository.validate_safe_cypher(
        "MERGE (a:Entity {name: 'Data Retention Policy'}) "
        "MERGE (b:Entity {name: 'Security Team'}) "
        "MERGE (a)-[:OWNED_BY]->(b)"
    )


def test_review_issue_raises_404_when_missing():
    mock_repo = MagicMock()
    mock_repo.get_issue.return_value = None
    service = RemediationService(repository=mock_repo, settings=Settings())

    with pytest.raises(HTTPException) as exc:
        service.review_issue("missing-id", ReviewIssueRequest(approve=True))
    assert exc.value.status_code == 404


def test_review_issue_approve_and_execute_invalidates_cache():
    mock_repo = MagicMock()
    mock_repo.get_issue.return_value = {
        "id": "issue-1",
        "proposed_cypher": "MERGE (e:Entity {name: 'Security Team'})",
    }
    mock_repo.execute_approved_cypher.return_value = {"nodes_created": 1}
    mock_repo.update_issue_status.return_value = {
        "id": "issue-1",
        "title": "Fix entity",
        "description": "desc",
        "source_type": "FEEDBACK_CLUSTER",
        "severity": "HIGH",
        "status": "APPLIED",
    }
    mock_cache = MagicMock()

    service = RemediationService(repository=mock_repo, settings=Settings(), cache_service=mock_cache)
    res = service.review_issue("issue-1", ReviewIssueRequest(approve=True, execute=True))

    assert res["status"] == "APPLIED"
    mock_repo.execute_approved_cypher.assert_called_once()
    mock_cache.invalidate.assert_called_once()
