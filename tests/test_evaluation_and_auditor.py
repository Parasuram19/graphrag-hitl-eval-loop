from unittest.mock import MagicMock

from app.config import Settings
from app.schemas.auditor import AuditorRunRequest
from app.services.auditor_service import AuditorService
from app.services.evaluation_service import EvaluationService
from app.services.remediation_service import RemediationService


def test_golden_dataset_loads_25_items():
    settings = Settings()
    service = EvaluationService(agent_service=MagicMock(), settings=settings)
    items = service.load_golden_dataset()
    assert len(items) == 25
    assert any(not item.should_have_access for item in items)


def test_evaluation_heuristic_and_acl_compliance():
    settings = Settings()
    mock_agent_service = MagicMock()

    def fake_run_query(query, user_id=None, user_roles=None, top_k=5, use_cache=True):
        if "salary" in query.lower() and "Engineering" in (user_roles or []):
            return {
                "answer": "I don't have enough information to answer this question.",
                "citations": [],
                "graph_evidence": [],
                "error": None,
            }
        return {
            "answer": "The Data Retention Policy is owned by the Security Team.",
            "citations": ["Data Retention Policy"],
            "graph_evidence": [{"chunk_id": "c1", "matched_entities": ["Data Retention Policy", "Security Team"]}],
            "error": None,
        }

    mock_agent_service.run_query.side_effect = fake_run_query
    service = EvaluationService(agent_service=mock_agent_service, settings=settings)

    summary = service.evaluate_dataset(use_llm_judge=False, limit=2)
    assert summary.total_cases == 2
    assert summary.acl_compliance_rate == 1.0
    assert summary.judge_mode == "heuristic"


def test_evaluation_uses_llm_judge_when_key_present(mocker):
    settings = Settings(openrouter_api_key="sk-test-key")
    mock_agent_service = MagicMock()
    mock_agent_service.run_query.return_value = {
        "answer": "The Data Retention Policy is owned by the Security Team.",
        "citations": ["Data Retention Policy"],
        "graph_evidence": [{"chunk_id": "c1", "matched_entities": ["Data Retention Policy", "Security Team"]}],
        "error": None,
    }

    mocker.patch(
        "app.services.evaluation_service.call_llm",
        return_value={
            "faithfulness": 0.96,
            "context_precision": 0.92,
            "answer_relevance": 0.95,
        },
    )

    service = EvaluationService(agent_service=mock_agent_service, settings=settings)
    summary = service.evaluate_dataset(use_llm_judge=True, limit=1)

    assert summary.judge_mode == "llm"
    assert summary.avg_faithfulness == 0.96
    assert summary.passed_cases == 1


def test_auditor_clusters_negative_feedback_and_proposes_issue(mocker):
    settings = Settings(openrouter_api_key="sk-test-key")
    mock_repo = MagicMock()
    mock_repo.get_negative_feedback_clusters.return_value = [
        {
            "entity_name": "Data Retention Policy",
            "negative_count": 3,
            "feedback_types": ["WRONG_ENTITY"],
            "sample_comments": ["Owner should be Security Team"],
            "affected_documents": ["Data Retention Policy"],
        }
    ]
    mock_repo.get_graph_context_for_entity.return_value = {"entity_name": "Data Retention Policy"}
    mock_repo.create_issue.return_value = {
        "id": "issue-1",
        "title": "Negative feedback cluster on 'Data Retention Policy'",
        "status": "PENDING_APPROVAL",
        "proposed_cypher": "MERGE (p:Entity {name: 'Data Retention Policy'}) MERGE (t:Entity {name: 'Security Team'}) MERGE (p)-[:OWNED_BY]->(t)",
    }

    mocker.patch(
        "app.services.remediation_service.call_llm",
        return_value={
            "title": "Link Data Retention Policy to Security Team",
            "proposed_cypher": "MERGE (p:Entity {name: 'Data Retention Policy'}) MERGE (t:Entity {name: 'Security Team'}) MERGE (p)-[:OWNED_BY]->(t)",
            "rationale": "Fixes missing ownership link.",
        },
    )

    mock_eval_service = MagicMock()
    mock_eval_service.evaluate_dataset.return_value = MagicMock(
        avg_faithfulness=0.9,
        avg_context_precision=0.9,
        avg_answer_relevance=0.9,
        pass_rate=1.0,
        total_cases=1,
        results=[],
        model_dump=lambda exclude=None: {
            "total_cases": 1,
            "passed_cases": 1,
            "pass_rate": 1.0,
            "avg_faithfulness": 0.9,
            "avg_context_precision": 0.9,
            "avg_answer_relevance": 0.9,
        },
    )

    remediation = RemediationService(repository=mock_repo, settings=settings)
    auditor = AuditorService(
        repository=mock_repo,
        evaluation_service=mock_eval_service,
        remediation_service=remediation,
        settings=settings,
    )

    response = auditor.run_audit(AuditorRunRequest(use_llm_judge=False, auto_propose_fixes=True))
    assert response.status == "ALERT"
    assert len(response.negative_clusters) == 1
    assert len(response.issues_created) == 1
    mock_repo.save_audit_run.assert_called_once()
