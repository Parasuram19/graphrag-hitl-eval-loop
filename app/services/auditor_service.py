import uuid
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.schemas.auditor import AuditorRunRequest, AuditorRunResponse, FeedbackCluster
from app.schemas.remediation import ProposeIssueRequest


class AuditorService:
    def __init__(
        self,
        repository,
        evaluation_service,
        remediation_service,
        settings: Settings,
    ):
        self.repository = repository
        self.evaluation_service = evaluation_service
        self.remediation_service = remediation_service
        self.settings = settings

    def get_feedback_clusters(self, min_count: Optional[int] = None) -> List[FeedbackCluster]:
        threshold = min_count if min_count is not None else self.settings.auditor_negative_feedback_threshold
        rows = self.repository.get_negative_feedback_clusters(min_count=threshold)
        return [FeedbackCluster(**row) for row in rows]

    def run_audit(self, request: AuditorRunRequest) -> AuditorRunResponse:
        audit_id = str(uuid.uuid4())

        eval_summary = self.evaluation_service.evaluate_dataset(
            dataset_path=request.dataset_path,
            use_llm_judge=request.use_llm_judge,
            limit=request.limit,
        )

        clusters = self.get_feedback_clusters()
        issues_created: List[Dict[str, Any]] = []

        metrics_breached = (
            eval_summary.avg_faithfulness < self.settings.auditor_min_faithfulness
            or eval_summary.avg_context_precision < self.settings.auditor_min_context_precision
            or eval_summary.avg_answer_relevance < self.settings.auditor_min_answer_relevance
        )

        status = "ALERT" if (metrics_breached or clusters) else "HEALTHY"

        self.repository.save_audit_run(
            audit_id=audit_id,
            avg_faithfulness=eval_summary.avg_faithfulness,
            avg_context_precision=eval_summary.avg_context_precision,
            avg_answer_relevance=eval_summary.avg_answer_relevance,
            pass_rate=eval_summary.pass_rate,
            total_cases=eval_summary.total_cases,
            status=status,
        )

        if request.auto_propose_fixes:
            # 1. Generate issues from clustered negative feedback
            for cluster in clusters:
                issue = self.remediation_service.propose_issue(
                    ProposeIssueRequest(
                        target_entity=cluster.entity_name,
                        title=f"Negative feedback cluster on '{cluster.entity_name}' ({cluster.negative_count} reports)",
                        description=(
                            f"Entity '{cluster.entity_name}' received {cluster.negative_count} negative feedback reports "
                            f"with types {cluster.feedback_types} across documents {cluster.affected_documents}."
                        ),
                        source_type="FEEDBACK_CLUSTER",
                        severity="HIGH" if cluster.negative_count >= 3 else "MEDIUM",
                        sample_comments=cluster.sample_comments,
                    ),
                    audit_id=audit_id,
                )
                issues_created.append(issue)

            # 2. Generate issues for failed evaluation items if metrics breached
            if metrics_breached:
                failed_items = [r for r in eval_summary.results if not r.passed]
                for failed in failed_items[:3]:
                    target_entity = failed.matched_entities[0] if failed.matched_entities else None
                    issue = self.remediation_service.propose_issue(
                        ProposeIssueRequest(
                            target_entity=target_entity,
                            title=f"Evaluation regression on {failed.id}",
                            description=(
                                f"Query '{failed.query}' scored below threshold "
                                f"(faithfulness={failed.faithfulness}, context_precision={failed.context_precision}, "
                                f"answer_relevance={failed.answer_relevance}, acl_compliant={failed.acl_compliant})."
                            ),
                            source_type="EVAL_METRIC_DROP",
                            severity="HIGH" if not failed.acl_compliant else "MEDIUM",
                        ),
                        audit_id=audit_id,
                    )
                    issues_created.append(issue)

        summary_dict = eval_summary.model_dump(exclude={"results"})

        return AuditorRunResponse(
            audit_id=audit_id,
            evaluation_summary=summary_dict,
            negative_clusters=clusters,
            issues_created=issues_created,
            status=status,
        )
