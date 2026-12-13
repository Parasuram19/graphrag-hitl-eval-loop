import uuid
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from app.config import Settings
from app.llm_client import call_llm
from app.schemas.remediation import ProposeIssueRequest, ReviewIssueRequest


CYPHER_PROPOSAL_SYSTEM_PROMPT = """You are a Neo4j Knowledge Graph remediation engineer.
Given an issue description, target entity, current graph context, and optional user feedback comments, propose a SAFE Cypher patch to repair the knowledge graph.

STRICT RULES:
1. Use ONLY safe operations: MATCH, MERGE, SET, CREATE.
2. NEVER use DROP, DELETE, DETACH DELETE, REMOVE, LOAD CSV, CALL dbms, or CALL apoc.
3. Entities have label `:Entity` with unique property `name`. Documents have `:Document` with `title`.
4. Return ONLY valid JSON with this structure:
{
  "title": "Short descriptive issue title",
  "proposed_cypher": "MERGE (a:Entity {name: '...'}) MERGE (b:Entity {name: '...'}) MERGE (a)-[:REL_TYPE]->(b)",
  "rationale": "Why this Cypher patch fixes the reported issue."
}"""


class RemediationService:
    def __init__(self, repository, settings: Settings, cache_service=None):
        self.repository = repository
        self.settings = settings
        self.cache_service = cache_service

    def propose_issue(
        self,
        payload: ProposeIssueRequest,
        audit_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        graph_context = (
            self.repository.get_graph_context_for_entity(payload.target_entity)
            if payload.target_entity
            else {}
        )

        proposed = self._generate_cypher_patch(payload, graph_context)
        issue_id = str(uuid.uuid4())
        title = payload.title or proposed.get("title") or f"Graph Remediation: {payload.target_entity or 'General'}"

        return self.repository.create_issue(
            issue_id=issue_id,
            title=title,
            description=payload.description,
            source_type=payload.source_type,
            severity=payload.severity,
            target_entity=payload.target_entity,
            proposed_cypher=proposed.get("proposed_cypher"),
            rationale=proposed.get("rationale"),
            audit_id=audit_id,
        )

    def _generate_cypher_patch(
        self, payload: ProposeIssueRequest, graph_context: Dict[str, Any]
    ) -> Dict[str, str]:
        if self.settings.openrouter_api_key:
            user_prompt = (
                f"Target Entity: {payload.target_entity}\n"
                f"Issue Description: {payload.description}\n"
                f"Sample Feedback Comments: {payload.sample_comments}\n"
                f"Current Graph Context: {graph_context}\n"
            )
            try:
                res = call_llm(CYPHER_PROPOSAL_SYSTEM_PROMPT, user_prompt)
                cypher = (res.get("proposed_cypher") or "").strip()
                if cypher:
                    self.repository.validate_safe_cypher(cypher)
                    return {
                        "title": res.get("title") or "",
                        "proposed_cypher": cypher,
                        "rationale": res.get("rationale") or "Proposed by LLM remediation agent.",
                    }
            except Exception:
                pass

        # Deterministic safe fallback Cypher template when offline or LLM fails
        entity = (payload.target_entity or "Unknown Entity").replace("'", "\\'")
        fallback_cypher = (
            f"MERGE (e:Entity {{name: '{entity}'}}) "
            f"SET e.needs_review = true, e.last_flagged_reason = 'AUDITOR_OR_FEEDBACK'"
        )
        return {
            "title": f"Review and enrich entity '{payload.target_entity or 'Knowledge Graph'}'",
            "proposed_cypher": fallback_cypher,
            "rationale": "Safe fallback patch flagging entity for verification (LLM unavailable or unsafe output rejected).",
        }

    def list_issues(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.repository.list_issues(status=status)

    def review_issue(self, issue_id: str, payload: ReviewIssueRequest) -> Dict[str, Any]:
        issue = self.repository.get_issue(issue_id)
        if not issue:
            raise HTTPException(status_code=404, detail=f"Issue '{issue_id}' not found.")

        if not payload.approve:
            updated = self.repository.update_issue_status(
                issue_id=issue_id,
                status="REJECTED",
                reviewer_id=payload.reviewer_id,
                review_note=payload.review_note or "Rejected by admin.",
            )
            return updated

        cypher_to_run = (payload.cypher_override or issue.get("proposed_cypher") or "").strip()
        if not payload.execute:
            updated = self.repository.update_issue_status(
                issue_id=issue_id,
                status="APPROVED",
                reviewer_id=payload.reviewer_id,
                review_note=payload.review_note or "Approved without execution.",
                proposed_cypher=cypher_to_run or None,
            )
            return updated

        try:
            counters = self.repository.execute_approved_cypher(cypher_to_run)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Cypher execution failed: {e}")

        if self.cache_service is not None:
            self.cache_service.invalidate()

        updated = self.repository.update_issue_status(
            issue_id=issue_id,
            status="APPLIED",
            reviewer_id=payload.reviewer_id,
            review_note=payload.review_note or "Approved and applied.",
            proposed_cypher=cypher_to_run,
            execution_result=str(counters),
        )
        return updated
