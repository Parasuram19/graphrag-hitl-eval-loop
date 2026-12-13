from typing import List, Optional

from fastapi import APIRouter, Depends

from app.dependencies import get_remediation_service, get_semantic_cache_service
from app.schemas.remediation import IssueResponse, ProposeIssueRequest, ReviewIssueRequest
from app.services.cache_service import SemanticCacheService
from app.services.remediation_service import RemediationService


router = APIRouter(prefix="/api/v1/admin", tags=["Admin Remediation"])


@router.get("/issues", response_model=List[IssueResponse])
def list_issues(
    status: Optional[str] = None,
    service: RemediationService = Depends(get_remediation_service),
):
    """List self-healing issues awaiting human review or already processed."""
    return service.list_issues(status=status)


@router.post("/issues/propose", response_model=IssueResponse)
def propose_issue(
    payload: ProposeIssueRequest,
    service: RemediationService = Depends(get_remediation_service),
):
    """Create an (:Issue) node and auto-propose a safe Cypher remediation patch via LLM."""
    return service.propose_issue(payload)


@router.post("/issues/{issue_id}/review", response_model=IssueResponse)
def review_issue(
    issue_id: str,
    payload: ReviewIssueRequest,
    service: RemediationService = Depends(get_remediation_service),
):
    """Approve (and optionally execute) or reject a proposed Cypher remediation patch."""
    return service.review_issue(issue_id=issue_id, payload=payload)


@router.post("/cache/invalidate")
def invalidate_cache(
    cache_service: SemanticCacheService = Depends(get_semantic_cache_service),
):
    """Clear the ACL-partitioned semantic query cache."""
    cleared = cache_service.invalidate()
    return {"status": "invalidated", "entries_cleared": cleared}
