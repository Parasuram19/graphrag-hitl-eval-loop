from typing import List, Optional

from fastapi import APIRouter, Depends

from app.dependencies import get_auditor_service
from app.schemas.auditor import AuditorRunRequest, AuditorRunResponse, FeedbackCluster
from app.services.auditor_service import AuditorService


router = APIRouter(prefix="/api/v1/auditor", tags=["Auditor"])


@router.post("/run", response_model=AuditorRunResponse)
def run_auditor(
    payload: AuditorRunRequest,
    service: AuditorService = Depends(get_auditor_service),
):
    """Run Golden Dataset evaluation, cluster negative feedback, and auto-propose remediation issues."""
    return service.run_audit(payload)


@router.get("/feedback-clusters", response_model=List[FeedbackCluster])
def get_feedback_clusters(
    min_count: Optional[int] = None,
    service: AuditorService = Depends(get_auditor_service),
):
    """Cluster negative feedback (rating = -1) by entity to identify knowledge graph gaps."""
    return service.get_feedback_clusters(min_count=min_count)
