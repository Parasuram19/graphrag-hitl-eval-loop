from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FeedbackCluster(BaseModel):
    entity_name: str
    negative_count: int
    feedback_types: List[str] = Field(default_factory=list)
    sample_comments: List[str] = Field(default_factory=list)
    affected_documents: List[str] = Field(default_factory=list)


class AuditorRunRequest(BaseModel):
    dataset_path: Optional[str] = None
    use_llm_judge: bool = True
    auto_propose_fixes: bool = True
    limit: Optional[int] = None


class AuditorRunResponse(BaseModel):
    audit_id: str
    evaluation_summary: Dict[str, Any]
    negative_clusters: List[FeedbackCluster] = Field(default_factory=list)
    issues_created: List[Dict[str, Any]] = Field(default_factory=list)
    status: str
