from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ProposeIssueRequest(BaseModel):
    target_entity: Optional[str] = None
    title: Optional[str] = None
    description: str
    source_type: str = "MANUAL_OR_AUDITOR"
    severity: str = "MEDIUM"
    sample_comments: List[str] = Field(default_factory=list)


class ReviewIssueRequest(BaseModel):
    approve: bool
    execute: bool = True
    reviewer_id: Optional[str] = "admin"
    review_note: Optional[str] = None
    cypher_override: Optional[str] = None


class IssueResponse(BaseModel):
    id: str
    title: str
    description: str
    source_type: str
    severity: str
    status: str
    target_entity: Optional[str] = None
    proposed_cypher: Optional[str] = None
    rationale: Optional[str] = None
    reviewer_id: Optional[str] = None
    review_note: Optional[str] = None
    execution_result: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
