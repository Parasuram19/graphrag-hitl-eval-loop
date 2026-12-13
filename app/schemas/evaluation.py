from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class GoldenDatasetItem(BaseModel):
    id: str
    query: str
    user_roles: List[str] = Field(default_factory=list)
    should_have_access: bool = True
    expected_answer: str
    expected_documents: List[str] = Field(default_factory=list)
    expected_entities: List[str] = Field(default_factory=list)
    expected_chunks_keywords: List[str] = Field(default_factory=list)


class EvaluationRunRequest(BaseModel):
    dataset_path: Optional[str] = None
    use_llm_judge: bool = True
    limit: Optional[int] = None


class EvaluationItemResult(BaseModel):
    id: str
    query: str
    user_roles: List[str]
    should_have_access: bool
    actual_answer: str
    expected_answer: str
    faithfulness: float
    context_precision: float
    answer_relevance: float
    entity_recall: float
    document_recall: float
    acl_compliant: bool
    passed: bool
    judge_mode: str
    citations: List[str] = Field(default_factory=list)
    matched_entities: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class EvaluationSummaryResponse(BaseModel):
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_faithfulness: float
    avg_context_precision: float
    avg_answer_relevance: float
    avg_entity_recall: float
    avg_document_recall: float
    acl_compliance_rate: float
    judge_mode: str
    results: List[EvaluationItemResult] = Field(default_factory=list)
