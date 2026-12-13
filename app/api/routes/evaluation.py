from fastapi import APIRouter, Depends

from app.dependencies import get_evaluation_service
from app.schemas.evaluation import EvaluationRunRequest, EvaluationSummaryResponse
from app.services.evaluation_service import EvaluationService


router = APIRouter(prefix="/api/v1/eval", tags=["Evaluation"])


@router.post("/run", response_model=EvaluationSummaryResponse)
def run_evaluation(
    payload: EvaluationRunRequest,
    service: EvaluationService = Depends(get_evaluation_service),
):
    """Run the Golden Dataset through the agent and compute RAG evaluation metrics."""
    return service.evaluate_dataset(
        dataset_path=payload.dataset_path,
        use_llm_judge=payload.use_llm_judge,
        limit=payload.limit,
    )
