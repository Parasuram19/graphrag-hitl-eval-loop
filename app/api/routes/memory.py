from fastapi import APIRouter, Depends

from app.dependencies import get_user_memory_service
from app.schemas.memory import UserMemoryRequest, UserMemoryResponse
from app.services.memory_service import UserMemoryService


router = APIRouter(prefix="/api/v1/users", tags=["User Memory"])


@router.put("/{user_id}/memory", response_model=UserMemoryResponse)
def upsert_user_memory(
    user_id: str,
    payload: UserMemoryRequest,
    service: UserMemoryService = Depends(get_user_memory_service),
):
    """Store or update user presentation preferences in (:UserMemory) without bypassing ACLs."""
    return service.upsert_memory(user_id=user_id, payload=payload)


@router.get("/{user_id}/memory", response_model=UserMemoryResponse)
def get_user_memory(
    user_id: str,
    service: UserMemoryService = Depends(get_user_memory_service),
):
    """Fetch stored presentation preferences for a user."""
    return service.get_memory(user_id=user_id)
