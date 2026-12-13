from typing import Optional

from app.schemas.memory import UserMemoryRequest, UserMemoryResponse


class UserMemoryService:
    def __init__(self, repository):
        self.repository = repository

    def upsert_memory(self, user_id: str, payload: UserMemoryRequest) -> UserMemoryResponse:
        saved = self.repository.upsert_user_memory(
            user_id=user_id,
            response_style=payload.response_style or "balanced",
            tone=payload.tone or "professional",
            preferred_format=payload.preferred_format or "prose",
            custom_instructions=payload.custom_instructions,
        )
        return UserMemoryResponse(
            user_id=user_id,
            response_style=saved.get("response_style", "balanced"),
            tone=saved.get("tone", "professional"),
            preferred_format=saved.get("preferred_format", "prose"),
            custom_instructions=saved.get("custom_instructions"),
            updated_at=saved.get("updated_at"),
        )

    def get_memory(self, user_id: str) -> UserMemoryResponse:
        mem = self.repository.get_user_memory(user_id)
        if not mem:
            return UserMemoryResponse(user_id=user_id)
        return UserMemoryResponse(
            user_id=user_id,
            response_style=mem.get("response_style", "balanced"),
            tone=mem.get("tone", "professional"),
            preferred_format=mem.get("preferred_format", "prose"),
            custom_instructions=mem.get("custom_instructions"),
            updated_at=mem.get("updated_at"),
        )
