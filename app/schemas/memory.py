from typing import Optional
from pydantic import BaseModel, Field


class UserMemoryRequest(BaseModel):
    response_style: Optional[str] = Field(
        default="balanced",
        description="Preferred response verbosity: concise, balanced, detailed",
    )
    tone: Optional[str] = Field(
        default="professional",
        description="Preferred tone: professional, technical, executive, friendly",
    )
    preferred_format: Optional[str] = Field(
        default="prose",
        description="Preferred format: prose, bullet_points, structured_summary",
    )
    custom_instructions: Optional[str] = None


class UserMemoryResponse(BaseModel):
    user_id: str
    response_style: str = "balanced"
    tone: str = "professional"
    preferred_format: str = "prose"
    custom_instructions: Optional[str] = None
    updated_at: Optional[str] = None
