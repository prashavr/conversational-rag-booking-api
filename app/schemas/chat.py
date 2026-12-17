
from uuid import UUID
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.services.prompt import MAX_QUESTION_CHARS
from app.schemas.interview import InterviewResponse


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS
    )

    session_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Question must not be empty.")

        return value


class ChatSource(BaseModel):

    source_number: int = Field(gt=0)
    document_id: str
    filename: str
    chunk_index: int = Field(ge=0)
    score: float
    text: str


class ChatResponse(BaseModel):

    session_id: UUID
    question: str
    rewritten_question: str
    answer: str
    sources: list[ChatSource]

    mode: Literal["rag", "booking"] = "rag"

    booking_success: bool | None = None

    booking: InterviewResponse | None = None
