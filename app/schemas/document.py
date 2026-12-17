
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    filename: str
    chunks_created: int = Field(gt=0)
    chunks_stored: int = Field(gt=0)
    status: Literal["success"]
    file_type: Literal["pdf", "txt"]
    character_count: int = Field(gt=0)
    chunking_strategy: Literal["token"]
