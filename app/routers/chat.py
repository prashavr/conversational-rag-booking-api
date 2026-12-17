
import logging

import httpx
from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag import answer_question


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:
        result = await answer_question(request.question)

        return ChatResponse(**result)

    except httpx.TimeoutException:
        logger.exception("Chat service timed out.")

        raise HTTPException(
            status_code=504,
            detail="The chat service timed out."
        )

    except httpx.HTTPError:
        logger.exception("Chat dependency unavailable.")

        raise HTTPException(
            status_code=503,
            detail="The chat service is temporarily unavailable."
        )

    except ValueError as exc:
        if str(exc) == "Question exceeds the embedding token limit.":
            raise HTTPException(
                status_code=422,
                detail=str(exc)
            )

        logger.exception("Unexpected chat validation error.")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer."
        )

    except Exception:
        logger.exception("Chat generation failed.")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer."
        )
