
import logging

import httpx

from fastapi import APIRouter, HTTPException

from redis.exceptions import (
    RedisError,
    TimeoutError as RedisTimeoutError
)

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.conversation import conversational_answer


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:

        session_id = (
            str(request.session_id)
            if request.session_id is not None
            else None
        )

        result = await conversational_answer(
            question=request.question,
            session_id=session_id
        )

        return ChatResponse(**result)

    except (httpx.TimeoutException, RedisTimeoutError):

        logger.exception("Chat service timed out.")

        raise HTTPException(
            status_code=504,
            detail="The chat service timed out."
        )

    except (httpx.HTTPError, RedisError):

        logger.exception("Chat dependency unavailable.")

        raise HTTPException(
            status_code=503,
            detail="The chat service is temporarily unavailable."
        )

    except ValueError as exc:

        if str(exc) == (
            "Question exceeds the embedding token limit."
        ):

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
