
import json

from redis.asyncio import Redis

from app.core.config import settings


SESSION_PREFIX = "rag:session:"


def get_session_key(session_id: str) -> str:

    if not session_id.strip():
        raise ValueError("Session ID must not be empty.")

    return f"{SESSION_PREFIX}{session_id}"


def get_redis_client() -> Redis:

    return Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True
    )


async def get_history(session_id: str) -> list[dict]:

    key = get_session_key(session_id)

    async with get_redis_client() as client:

        messages = await client.lrange(key, 0, -1)

    return [
        json.loads(message)
        for message in messages
    ]


async def save_conversation(
    session_id: str,
    question: str,
    answer: str
) -> None:

    key = get_session_key(session_id)

    if not question.strip():
        raise ValueError("Question must not be empty.")

    if not answer.strip():
        raise ValueError("Answer must not be empty.")

    user_message = json.dumps({
        "role": "user",
        "content": question
    })

    assistant_message = json.dumps({
        "role": "assistant",
        "content": answer
    })

    async with get_redis_client() as client:

        async with client.pipeline(transaction=True) as pipe:

            pipe.rpush(
                key,
                user_message,
                assistant_message
            )

            pipe.ltrim(
                key,
                -settings.REDIS_MAX_HISTORY,
                -1
            )

            pipe.expire(
                key,
                settings.REDIS_SESSION_TTL
            )

            await pipe.execute()


async def clear_history(session_id: str) -> bool:

    key = get_session_key(session_id)

    async with get_redis_client() as client:

        deleted = await client.delete(key)

    return deleted > 0
