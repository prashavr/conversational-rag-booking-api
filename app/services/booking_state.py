
from uuid import UUID

from redis.asyncio import Redis

from app.core.config import settings
from app.schemas.booking_state import BookingState


BOOKING_KEY_PREFIX = "rag:booking:"


def get_booking_key(session_id: str) -> str:

    normalized_id = str(UUID(str(session_id)))

    return f"{BOOKING_KEY_PREFIX}{normalized_id}"


async def get_booking_state(
    session_id: str
) -> BookingState | None:

    key = get_booking_key(session_id)

    async with Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True
    ) as client:

        data = await client.get(key)

    if data is None:
        return None

    return BookingState.model_validate_json(data)


async def save_booking_state(
    session_id: str,
    state: BookingState
) -> None:

    key = get_booking_key(session_id)

    async with Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True
    ) as client:

        await client.set(
            key,
            state.model_dump_json(),
            ex=settings.BOOKING_STATE_TTL
        )


async def clear_booking_state(
    session_id: str
) -> None:

    key = get_booking_key(session_id)

    async with Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True
    ) as client:

        await client.delete(key)
