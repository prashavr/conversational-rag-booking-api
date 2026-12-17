
import asyncio

from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import settings
from app.schemas.booking_state import BookingState

from app.services import booking_state


@pytest.fixture
def session_id():

    return str(uuid4())


@pytest.fixture
def mock_redis(monkeypatch):

    client = AsyncMock()

    context = MagicMock()

    context.__aenter__ = AsyncMock(
        return_value=client
    )

    context.__aexit__ = AsyncMock(
        return_value=False
    )

    factory = MagicMock(return_value=context)

    monkeypatch.setattr(
        booking_state.Redis,
        "from_url",
        factory
    )

    return client


def test_booking_key(session_id):

    key = booking_state.get_booking_key(session_id)

    assert key == f"rag:booking:{session_id}"


def test_booking_key_normalization(session_id):

    key = booking_state.get_booking_key(
        session_id.upper()
    )

    assert key == f"rag:booking:{session_id}"


@pytest.mark.parametrize(
    "invalid_id",
    ["", "invalid-session", "123"]
)
def test_invalid_session_id(invalid_id):

    with pytest.raises(ValueError):

        booking_state.get_booking_key(invalid_id)


def test_missing_booking_state(
    mock_redis,
    session_id
):

    mock_redis.get.return_value = None

    result = asyncio.run(
        booking_state.get_booking_state(session_id)
    )

    assert result is None

    mock_redis.get.assert_awaited_once_with(
        f"rag:booking:{session_id}"
    )


def test_retrieve_booking_state(
    mock_redis,
    session_id
):

    state = BookingState(
        step="email",
        candidate_name="Alex Smith"
    )

    mock_redis.get.return_value = (
        state.model_dump_json()
    )

    result = asyncio.run(
        booking_state.get_booking_state(session_id)
    )

    assert result == state


def test_save_booking_state(
    mock_redis,
    session_id
):

    state = BookingState(
        step="email",
        candidate_name="Alex Smith"
    )

    asyncio.run(
        booking_state.save_booking_state(
            session_id,
            state
        )
    )

    mock_redis.set.assert_awaited_once_with(
        f"rag:booking:{session_id}",
        state.model_dump_json(),
        ex=settings.BOOKING_STATE_TTL
    )


def test_clear_booking_state(
    mock_redis,
    session_id
):

    asyncio.run(
        booking_state.clear_booking_state(session_id)
    )

    mock_redis.delete.assert_awaited_once_with(
        f"rag:booking:{session_id}"
    )


def test_separate_session_keys():

    session_a = str(uuid4())
    session_b = str(uuid4())

    assert (
        booking_state.get_booking_key(session_a)
        != booking_state.get_booking_key(session_b)
    )


def test_initial_booking_state():

    state = BookingState()

    assert state.step == "candidate_name"
    assert state.is_complete() is False


def test_complete_booking_state():

    state = BookingState(
        step="confirmation",
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date="2030-01-07",
        interview_time="11:00:00"
    )

    assert state.is_complete() is True


def test_booking_state_serialization():

    state = BookingState(
        step="interview_date",
        candidate_name="Alex Smith",
        email="alex@example.com"
    )

    serialized = state.model_dump_json()

    restored = BookingState.model_validate_json(
        serialized
    )

    assert restored == state
