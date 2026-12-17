
import asyncio

from datetime import datetime, timedelta, time
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from app.schemas.booking_state import BookingState
from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE
)

from app.services import booking_workflow as workflow


@pytest.fixture
def session_id():

    return str(uuid4())


@pytest.fixture
def future_date():

    selected_date = (
        datetime.now(BOOKING_TIMEZONE).date()
        + timedelta(days=1)
    )

    while selected_date.weekday() >= 5:

        selected_date += timedelta(days=1)

    return selected_date


@pytest.fixture
def state_store(monkeypatch):

    storage = {}

    async def get_state(session_id):

        state = storage.get(session_id)

        if state is None:

            return None

        return state.model_copy(deep=True)

    async def save_state(session_id, state):

        storage[session_id] = state.model_copy(
            deep=True
        )

    async def clear_state(session_id):

        storage.pop(session_id, None)

    monkeypatch.setattr(
        workflow,
        "get_booking_state",
        AsyncMock(side_effect=get_state)
    )

    monkeypatch.setattr(
        workflow,
        "save_booking_state",
        AsyncMock(side_effect=save_state)
    )

    monkeypatch.setattr(
        workflow,
        "clear_booking_state",
        AsyncMock(side_effect=clear_state)
    )

    return storage


def send_message(session_id, message):

    return asyncio.run(
        workflow.handle_booking_message(
            session_id=session_id,
            message=message
        )
    )


def test_normal_question_returns_none(
    state_store,
    session_id
):

    result = send_message(
        session_id,
        "What is FastAPI?"
    )

    assert result is None
    assert session_id not in state_store


def test_start_booking(state_store, session_id):

    result = send_message(
        session_id,
        "I want to book an interview"
    )

    assert result["booking_ready"] is False
    assert state_store[session_id].step == "candidate_name"


def test_valid_candidate_name(
    state_store,
    session_id
):

    state_store[session_id] = BookingState()

    result = send_message(
        session_id,
        "Alex Smith"
    )

    state = state_store[session_id]

    assert state.candidate_name == "Alex Smith"
    assert state.step == "email"
    assert result["booking_ready"] is False


@pytest.mark.parametrize(
    "name",
    ["", "A", "12345", "Alex123", "A" * 101]
)
def test_invalid_candidate_name(
    state_store,
    session_id,
    name
):

    state_store[session_id] = BookingState()

    result = send_message(session_id, name)

    assert result["booking_ready"] is False

    assert state_store[session_id].step == (
        "candidate_name"
    )


def test_valid_email(state_store, session_id):

    state_store[session_id] = BookingState(
        step="email",
        candidate_name="Alex Smith"
    )

    send_message(
        session_id,
        "alex@example.com"
    )

    state = state_store[session_id]

    assert state.email == "alex@example.com"
    assert state.step == "interview_date"


@pytest.mark.parametrize(
    "email",
    ["invalid-email", "alex@", "@example.com"]
)
def test_invalid_email(
    state_store,
    session_id,
    email
):

    state_store[session_id] = BookingState(
        step="email",
        candidate_name="Alex Smith"
    )

    result = send_message(session_id, email)

    assert result["booking_ready"] is False
    assert state_store[session_id].step == "email"


def test_valid_interview_date(
    state_store,
    session_id,
    future_date
):

    state_store[session_id] = BookingState(
        step="interview_date",
        candidate_name="Alex Smith",
        email="alex@example.com"
    )

    send_message(
        session_id,
        str(future_date)
    )

    state = state_store[session_id]

    assert state.interview_date == future_date
    assert state.step == "interview_time"


@pytest.mark.parametrize(
    "invalid_date",
    ["tomorrow", "invalid-date", "2020-01-01"]
)
def test_invalid_interview_date(
    state_store,
    session_id,
    invalid_date
):

    state_store[session_id] = BookingState(
        step="interview_date",
        candidate_name="Alex Smith",
        email="alex@example.com"
    )

    result = send_message(
        session_id,
        invalid_date
    )

    assert result["booking_ready"] is False

    assert state_store[session_id].step == (
        "interview_date"
    )


def test_weekend_date_rejected(
    state_store,
    session_id,
    future_date
):

    weekend = future_date

    while weekend.weekday() != 5:

        weekend += timedelta(days=1)

    state_store[session_id] = BookingState(
        step="interview_date",
        candidate_name="Alex Smith",
        email="alex@example.com"
    )

    send_message(session_id, str(weekend))

    assert state_store[session_id].step == (
        "interview_date"
    )


@pytest.mark.parametrize(
    "message",
    ["11 AM", "11:00", "11:00 AM", "11am"]
)
def test_valid_interview_time(
    state_store,
    session_id,
    future_date,
    message
):

    state_store[session_id] = BookingState(
        step="interview_time",
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date=future_date
    )

    result = send_message(session_id, message)

    state = state_store[session_id]

    assert state.interview_time == time(11, 0)
    assert state.step == "confirmation"
    assert result["booking_ready"] is False


@pytest.mark.parametrize(
    "message",
    ["8 AM", "6 PM", "10:15", "invalid-time"]
)
def test_invalid_interview_time(
    state_store,
    session_id,
    future_date,
    message
):

    state_store[session_id] = BookingState(
        step="interview_time",
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date=future_date
    )

    result = send_message(session_id, message)

    assert result["booking_ready"] is False

    assert state_store[session_id].step == (
        "interview_time"
    )


def test_confirm_booking(
    state_store,
    session_id,
    future_date
):

    state_store[session_id] = BookingState(
        step="confirmation",
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date=future_date,
        interview_time=time(11, 0)
    )

    result = send_message(
        session_id,
        "confirm"
    )

    assert result["booking_ready"] is True

    assert isinstance(
        result["booking"],
        InterviewCreate
    )

    assert result["booking"].email == (
        "alex@example.com"
    )

    assert result["booking"].interview_time == (
        time(11, 0)
    )

    assert session_id in state_store


def test_unclear_confirmation(
    state_store,
    session_id,
    future_date
):

    state_store[session_id] = BookingState(
        step="confirmation",
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date=future_date,
        interview_time=time(11, 0)
    )

    result = send_message(
        session_id,
        "maybe"
    )

    assert result["booking_ready"] is False

    assert state_store[session_id].step == (
        "confirmation"
    )


@pytest.mark.parametrize(
    "step",
    [
        "candidate_name",
        "email",
        "interview_date",
        "interview_time",
        "confirmation"
    ]
)
def test_cancel_booking(
    state_store,
    session_id,
    step
):

    state_store[session_id] = BookingState(
        step=step
    )

    result = send_message(
        session_id,
        "cancel"
    )

    assert result["booking_ready"] is False
    assert session_id not in state_store


def test_session_isolation(
    state_store,
    session_id
):

    second_session = str(uuid4())

    send_message(
        session_id,
        "I want to book an interview"
    )

    send_message(
        session_id,
        "Alex Smith"
    )

    send_message(
        second_session,
        "I want to book an interview"
    )

    assert state_store[session_id].step == "email"

    assert state_store[second_session].step == (
        "candidate_name"
    )

    assert (
        state_store[second_session].candidate_name
        is None
    )


def test_complete_booking_workflow(
    state_store,
    session_id,
    future_date
):

    messages = [
        "I want to book an interview",
        "Alex Smith",
        "alex@example.com",
        str(future_date),
        "11 AM"
    ]

    for message in messages:

        result = send_message(
            session_id,
            message
        )

        assert result["booking_ready"] is False

    result = send_message(
        session_id,
        "confirm"
    )

    assert result["booking_ready"] is True

    booking = result["booking"]

    assert booking.candidate_name == "Alex Smith"
    assert booking.email == "alex@example.com"
    assert booking.interview_date == future_date
    assert booking.interview_time == time(11, 0)
