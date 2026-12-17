
import asyncio

from datetime import datetime, timedelta, time
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.models import Interview

from app.schemas.booking_state import BookingState

from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE
)

from app.services import booking_execution as execution

from app.services.booking import create_interview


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
def test_database(monkeypatch):

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )

    Base.metadata.create_all(bind=engine)

    TestSession = sessionmaker(bind=engine)

    monkeypatch.setattr(
        execution,
        "SessionLocal",
        TestSession
    )

    try:

        yield TestSession

    finally:

        engine.dispose()


@pytest.fixture
def booking(future_date):

    return InterviewCreate(
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date=future_date,
        interview_time=time(11, 0)
    )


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
        execution,
        "get_booking_state",
        AsyncMock(side_effect=get_state)
    )

    monkeypatch.setattr(
        execution,
        "save_booking_state",
        AsyncMock(side_effect=save_state)
    )

    monkeypatch.setattr(
        execution,
        "clear_booking_state",
        AsyncMock(side_effect=clear_state)
    )

    return storage


def create_confirmation_state(booking):

    return BookingState(
        step="confirmation",
        candidate_name=booking.candidate_name,
        email=booking.email,
        interview_date=booking.interview_date,
        interview_time=booking.interview_time
    )


def finalize(session_id, booking):

    return asyncio.run(
        execution.finalize_booking(
            session_id=session_id,
            booking=booking
        )
    )


def count_interviews(TestSession):

    with TestSession() as db:

        interviews = db.scalars(
            select(Interview)
        ).all()

        return len(interviews)


def test_successful_booking(
    test_database,
    state_store,
    session_id,
    booking
):

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    result = finalize(session_id, booking)

    assert result["booking_success"] is True
    assert result["booking"] is not None

    assert result["booking"]["id"] > 0

    assert result["booking"]["email"] == (
        booking.email
    )

    assert result["booking"]["status"] == (
        "scheduled"
    )

    assert count_interviews(test_database) == 1


def test_success_clears_booking_state(
    test_database,
    state_store,
    session_id,
    booking
):

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    result = finalize(session_id, booking)

    assert result["booking_success"] is True
    assert session_id not in state_store


def test_expired_booking_state(
    test_database,
    state_store,
    session_id,
    booking
):

    result = finalize(session_id, booking)

    assert result["booking_success"] is False
    assert result["booking"] is None

    assert count_interviews(test_database) == 0


def test_unconfirmed_booking_rejected(
    test_database,
    state_store,
    session_id,
    booking
):

    state = create_confirmation_state(booking)

    state.step = "interview_time"

    state_store[session_id] = state

    result = finalize(session_id, booking)

    assert result["booking_success"] is False
    assert result["booking"] is None

    assert count_interviews(test_database) == 0


def test_incomplete_booking_rejected(
    test_database,
    state_store,
    session_id,
    booking
):

    state_store[session_id] = BookingState(
        step="confirmation",
        candidate_name="Alex Smith"
    )

    result = finalize(session_id, booking)

    assert result["booking_success"] is False

    assert count_interviews(test_database) == 0


def test_changed_booking_details_rejected(
    test_database,
    state_store,
    session_id,
    booking
):

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    changed_booking = booking.model_copy(
        update={"interview_time": time(12, 0)}
    )

    result = finalize(
        session_id,
        changed_booking
    )

    assert result["booking_success"] is False

    assert count_interviews(test_database) == 0


def test_booking_conflict(
    test_database,
    state_store,
    session_id,
    booking
):

    with test_database() as db:

        create_interview(db, booking)

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    result = finalize(session_id, booking)

    assert result["booking_success"] is False
    assert result["booking"] is None

    assert count_interviews(test_database) == 1

    state = state_store[session_id]

    assert state.step == "interview_time"
    assert state.interview_time is None


def test_conflict_preserves_candidate_details(
    test_database,
    state_store,
    session_id,
    booking
):

    with test_database() as db:

        create_interview(db, booking)

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    finalize(session_id, booking)

    state = state_store[session_id]

    assert state.candidate_name == (
        booking.candidate_name
    )

    assert state.email == booking.email

    assert state.interview_date == (
        booking.interview_date
    )


def test_conflict_suggests_alternative_slots(
    test_database,
    state_store,
    session_id,
    booking
):

    with test_database() as db:

        create_interview(db, booking)

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    result = finalize(session_id, booking)

    assert result["booking_success"] is False

    assert "11:30 AM" in result["answer"]


def test_fully_booked_date_requests_new_date(
    test_database,
    state_store,
    session_id,
    booking
):

    with test_database() as db:

        for hour in range(9, 17):

            for minute in [0, 30]:

                entry = booking.model_copy(
                    update={
                        "interview_time": time(
                            hour,
                            minute
                        )
                    }
                )

                create_interview(db, entry)

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    result = finalize(session_id, booking)

    assert result["booking_success"] is False

    state = state_store[session_id]

    assert state.step == "interview_date"
    assert state.interview_date is None
    assert state.interview_time is None

    assert count_interviews(test_database) == 16


def test_successful_retry_after_conflict(
    test_database,
    state_store,
    session_id,
    booking
):

    with test_database() as db:

        create_interview(db, booking)

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    first_result = finalize(
        session_id,
        booking
    )

    assert first_result["booking_success"] is False

    alternative = booking.model_copy(
        update={"interview_time": time(11, 30)}
    )

    state_store[session_id] = (
        create_confirmation_state(alternative)
    )

    second_result = finalize(
        session_id,
        alternative
    )

    assert second_result["booking_success"] is True

    assert count_interviews(test_database) == 2

    assert session_id not in state_store


def test_repeated_confirmation_after_success(
    test_database,
    state_store,
    session_id,
    booking
):

    state_store[session_id] = (
        create_confirmation_state(booking)
    )

    first_result = finalize(
        session_id,
        booking
    )

    assert first_result["booking_success"] is True

    second_result = finalize(
        session_id,
        booking
    )

    assert second_result["booking_success"] is False

    assert count_interviews(test_database) == 1
