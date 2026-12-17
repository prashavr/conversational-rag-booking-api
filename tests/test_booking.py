
from datetime import datetime, timedelta, time

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.models import Interview

from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE
)

from app.services.booking import (
    create_interview,
    get_interview,
    list_interviews,
    get_available_slots,
    BookingConflictError
)


@pytest.fixture
def db():

    engine = create_engine("sqlite:///:memory:")

    Base.metadata.create_all(bind=engine)

    TestSession = sessionmaker(bind=engine)

    try:

        with TestSession() as session:

            yield session

    finally:

        engine.dispose()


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
def booking(future_date):

    return InterviewCreate(
        candidate_name="Alex Smith",
        email="alex@example.com",
        interview_date=future_date,
        interview_time=time(11, 0)
    )


def test_create_interview(db, booking):

    interview = create_interview(db, booking)

    assert interview.id is not None
    assert interview.candidate_name == "Alex Smith"
    assert interview.email == "alex@example.com"
    assert interview.status == "scheduled"
    assert interview.interview_date == booking.interview_date
    assert interview.interview_time == booking.interview_time
    assert interview.created_at is not None


def test_get_interview(db, booking):

    created = create_interview(db, booking)

    retrieved = get_interview(db, created.id)

    assert retrieved is not None
    assert retrieved.id == created.id
    assert retrieved.email == booking.email


def test_get_missing_interview(db):

    assert get_interview(db, 999999) is None


def test_empty_interview_list(db):

    assert list_interviews(db) == []


def test_list_interviews(db, booking):

    create_interview(db, booking)

    interviews = list_interviews(db)

    assert len(interviews) == 1
    assert interviews[0].candidate_name == "Alex Smith"


def test_duplicate_slot_rejected(db, booking):

    create_interview(db, booking)

    duplicate = booking.model_copy(
        update={
            "candidate_name": "Jane Doe",
            "email": "jane@example.com"
        }
    )

    with pytest.raises(BookingConflictError):

        create_interview(db, duplicate)

    assert len(list_interviews(db)) == 1


def test_session_recovers_after_conflict(db, booking):

    create_interview(db, booking)

    with pytest.raises(BookingConflictError):

        create_interview(db, booking)

    alternative = booking.model_copy(
        update={"interview_time": time(11, 30)}
    )

    interview = create_interview(db, alternative)

    assert interview.id is not None
    assert len(list_interviews(db)) == 2


def test_available_slots_empty_schedule(db, future_date):

    slots = get_available_slots(db, future_date)

    assert len(slots) == 16
    assert slots[0] == time(9, 0)
    assert slots[-1] == time(16, 30)


def test_booked_slot_removed(db, booking):

    create_interview(db, booking)

    slots = get_available_slots(
        db,
        booking.interview_date
    )

    assert len(slots) == 15
    assert booking.interview_time not in slots


def test_past_date_has_no_slots(db):

    past_date = (
        datetime.now(BOOKING_TIMEZONE).date()
        - timedelta(days=1)
    )

    assert get_available_slots(db, past_date) == []


@pytest.mark.parametrize("weekday", [5, 6])
def test_weekend_has_no_slots(db, future_date, weekday):

    selected_date = future_date

    while selected_date.weekday() != weekday:

        selected_date += timedelta(days=1)

    assert get_available_slots(db, selected_date) == []


def test_interviews_sorted_by_time(db, booking):

    create_interview(db, booking)

    earlier = booking.model_copy(
        update={"interview_time": time(9, 0)}
    )

    create_interview(db, earlier)

    interviews = list_interviews(db)

    assert interviews[0].interview_time == time(9, 0)
    assert interviews[1].interview_time == time(11, 0)


def test_interview_pagination(db, booking):

    for hour in [9, 10, 11]:

        entry = booking.model_copy(
            update={"interview_time": time(hour, 0)}
        )

        create_interview(db, entry)

    interviews = list_interviews(
        db,
        skip=1,
        limit=1
    )

    assert len(interviews) == 1
    assert interviews[0].interview_time == time(10, 0)


@pytest.mark.parametrize(
    "skip, limit",
    [
        (-1, 10),
        (0, 0),
        (0, 101)
    ]
)
def test_invalid_pagination(db, skip, limit):

    with pytest.raises(ValueError):

        list_interviews(
            db,
            skip=skip,
            limit=limit
        )


def test_fully_booked_date(db, booking):

    slots = get_available_slots(
        db,
        booking.interview_date
    )

    for slot in slots:

        entry = booking.model_copy(
            update={"interview_time": slot}
        )

        create_interview(db, entry)

    assert len(list_interviews(db)) == 16

    assert get_available_slots(
        db,
        booking.interview_date
    ) == []
