
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from datetime import datetime, timedelta, time

import pytest

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.models import Interview

from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE
)

from app.services.booking import (
    create_interview,
    BookingConflictError
)


@pytest.fixture
def test_database(tmp_path):

    database_path = tmp_path / "concurrency_test.db"

    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={
            "check_same_thread": False,
            "timeout": 15
        }
    )

    Base.metadata.create_all(bind=engine)

    TestSession = sessionmaker(bind=engine)

    try:

        yield TestSession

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


def attempt_booking(
    TestSession,
    barrier,
    candidate_number,
    interview_date,
    interview_time
):

    booking = InterviewCreate(
        candidate_name=f"Candidate {candidate_number}",
        email=f"candidate{candidate_number}@example.com",
        interview_date=interview_date,
        interview_time=interview_time
    )

    with TestSession() as db:

        barrier.wait(timeout=15)

        try:

            interview = create_interview(db, booking)

            return {
                "status": "success",
                "id": interview.id
            }

        except BookingConflictError:

            return {
                "status": "conflict",
                "id": None
            }


@pytest.mark.parametrize(
    "candidate_count",
    [2, 5, 10]
)
def test_concurrent_same_slot_booking(
    test_database,
    future_date,
    candidate_count
):

    barrier = Barrier(candidate_count)

    with ThreadPoolExecutor(
        max_workers=candidate_count
    ) as executor:

        futures = [
            executor.submit(
                attempt_booking,
                test_database,
                barrier,
                candidate_number,
                future_date,
                time(11, 0)
            )
            for candidate_number in range(
                candidate_count
            )
        ]

        results = [
            future.result(timeout=30)
            for future in futures
        ]

    successful = [
        result
        for result in results
        if result["status"] == "success"
    ]

    conflicts = [
        result
        for result in results
        if result["status"] == "conflict"
    ]

    assert len(successful) == 1

    assert len(conflicts) == candidate_count - 1

    with test_database() as db:

        interviews = db.scalars(
            select(Interview)
        ).all()

        assert len(interviews) == 1

        assert interviews[0].interview_time == (
            time(11, 0)
        )


def test_concurrent_different_slots(
    test_database,
    future_date
):

    slots = [
        time(9, 0),
        time(9, 30),
        time(10, 0),
        time(10, 30),
        time(11, 0)
    ]

    barrier = Barrier(len(slots))

    with ThreadPoolExecutor(
        max_workers=len(slots)
    ) as executor:

        futures = [
            executor.submit(
                attempt_booking,
                test_database,
                barrier,
                index,
                future_date,
                slot
            )
            for index, slot in enumerate(slots)
        ]

        results = [
            future.result(timeout=30)
            for future in futures
        ]

    assert all(
        result["status"] == "success"
        for result in results
    )

    with test_database() as db:

        interviews = db.scalars(
            select(Interview)
        ).all()

        assert len(interviews) == len(slots)

        booked_times = {
            interview.interview_time
            for interview in interviews
        }

        assert booked_times == set(slots)
