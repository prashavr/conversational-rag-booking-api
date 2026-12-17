
from datetime import datetime, timedelta, time

import pytest

from pydantic import ValidationError

from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE
)


def next_weekday():

    selected_date = (
        datetime.now(BOOKING_TIMEZONE).date()
        + timedelta(days=1)
    )

    while selected_date.weekday() >= 5:

        selected_date += timedelta(days=1)

    return selected_date


@pytest.fixture
def valid_booking():

    return {
        "candidate_name": "Alex Smith",
        "email": "alex@example.com",
        "interview_date": next_weekday(),
        "interview_time": time(11, 0)
    }


def test_valid_booking(valid_booking):

    booking = InterviewCreate(**valid_booking)

    assert booking.candidate_name == "Alex Smith"
    assert booking.email == "alex@example.com"
    assert booking.interview_time == time(11, 0)


def test_candidate_name_normalization(valid_booking):

    valid_booking["candidate_name"] = "  Alex   Smith  "

    booking = InterviewCreate(**valid_booking)

    assert booking.candidate_name == "Alex Smith"


@pytest.mark.parametrize(
    "name",
    ["", " ", "A", "A" * 101]
)
def test_invalid_candidate_name(valid_booking, name):

    valid_booking["candidate_name"] = name

    with pytest.raises(ValidationError):

        InterviewCreate(**valid_booking)


@pytest.mark.parametrize(
    "email",
    ["invalid-email", "alex@", "@example.com", ""]
)
def test_invalid_email(valid_booking, email):

    valid_booking["email"] = email

    with pytest.raises(ValidationError):

        InterviewCreate(**valid_booking)


def test_past_interview_date(valid_booking):

    valid_booking["interview_date"] = (
        datetime.now(BOOKING_TIMEZONE).date()
        - timedelta(days=7)
    )

    with pytest.raises(ValidationError):

        InterviewCreate(**valid_booking)


@pytest.mark.parametrize("weekday", [5, 6])
def test_weekend_booking(valid_booking, weekday):

    selected_date = next_weekday()

    while selected_date.weekday() != weekday:

        selected_date += timedelta(days=1)

    valid_booking["interview_date"] = selected_date

    with pytest.raises(ValidationError):

        InterviewCreate(**valid_booking)


@pytest.mark.parametrize(
    "invalid_time",
    [
        time(8, 30),
        time(17, 0),
        time(18, 0),
        time(10, 15),
        time(10, 45),
        time(11, 0, 30),
        time(11, 0, 0, 1)
    ]
)
def test_invalid_interview_time(
    valid_booking,
    invalid_time
):

    valid_booking["interview_time"] = invalid_time

    with pytest.raises(ValidationError):

        InterviewCreate(**valid_booking)


@pytest.mark.parametrize(
    "valid_time",
    [
        time(9, 0),
        time(9, 30),
        time(12, 0),
        time(16, 30)
    ]
)
def test_valid_interview_time(
    valid_booking,
    valid_time
):

    valid_booking["interview_time"] = valid_time

    booking = InterviewCreate(**valid_booking)

    assert booking.interview_time == valid_time


def test_timezone_aware_time_rejected(valid_booking):

    valid_booking["interview_time"] = (
        "11:00:00+05:45"
    )

    with pytest.raises(ValidationError):

        InterviewCreate(**valid_booking)
