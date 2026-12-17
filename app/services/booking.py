
from datetime import date, time, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.interview import Interview

from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE,
    WORK_START,
    WORK_END,
    SLOT_DURATION_MINUTES
)


class BookingConflictError(Exception):
    pass


def create_interview(
    db: Session,
    booking: InterviewCreate
) -> Interview:

    interview = Interview(
        candidate_name=booking.candidate_name,
        email=str(booking.email),
        interview_date=booking.interview_date,
        interview_time=booking.interview_time,
        status="scheduled"
    )

    try:

        db.add(interview)
        db.commit()

    except IntegrityError as exc:

        db.rollback()

        existing = db.scalar(
            select(Interview).where(
                Interview.interview_date == booking.interview_date,
                Interview.interview_time == booking.interview_time
            )
        )

        if existing is not None:
            raise BookingConflictError(
                "This interview slot is already booked."
            ) from exc

        raise

    except Exception:

        db.rollback()
        raise

    db.refresh(interview)

    return interview


def get_interview(
    db: Session,
    interview_id: int
) -> Interview | None:

    return db.get(Interview, interview_id)


def list_interviews(
    db: Session,
    skip: int = 0,
    limit: int = 100
) -> list[Interview]:

    if skip < 0:
        raise ValueError("Skip must not be negative.")

    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")

    statement = (
        select(Interview)
        .order_by(
            Interview.interview_date,
            Interview.interview_time,
            Interview.id
        )
        .offset(skip)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def get_available_slots(
    db: Session,
    interview_date: date
) -> list[time]:

    now = datetime.now(BOOKING_TIMEZONE)

    if interview_date < now.date():
        return []

    if interview_date.weekday() >= 5:
        return []

    statement = select(
        Interview.interview_time
    ).where(
        Interview.interview_date == interview_date
    )

    booked_slots = set(
        db.scalars(statement).all()
    )

    current = datetime.combine(
        interview_date,
        WORK_START,
        tzinfo=BOOKING_TIMEZONE
    )

    closing = datetime.combine(
        interview_date,
        WORK_END,
        tzinfo=BOOKING_TIMEZONE
    )

    duration = timedelta(
        minutes=SLOT_DURATION_MINUTES
    )

    available_slots = []

    while current + duration <= closing:

        slot = current.time()

        if current > now and slot not in booked_slots:
            available_slots.append(slot)

        current += duration

    return available_slots
