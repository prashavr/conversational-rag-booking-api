
import logging

from datetime import date

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Path,
    status
)

from sqlalchemy.orm import Session

from app.db.database import get_db

from app.schemas.interview import (
    InterviewCreate,
    InterviewResponse,
    InterviewAvailabilityResponse,
    BOOKING_TIMEZONE,
    SLOT_DURATION_MINUTES
)

from app.services.booking import (
    create_interview,
    get_interview,
    list_interviews,
    get_available_slots,
    BookingConflictError
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/interviews",
    tags=["Interviews"]
)


@router.post(
    "",
    response_model=InterviewResponse,
    status_code=status.HTTP_201_CREATED
)
def book_interview(
    booking: InterviewCreate,
    db: Session = Depends(get_db)
):

    try:

        return create_interview(db, booking)

    except BookingConflictError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc

    except Exception:

        logger.exception("Interview booking failed.")

        raise HTTPException(
            status_code=500,
            detail="Failed to create interview booking."
        )


@router.get(
    "",
    response_model=list[InterviewResponse]
)
def retrieve_interviews(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=100),
    db: Session = Depends(get_db)
):

    return list_interviews(
        db,
        skip=skip,
        limit=limit
    )


@router.get(
    "/availability",
    response_model=InterviewAvailabilityResponse
)
def retrieve_availability(
    interview_date: date,
    db: Session = Depends(get_db)
):

    slots = get_available_slots(
        db,
        interview_date
    )

    return InterviewAvailabilityResponse(
        interview_date=interview_date,
        timezone=str(BOOKING_TIMEZONE),
        slot_duration_minutes=SLOT_DURATION_MINUTES,
        available_slots=slots
    )


@router.get(
    "/{interview_id}",
    response_model=InterviewResponse
)
def retrieve_interview(
    interview_id: int = Path(gt=0),
    db: Session = Depends(get_db)
):

    interview = get_interview(
        db,
        interview_id
    )

    if interview is None:

        raise HTTPException(
            status_code=404,
            detail="Interview not found."
        )

    return interview
