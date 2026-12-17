
import asyncio

from app.db.database import SessionLocal

from app.schemas.interview import (
    InterviewCreate,
    InterviewResponse
)

from app.services.booking import (
    create_interview,
    get_available_slots,
    BookingConflictError
)

from app.services.booking_state import (
    get_booking_state,
    save_booking_state,
    clear_booking_state
)


def execute_booking(
    booking: InterviewCreate
) -> InterviewResponse:

    with SessionLocal() as db:

        interview = create_interview(db, booking)

        return InterviewResponse.model_validate(
            interview
        )


def retrieve_available_times(interview_date):

    with SessionLocal() as db:

        return get_available_slots(
            db,
            interview_date
        )


async def finalize_booking(
    session_id: str,
    booking: InterviewCreate
) -> dict:

    state = await get_booking_state(session_id)

    if (
        state is None
        or state.step != "confirmation"
        or not state.is_complete()
    ):

        return {
            "answer": (
                "Your booking session has expired "
                "or is incomplete. Please start again."
            ),
            "booking_success": False,
            "booking": None
        }

    expected_booking = InterviewCreate(
        candidate_name=state.candidate_name,
        email=state.email,
        interview_date=state.interview_date,
        interview_time=state.interview_time
    )

    if expected_booking != booking:

        return {
            "answer": (
                "Booking details have changed. "
                "Please confirm your latest details."
            ),
            "booking_success": False,
            "booking": None
        }

    try:

        interview = await asyncio.to_thread(
            execute_booking,
            booking
        )

    except BookingConflictError:

        slots = await asyncio.to_thread(
            retrieve_available_times,
            booking.interview_date
        )

        state.interview_time = None

        if slots:

            state.step = "interview_time"

            available_times = ", ".join(
                slot.strftime("%I:%M %p")
                for slot in slots
            )

            answer = (
                "That interview slot is already booked.\n\n"
                f"Available times: {available_times}\n\n"
                "Please choose another time."
            )

        else:

            state.interview_date = None
            state.step = "interview_date"

            answer = (
                "No interview slots remain on that date. "
                "Please choose another date "
                "using YYYY-MM-DD format."
            )

        await save_booking_state(
            session_id,
            state
        )

        return {
            "answer": answer,
            "booking_success": False,
            "booking": None
        }

    await clear_booking_state(session_id)

    return {
        "answer": (
            "Your interview has been successfully booked!\n\n"
            f"Booking ID: {interview.id}\n"
            f"Name: {interview.candidate_name}\n"
            f"Email: {interview.email}\n"
            f"Date: {interview.interview_date}\n"
            f"Time: {interview.interview_time.strftime('%I:%M %p')}\n"
            "Timezone: Asia/Kathmandu\n"
            f"Status: {interview.status}"
        ),
        "booking_success": True,
        "booking": interview.model_dump(mode="json")
    }
