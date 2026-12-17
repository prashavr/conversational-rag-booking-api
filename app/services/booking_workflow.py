
from datetime import date, datetime, time

from pydantic import ValidationError

from app.schemas.booking_state import BookingState

from app.schemas.interview import (
    InterviewCreate,
    BOOKING_TIMEZONE
)

from app.services.booking_state import (
    get_booking_state,
    save_booking_state,
    clear_booking_state
)

from app.services.booking_intent import (
    is_booking_intent,
    is_cancel_intent,
    is_confirmation_intent
)


def parse_interview_date(message: str) -> date:

    return date.fromisoformat(message.strip())


def parse_interview_time(message: str) -> time:

    message = message.strip().upper()

    formats = (
        "%H:%M",
        "%H:%M:%S",
        "%I %p",
        "%I:%M %p",
        "%I%p",
        "%I:%M%p"
    )

    for time_format in formats:

        try:

            return datetime.strptime(
                message,
                time_format
            ).time()

        except ValueError:

            continue

    raise ValueError("Invalid interview time.")


def build_confirmation_message(
    state: BookingState
) -> str:

    return (
        "Please confirm your interview details:\n\n"
        f"Name: {state.candidate_name}\n"
        f"Email: {state.email}\n"
        f"Date: {state.interview_date}\n"
        f"Time: {state.interview_time.strftime('%I:%M %p')}\n"
        f"Timezone: {BOOKING_TIMEZONE}\n\n"
        "Reply 'confirm' to book your interview "
        "or 'cancel' to abandon the booking."
    )


async def handle_booking_message(
    session_id: str,
    message: str
) -> dict | None:

    message = message.strip()

    state = await get_booking_state(session_id)

    if state is None:

        if not is_booking_intent(message):

            return None

        state = BookingState()

        await save_booking_state(session_id, state)

        return {
            "answer": "What is your full name?",
            "booking_ready": False
        }

    if is_cancel_intent(message):

        await clear_booking_state(session_id)

        return {
            "answer": "Your booking request has been cancelled.",
            "booking_ready": False
        }

    if state.step == "candidate_name":

        if (
            len(message) < 2
            or len(message) > 100
            or not any(char.isalpha() for char in message)
            or any(char.isdigit() for char in message)
        ):

            return {
                "answer": "Please enter a valid full name.",
                "booking_ready": False
            }

        state.candidate_name = message
        state.step = "email"

        await save_booking_state(session_id, state)

        return {
            "answer": "What is your email address?",
            "booking_ready": False
        }

    if state.step == "email":

        try:

            validated = BookingState(email=message)

            state.email = validated.email

        except ValidationError:

            return {
                "answer": "Please enter a valid email address.",
                "booking_ready": False
            }

        state.step = "interview_date"

        await save_booking_state(session_id, state)

        return {
            "answer": (
                "Which date would you prefer? "
                "Please use YYYY-MM-DD format."
            ),
            "booking_ready": False
        }

    if state.step == "interview_date":

        try:

            selected_date = parse_interview_date(message)

            today = datetime.now(
                BOOKING_TIMEZONE
            ).date()

            if selected_date < today:

                raise ValueError("Past date.")

            if selected_date.weekday() >= 5:

                raise ValueError("Weekend.")

        except ValueError:

            return {
                "answer": (
                    "Please enter a valid weekday date "
                    "that is not in the past, "
                    "using YYYY-MM-DD format."
                ),
                "booking_ready": False
            }

        state.interview_date = selected_date
        state.step = "interview_time"

        await save_booking_state(session_id, state)

        return {
            "answer": (
                "What time would you prefer? "
                "Choose a 30-minute slot between "
                "9:00 AM and 4:30 PM Nepal time."
            ),
            "booking_ready": False
        }

    if state.step == "interview_time":

        try:

            selected_time = parse_interview_time(message)

            booking = InterviewCreate(
                candidate_name=state.candidate_name,
                email=state.email,
                interview_date=state.interview_date,
                interview_time=selected_time
            )

        except (ValueError, ValidationError):

            return {
                "answer": (
                    "That date or time is invalid. "
                    "Enter a valid future interview time "
                    "in a 30-minute slot between "
                    "9:00 AM and 4:30 PM, or reply "
                    "'cancel' to restart."
                ),
                "booking_ready": False
            }

        state.interview_time = booking.interview_time
        state.step = "confirmation"

        await save_booking_state(session_id, state)

        return {
            "answer": build_confirmation_message(state),
            "booking_ready": False
        }

    if state.step == "confirmation":

        if not is_confirmation_intent(message):

            return {
                "answer": (
                    "Please reply 'confirm' to proceed "
                    "or 'cancel' to abandon the booking."
                ),
                "booking_ready": False
            }

        if not state.is_complete():

            await clear_booking_state(session_id)

            return {
                "answer": (
                    "Booking information is incomplete. "
                    "Please start a new booking."
                ),
                "booking_ready": False
            }

        try:

            booking = InterviewCreate(
                candidate_name=state.candidate_name,
                email=state.email,
                interview_date=state.interview_date,
                interview_time=state.interview_time
            )

        except ValidationError:

            state.interview_time = None
            state.step = "interview_date"

            await save_booking_state(session_id, state)

            return {
                "answer": (
                    "Your selected schedule is no longer valid. "
                    "Please enter a new date in YYYY-MM-DD format."
                ),
                "booking_ready": False
            }

        return {
            "answer": "Booking details confirmed.",
            "booking_ready": True,
            "booking": booking
        }

    raise RuntimeError("Unknown booking state.")
