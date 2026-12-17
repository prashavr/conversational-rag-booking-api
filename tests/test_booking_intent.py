
import pytest

from app.services.booking_intent import (
    normalize_message,
    is_booking_intent,
    is_cancel_intent,
    is_confirmation_intent
)


@pytest.mark.parametrize(
    "message",
    [
        "I want to book an interview",
        "Can I schedule an interview?",
        "I'd like to arrange an interview",
        "Please book an interview",
        "Schedule my interview",
        "I need to book an interview",
        "Could you book an interview?",
        "BOOK AN INTERVIEW",
        "Interview booking"
    ]
)
def test_booking_intent(message):

    assert is_booking_intent(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "What is FastAPI?",
        "Who manages Project Aurora?",
        "What is the interview process?",
        "How long does an interview take?",
        "What are the interview requirements?",
        "How do I book an interview?",
        "I don't want to book an interview",
        "What is interview scheduling?",
        ""
    ]
)
def test_non_booking_intent(message):

    assert is_booking_intent(message) is False


@pytest.mark.parametrize(
    "message",
    [
        "cancel",
        "Cancel booking",
        "Never mind",
        "stop booking",
        "abort"
    ]
)
def test_cancel_intent(message):

    assert is_cancel_intent(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "How do I cancel an interview?",
        "Do not cancel",
        "What happens if I cancel?"
    ]
)
def test_non_cancel_intent(message):

    assert is_cancel_intent(message) is False


@pytest.mark.parametrize(
    "message",
    [
        "yes",
        "confirm",
        "Yes, confirm.",
        "Confirm booking",
        "Proceed",
        "YES PLEASE"
    ]
)
def test_confirmation_intent(message):

    assert is_confirmation_intent(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "no",
        "not yet",
        "do not confirm",
        "maybe",
        "yes but change the date",
        ""
    ]
)
def test_non_confirmation_intent(message):

    assert is_confirmation_intent(message) is False


def test_message_normalization():

    assert normalize_message(
        "  I WANT   TO BOOK AN INTERVIEW  "
    ) == "i want to book an interview"


def test_apostrophe_normalization():

    assert normalize_message(
        "I’d like to book an interview"
    ) == "i'd like to book an interview"
