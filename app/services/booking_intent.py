
import re


BOOKING_PATTERNS = (
    r"^(?:please\s+)?(?:book|schedule|arrange|reserve|set up)\s+(?:(?:an?|my|the)\s+)?interview\b",
    r"\b(?:i want to|i would like to|i'd like to|i need to|i wish to)\s+(?:book|schedule|arrange|reserve|set up)\s+(?:(?:an?|my|the)\s+)?interview\b",
    r"^(?:can|could|may)\s+(?:i|you|we)\s+(?:please\s+)?(?:book|schedule|arrange|reserve|set up)\s+(?:(?:an?|my|the)\s+)?interview\b",
    r"^(?:interview booking|book interview|schedule interview)[.!?]?$",
)


CANCEL_COMMANDS = {
    "cancel",
    "cancel booking",
    "cancel interview booking",
    "stop booking",
    "never mind",
    "nevermind",
    "abort"
}


CONFIRM_COMMANDS = {
    "yes",
    "confirm",
    "yes confirm",
    "yes please",
    "confirm booking",
    "yes book it",
    "proceed"
}


def normalize_message(message: str) -> str:

    message = message.casefold().strip()

    message = message.replace("’", "'")

    return " ".join(message.split())


def is_booking_intent(message: str) -> bool:

    normalized = normalize_message(message)

    return any(
        re.search(pattern, normalized)
        for pattern in BOOKING_PATTERNS
    )


def is_cancel_intent(message: str) -> bool:

    normalized = normalize_message(message)

    normalized = normalized.rstrip(".!?")

    return normalized in CANCEL_COMMANDS


def is_confirmation_intent(message: str) -> bool:

    normalized = normalize_message(message)

    normalized = normalized.replace(",", " ")

    normalized = " ".join(normalized.split())

    normalized = normalized.rstrip(".!?")

    return normalized in CONFIRM_COMMANDS
