
from datetime import date, time
from typing import Literal

from pydantic import BaseModel, Field, EmailStr


BookingStep = Literal[
    "candidate_name",
    "email",
    "interview_date",
    "interview_time",
    "confirmation"
]


class BookingState(BaseModel):

    step: BookingStep = "candidate_name"

    candidate_name: str | None = Field(
        default=None,
        min_length=2,
        max_length=100
    )

    email: EmailStr | None = None

    interview_date: date | None = None

    interview_time: time | None = None

    def is_complete(self) -> bool:

        return all(
            value is not None
            for value in (
                self.candidate_name,
                self.email,
                self.interview_date,
                self.interview_time
            )
        )
