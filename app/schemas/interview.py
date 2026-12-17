
from datetime import date, time, datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    ConfigDict,
    field_validator,
    model_validator
)


BOOKING_TIMEZONE = ZoneInfo("Asia/Kathmandu")

WORK_START = time(9, 0)
WORK_END = time(17, 0)
SLOT_DURATION_MINUTES = 30


class InterviewCreate(BaseModel):

    candidate_name: str = Field(
        min_length=2,
        max_length=100
    )

    email: EmailStr = Field(max_length=254)

    interview_date: date

    interview_time: time

    @field_validator("candidate_name", mode="before")
    @classmethod
    def validate_name(cls, value):

        if isinstance(value, str):
            return " ".join(value.split())

        return value

    @model_validator(mode="after")
    def validate_schedule(self):

        if self.interview_time.tzinfo is not None:
            raise ValueError(
                "Provide interview time in local time without a timezone."
            )

        if self.interview_date.weekday() >= 5:
            raise ValueError(
                "Interviews are available Monday to Friday only."
            )

        if not WORK_START <= self.interview_time < WORK_END:
            raise ValueError(
                "Interview time must be between 9 AM and 5 PM."
            )

        if (
            self.interview_time.minute % SLOT_DURATION_MINUTES != 0
            or self.interview_time.second != 0
            or self.interview_time.microsecond != 0
        ):
            raise ValueError(
                "Interviews must start at 30-minute intervals."
            )

        scheduled_at = datetime.combine(
            self.interview_date,
            self.interview_time,
            tzinfo=BOOKING_TIMEZONE
        )

        if scheduled_at <= datetime.now(BOOKING_TIMEZONE):
            raise ValueError(
                "Interview must be scheduled in the future."
            )

        return self


class InterviewResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int
    candidate_name: str
    email: EmailStr
    interview_date: date
    interview_time: time

    status: Literal[
        "scheduled",
        "completed",
        "cancelled"
    ]

    created_at: datetime
class InterviewAvailabilityResponse(BaseModel):

    interview_date: date
    timezone: str
    slot_duration_minutes: int
    available_slots: list[time]