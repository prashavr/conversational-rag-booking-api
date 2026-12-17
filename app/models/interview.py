
from datetime import date, time, datetime, timezone

from sqlalchemy import (
    String,
    Date,
    Time,
    DateTime,
    UniqueConstraint,
    CheckConstraint
)

from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


class Interview(Base):

    __tablename__ = "interviews"

    __table_args__ = (
        UniqueConstraint(
            "interview_date",
            "interview_time",
            name="uq_interview_slot"
        ),
        CheckConstraint(
            "status IN ('scheduled', 'completed', 'cancelled')",
            name="ck_interview_status"
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True,
        autoincrement=True
    )

    candidate_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    email: Mapped[str] = mapped_column(
        String(254),
        nullable=False,
        index=True
    )

    interview_date: Mapped[date] = mapped_column(
        Date,
        nullable=False
    )

    interview_time: Mapped[time] = mapped_column(
        Time,
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="scheduled"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(
            timezone.utc
        ).replace(tzinfo=None)
    )
