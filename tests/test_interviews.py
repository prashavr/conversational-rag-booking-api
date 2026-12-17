
from datetime import datetime, timedelta

import pytest

from fastapi.testclient import TestClient

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.database import Base, get_db
from app.models import Interview
from app.schemas.interview import BOOKING_TIMEZONE


@pytest.fixture
def client():

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )

    Base.metadata.create_all(bind=engine)

    TestSession = sessionmaker(bind=engine)

    def override_get_db():

        with TestSession() as db:

            yield db

    app.dependency_overrides[get_db] = override_get_db

    try:

        yield TestClient(app)

    finally:

        app.dependency_overrides.pop(get_db, None)

        engine.dispose()


@pytest.fixture
def future_date():

    selected_date = (
        datetime.now(BOOKING_TIMEZONE).date()
        + timedelta(days=1)
    )

    while selected_date.weekday() >= 5:

        selected_date += timedelta(days=1)

    return selected_date


@pytest.fixture
def booking_payload(future_date):

    return {
        "candidate_name": "Alex Smith",
        "email": "alex@example.com",
        "interview_date": str(future_date),
        "interview_time": "11:00:00"
    }


def test_create_interview(client, booking_payload):

    response = client.post(
        "/interviews",
        json=booking_payload
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] > 0
    assert data["candidate_name"] == "Alex Smith"
    assert data["email"] == "alex@example.com"
    assert data["status"] == "scheduled"
    assert data["interview_date"] == (
        booking_payload["interview_date"]
    )
    assert data["interview_time"] == "11:00:00"


def test_duplicate_booking(client, booking_payload):

    first = client.post(
        "/interviews",
        json=booking_payload
    )

    assert first.status_code == 201

    duplicate = client.post(
        "/interviews",
        json=booking_payload
    )

    assert duplicate.status_code == 409

    assert duplicate.json()["detail"] == (
        "This interview slot is already booked."
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("candidate_name", ""),
        ("email", "invalid-email"),
        ("interview_time", "10:15:00"),
        ("interview_time", "18:00:00"),
        ("interview_date", "invalid-date")
    ]
)
def test_invalid_booking(
    client,
    booking_payload,
    field,
    value
):

    booking_payload[field] = value

    response = client.post(
        "/interviews",
        json=booking_payload
    )

    assert response.status_code == 422


def test_missing_booking_field(client, booking_payload):

    del booking_payload["email"]

    response = client.post(
        "/interviews",
        json=booking_payload
    )

    assert response.status_code == 422


def test_empty_interview_list(client):

    response = client.get("/interviews")

    assert response.status_code == 200
    assert response.json() == []


def test_list_interviews(client, booking_payload):

    created = client.post(
        "/interviews",
        json=booking_payload
    )

    assert created.status_code == 201

    response = client.get("/interviews")

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["candidate_name"] == "Alex Smith"


def test_get_interview_by_id(client, booking_payload):

    created = client.post(
        "/interviews",
        json=booking_payload
    )

    assert created.status_code == 201

    interview_id = created.json()["id"]

    response = client.get(
        f"/interviews/{interview_id}"
    )

    assert response.status_code == 200
    assert response.json()["id"] == interview_id


def test_missing_interview(client):

    response = client.get("/interviews/999999")

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Interview not found."
    )


@pytest.mark.parametrize("interview_id", [0, -1, "abc"])
def test_invalid_interview_id(client, interview_id):

    response = client.get(
        f"/interviews/{interview_id}"
    )

    assert response.status_code == 422


def test_available_slots(client, future_date):

    response = client.get(
        "/interviews/availability",
        params={"interview_date": str(future_date)}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["timezone"] == "Asia/Kathmandu"
    assert data["slot_duration_minutes"] == 30
    assert len(data["available_slots"]) == 16


def test_booked_slot_unavailable(
    client,
    booking_payload
):

    created = client.post(
        "/interviews",
        json=booking_payload
    )

    assert created.status_code == 201

    response = client.get(
        "/interviews/availability",
        params={
            "interview_date": (
                booking_payload["interview_date"]
            )
        }
    )

    assert response.status_code == 200

    slots = response.json()["available_slots"]

    assert len(slots) == 15
    assert "11:00:00" not in slots


def test_invalid_availability_date(client):

    response = client.get(
        "/interviews/availability",
        params={"interview_date": "invalid-date"}
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"skip": -1},
        {"limit": 0},
        {"limit": 101}
    ]
)
def test_invalid_pagination(client, params):

    response = client.get(
        "/interviews",
        params=params
    )

    assert response.status_code == 422


def test_interview_pagination(client, booking_payload):

    for hour in [9, 10, 11]:

        payload = booking_payload.copy()

        payload["interview_time"] = (
            f"{hour:02d}:00:00"
        )

        response = client.post(
            "/interviews",
            json=payload
        )

        assert response.status_code == 201

    response = client.get(
        "/interviews",
        params={"skip": 1, "limit": 1}
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["interview_time"] == "10:00:00"
