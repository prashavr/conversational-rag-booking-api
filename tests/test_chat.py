
from uuid import uuid4
from unittest.mock import AsyncMock

import httpx
import pytest

from fastapi.testclient import TestClient
from redis.exceptions import (
    ConnectionError as RedisConnectionError,
    TimeoutError as RedisTimeoutError
)

from app.main import app
from app.routers import chat


client = TestClient(app)

SESSION_ID = str(uuid4())


@pytest.fixture
def mock_conversation(monkeypatch):

    mock = AsyncMock(
        return_value={
            "session_id": SESSION_ID,
            "question": "What is FastAPI?",
            "rewritten_question": "What is FastAPI?",
            "answer": "FastAPI is a Python framework. [Source 1]",
            "sources": [
                {
                    "source_number": 1,
                    "document_id": "doc-001",
                    "filename": "sample.txt",
                    "chunk_index": 0,
                    "score": 0.85,
                    "text": "FastAPI is a Python framework."
                }
            ]
        }
    )

    monkeypatch.setattr(
        chat,
        "conversational_answer",
        mock
    )

    return mock


def test_successful_chat(mock_conversation):

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == SESSION_ID
    assert data["question"] == "What is FastAPI?"
    assert data["rewritten_question"] == "What is FastAPI?"
    assert len(data["sources"]) == 1

    mock_conversation.assert_awaited_once_with(
        question="What is FastAPI?",
        session_id=None
    )


def test_explicit_null_session(mock_conversation):

    response = client.post(
        "/chat",
        json={
            "question": "What is FastAPI?",
            "session_id": None
        }
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == SESSION_ID

    mock_conversation.assert_awaited_once_with(
        question="What is FastAPI?",
        session_id=None
    )


def test_existing_session(mock_conversation):

    response = client.post(
        "/chat",
        json={
            "question": "What is FastAPI?",
            "session_id": SESSION_ID
        }
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == SESSION_ID

    mock_conversation.assert_awaited_once_with(
        question="What is FastAPI?",
        session_id=SESSION_ID
    )


def test_follow_up_question(mock_conversation):

    mock_conversation.return_value.update({
        "question": "How many engineers are on his team?",
        "rewritten_question": (
            "How many engineers are on Project Aurora's team?"
        ),
        "answer": "Seven engineers. [Source 1]",
        "sources": [
            {
                "source_number": 1,
                "document_id": "doc-002",
                "filename": "aurora.txt",
                "chunk_index": 0,
                "score": 0.85,
                "text": (
                    "Project Aurora's development team "
                    "consists of seven engineers."
                )
            }
        ]
    })

    response = client.post(
        "/chat",
        json={
            "question": "How many engineers are on his team?",
            "session_id": SESSION_ID
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == SESSION_ID
    assert data["question"] == (
        "How many engineers are on his team?"
    )
    assert "Project Aurora" in data["rewritten_question"]
    assert data["answer"] == "Seven engineers. [Source 1]"
    assert len(data["sources"]) == 1

    mock_conversation.assert_awaited_once_with(
        question="How many engineers are on his team?",
        session_id=SESSION_ID
    )


@pytest.mark.parametrize(
    "question",
    ["", "   ", "x" * 1001]
)
def test_invalid_question(question, mock_conversation):

    response = client.post(
        "/chat",
        json={"question": question}
    )

    assert response.status_code == 422

    mock_conversation.assert_not_called()


def test_missing_question(mock_conversation):

    response = client.post("/chat", json={})

    assert response.status_code == 422

    mock_conversation.assert_not_called()


@pytest.mark.parametrize(
    "session_id",
    ["invalid-session", "", "12345"]
)
def test_invalid_session_id(
    session_id,
    mock_conversation
):

    response = client.post(
        "/chat",
        json={
            "question": "What is FastAPI?",
            "session_id": session_id
        }
    )

    assert response.status_code == 422

    mock_conversation.assert_not_called()


def test_question_whitespace(mock_conversation):

    response = client.post(
        "/chat",
        json={
            "question": "  What is FastAPI?  "
        }
    )

    assert response.status_code == 200

    mock_conversation.assert_awaited_once_with(
        question="What is FastAPI?",
        session_id=None
    )


def test_no_context_response(mock_conversation):

    mock_conversation.return_value.update({
        "answer": (
            "I don't have enough information in the "
            "uploaded documents to answer this question."
        ),
        "sources": []
    })

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert "enough information" in response.json()["answer"]


def test_embedding_token_limit(mock_conversation):

    mock_conversation.side_effect = ValueError(
        "Question exceeds the embedding token limit."
    )

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Question exceeds the embedding token limit."
    )


def test_http_dependency_timeout(mock_conversation):

    mock_conversation.side_effect = httpx.ReadTimeout(
        "Ollama timed out"
    )

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 504


def test_http_dependency_unavailable(mock_conversation):

    mock_conversation.side_effect = httpx.ConnectError(
        "Dependency unavailable"
    )

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 503


def test_redis_connection_failure(mock_conversation):

    mock_conversation.side_effect = RedisConnectionError(
        "Redis unavailable"
    )

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The chat service is temporarily unavailable."
    )


def test_redis_timeout(mock_conversation):

    mock_conversation.side_effect = RedisTimeoutError(
        "Redis timed out"
    )

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 504
    assert response.json()["detail"] == (
        "The chat service timed out."
    )


def test_unexpected_failure(mock_conversation):

    mock_conversation.side_effect = RuntimeError(
        "Unexpected internal failure"
    )

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to generate an answer."
    )


def test_invalid_response_structure(mock_conversation):

    mock_conversation.return_value = {
        "answer": "Incomplete response"
    }

    response = client.post(
        "/chat",
        json={"question": "Valid question"}
    )

    assert response.status_code == 500

def test_rag_response_fields(mock_conversation):

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "rag"
    assert data["booking_success"] is None
    assert data["booking"] is None


def test_booking_mode_response(mock_conversation):

    mock_conversation.return_value.update({
        "question": "I want to book an interview",
        "rewritten_question": (
            "I want to book an interview"
        ),
        "answer": "What is your full name?",
        "sources": [],
        "mode": "booking",
        "booking_success": None,
        "booking": None
    })

    response = client.post(
        "/chat",
        json={
            "question": "I want to book an interview"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "booking"
    assert data["sources"] == []
    assert data["booking_success"] is None
    assert data["booking"] is None


def test_successful_booking_response(mock_conversation):

    mock_conversation.return_value.update({
        "question": "confirm",
        "rewritten_question": "confirm",
        "answer": "Interview successfully booked.",
        "sources": [],
        "mode": "booking",
        "booking_success": True,
        "booking": {
            "id": 1,
            "candidate_name": "Alex Smith",
            "email": "alex@example.com",
            "interview_date": "2030-01-07",
            "interview_time": "11:00:00",
            "status": "scheduled",
            "created_at": "2026-12-17T10:00:00"
        }
    })

    response = client.post(
        "/chat",
        json={
            "question": "confirm",
            "session_id": SESSION_ID
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "booking"
    assert data["booking_success"] is True
    assert data["booking"]["id"] == 1
    assert data["booking"]["status"] == "scheduled"
    assert data["sources"] == []


def test_booking_conflict_response(mock_conversation):

    mock_conversation.return_value.update({
        "question": "confirm",
        "rewritten_question": "confirm",
        "answer": "Slot occupied. Try another time.",
        "sources": [],
        "mode": "booking",
        "booking_success": False,
        "booking": None
    })

    response = client.post(
        "/chat",
        json={
            "question": "confirm",
            "session_id": SESSION_ID
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "booking"
    assert data["booking_success"] is False
    assert data["booking"] is None
