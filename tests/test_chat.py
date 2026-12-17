
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import chat
from app.services.prompt import NO_CONTEXT_ANSWER


client = TestClient(app)


@pytest.fixture
def mock_rag(monkeypatch):
    mock = AsyncMock(
        return_value={
            "question": "What is FastAPI?",
            "answer": "FastAPI is a framework. [Source 1]",
            "sources": [
                {
                    "source_number": 1,
                    "document_id": "doc-001",
                    "filename": "sample.txt",
                    "chunk_index": 0,
                    "score": 0.85,
                    "text": "FastAPI is a framework."
                }
            ]
        }
    )

    monkeypatch.setattr(chat, "answer_question", mock)

    return mock


def test_successful_chat(mock_rag):
    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "What is FastAPI?"
    assert "[Source 1]" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "sample.txt"

    mock_rag.assert_awaited_once_with("What is FastAPI?")


@pytest.mark.parametrize("question", ["", "   ", "a" * 1001])
def test_invalid_question(mock_rag, question):
    response = client.post(
        "/chat",
        json={"question": question}
    )

    assert response.status_code == 422

    mock_rag.assert_not_called()


def test_missing_question(mock_rag):
    response = client.post("/chat", json={})

    assert response.status_code == 422

    mock_rag.assert_not_called()


def test_question_whitespace_removed(mock_rag):
    response = client.post(
        "/chat",
        json={"question": "  What is FastAPI?  "}
    )

    assert response.status_code == 200

    mock_rag.assert_awaited_once_with("What is FastAPI?")


def test_no_relevant_context(mock_rag):
    mock_rag.return_value = {
        "question": "Unknown topic",
        "answer": NO_CONTEXT_ANSWER,
        "sources": []
    }

    response = client.post(
        "/chat",
        json={"question": "Unknown topic"}
    )

    assert response.status_code == 200
    assert response.json()["answer"] == NO_CONTEXT_ANSWER
    assert response.json()["sources"] == []


def test_embedding_token_limit(mock_rag):
    mock_rag.side_effect = ValueError(
        "Question exceeds the embedding token limit."
    )

    response = client.post(
        "/chat",
        json={"question": "Long question"}
    )

    assert response.status_code == 422


def test_dependency_timeout(mock_rag):
    mock_rag.side_effect = httpx.ReadTimeout(
        "Request timed out"
    )

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 504
    assert response.json()["detail"] == (
        "The chat service timed out."
    )


def test_dependency_unavailable(mock_rag):
    mock_rag.side_effect = httpx.ConnectError(
        "Ollama unavailable"
    )

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 503


def test_unexpected_error(mock_rag):
    mock_rag.side_effect = RuntimeError(
        "Unexpected internal error"
    )

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to generate an answer."
    )


def test_invalid_response_structure(mock_rag):
    mock_rag.return_value = {
        "question": "What is FastAPI?"
    }

    response = client.post(
        "/chat",
        json={"question": "What is FastAPI?"}
    )

    assert response.status_code == 500
