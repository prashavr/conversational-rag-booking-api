
import asyncio

import httpx
import pytest

from app.services import llm


def mock_ollama(monkeypatch, handler):
    original_client = httpx.AsyncClient

    def create_client(*args, **kwargs):
        return original_client(
            *args,
            transport=httpx.MockTransport(handler),
            **kwargs
        )

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        create_client
    )


def test_successful_generation(monkeypatch):
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/generate"

        return httpx.Response(
            200,
            json={"response": "Generated answer."}
        )

    mock_ollama(monkeypatch, handler)

    answer = asyncio.run(
        llm.generate_answer("Explain RAG.")
    )

    assert answer == "Generated answer."


def test_empty_prompt():
    with pytest.raises(
        ValueError,
        match="Prompt must not be empty"
    ):
        asyncio.run(llm.generate_answer(""))


def test_whitespace_prompt():
    with pytest.raises(ValueError):
        asyncio.run(llm.generate_answer("   "))


def test_empty_response(monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={"response": ""}
        )

    mock_ollama(monkeypatch, handler)

    with pytest.raises(
        RuntimeError,
        match="LLM returned an empty response"
    ):
        asyncio.run(
            llm.generate_answer("Explain RAG.")
        )


def test_http_error(monkeypatch):
    def handler(request):
        return httpx.Response(
            500,
            json={"error": "Internal server error"}
        )

    mock_ollama(monkeypatch, handler)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            llm.generate_answer("Explain RAG.")
        )


def test_connection_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError(
            "Ollama is unavailable",
            request=request
        )

    mock_ollama(monkeypatch, handler)

    with pytest.raises(httpx.ConnectError):
        asyncio.run(
            llm.generate_answer("Explain RAG.")
        )


def test_timeout(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout(
            "Generation timed out",
            request=request
        )

    mock_ollama(monkeypatch, handler)

    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(
            llm.generate_answer("Explain RAG.")
        )
