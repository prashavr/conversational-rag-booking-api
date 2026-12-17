
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services import memory
from app.core.config import settings


@pytest.fixture
def mock_redis(monkeypatch):

    client = MagicMock()

    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)

    client.lrange = AsyncMock(return_value=[])
    client.delete = AsyncMock(return_value=1)

    pipeline = MagicMock()

    pipeline.__aenter__ = AsyncMock(return_value=pipeline)
    pipeline.__aexit__ = AsyncMock(return_value=False)
    pipeline.execute = AsyncMock(return_value=[2, True, True])

    client.pipeline.return_value = pipeline

    monkeypatch.setattr(
        memory,
        "get_redis_client",
        lambda: client
    )

    return client, pipeline


def test_session_key():
    key = memory.get_session_key("session-001")

    assert key == "rag:session:session-001"


@pytest.mark.parametrize("session_id", ["", "   "])
def test_invalid_session_id(session_id):
    with pytest.raises(
        ValueError,
        match="Session ID must not be empty"
    ):
        memory.get_session_key(session_id)


def test_get_empty_history(mock_redis):
    client, _ = mock_redis

    history = asyncio.run(
        memory.get_history("session-001")
    )

    assert history == []

    client.lrange.assert_awaited_once_with(
        "rag:session:session-001",
        0,
        -1
    )


def test_get_existing_history(mock_redis):
    client, _ = mock_redis

    messages = [
        {"role": "user", "content": "What is FastAPI?"},
        {"role": "assistant", "content": "A Python framework."}
    ]

    client.lrange.return_value = [
        json.dumps(message)
        for message in messages
    ]

    history = asyncio.run(
        memory.get_history("session-001")
    )

    assert history == messages


def test_save_conversation(mock_redis):
    client, pipeline = mock_redis

    asyncio.run(
        memory.save_conversation(
            "session-001",
            "What is FastAPI?",
            "A Python framework."
        )
    )

    client.pipeline.assert_called_once_with(
        transaction=True
    )

    pipeline.rpush.assert_called_once_with(
        "rag:session:session-001",
        json.dumps({
            "role": "user",
            "content": "What is FastAPI?"
        }),
        json.dumps({
            "role": "assistant",
            "content": "A Python framework."
        })
    )

    pipeline.ltrim.assert_called_once_with(
        "rag:session:session-001",
        -settings.REDIS_MAX_HISTORY,
        -1
    )

    pipeline.expire.assert_called_once_with(
        "rag:session:session-001",
        settings.REDIS_SESSION_TTL
    )

    pipeline.execute.assert_awaited_once()


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(mock_redis, question):
    client, _ = mock_redis

    with pytest.raises(
        ValueError,
        match="Question must not be empty"
    ):
        asyncio.run(
            memory.save_conversation(
                "session-001",
                question,
                "Valid answer"
            )
        )

    client.pipeline.assert_not_called()


@pytest.mark.parametrize("answer", ["", "   "])
def test_empty_answer(mock_redis, answer):
    client, _ = mock_redis

    with pytest.raises(
        ValueError,
        match="Answer must not be empty"
    ):
        asyncio.run(
            memory.save_conversation(
                "session-001",
                "Valid question",
                answer
            )
        )

    client.pipeline.assert_not_called()


def test_clear_existing_history(mock_redis):
    client, _ = mock_redis

    deleted = asyncio.run(
        memory.clear_history("session-001")
    )

    assert deleted is True

    client.delete.assert_awaited_once_with(
        "rag:session:session-001"
    )


def test_clear_nonexistent_history(mock_redis):
    client, _ = mock_redis

    client.delete.return_value = 0

    deleted = asyncio.run(
        memory.clear_history("session-001")
    )

    assert deleted is False


def test_separate_session_keys():
    key_a = memory.get_session_key("session-a")
    key_b = memory.get_session_key("session-b")

    assert key_a != key_b


def test_redis_read_failure(mock_redis):
    client, _ = mock_redis

    client.lrange.side_effect = ConnectionError(
        "Redis unavailable"
    )

    with pytest.raises(
        ConnectionError,
        match="Redis unavailable"
    ):
        asyncio.run(
            memory.get_history("session-001")
        )


def test_redis_write_failure(mock_redis):
    _, pipeline = mock_redis

    pipeline.execute.side_effect = ConnectionError(
        "Redis write failed"
    )

    with pytest.raises(
        ConnectionError,
        match="Redis write failed"
    ):
        asyncio.run(
            memory.save_conversation(
                "session-001",
                "Valid question",
                "Valid answer"
            )
        )
