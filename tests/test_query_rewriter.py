
import asyncio
from unittest.mock import AsyncMock

import pytest

from app.services import query_rewriter


@pytest.fixture
def history():
    return [
        {
            "role": "user",
            "content": "Who manages Project Aurora?"
        },
        {
            "role": "assistant",
            "content": "Alex Morgan manages Project Aurora."
        }
    ]


@pytest.fixture
def mock_llm(monkeypatch):
    mock = AsyncMock(
        return_value=(
            "How many engineers are on "
            "Alex Morgan's Project Aurora team?"
        )
    )

    monkeypatch.setattr(
        query_rewriter,
        "generate_answer",
        mock
    )

    return mock


def test_successful_rewrite(history, mock_llm):
    result = asyncio.run(
        query_rewriter.rewrite_question(
            "How many engineers are on his team?",
            history
        )
    )

    assert "Alex Morgan" in result
    assert "Project Aurora" in result

    mock_llm.assert_awaited_once()

    prompt = mock_llm.call_args.args[0]

    assert "Who manages Project Aurora?" in prompt
    assert "How many engineers are on his team?" in prompt


def test_no_history(mock_llm):
    result = asyncio.run(
        query_rewriter.rewrite_question(
            "What is FastAPI?",
            []
        )
    )

    assert result == "What is FastAPI?"

    mock_llm.assert_not_called()


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(question, mock_llm):
    with pytest.raises(
        ValueError,
        match="Question must not be empty"
    ):
        asyncio.run(
            query_rewriter.rewrite_question(
                question,
                []
            )
        )

    mock_llm.assert_not_called()


def test_long_question(mock_llm):
    with pytest.raises(
        ValueError,
        match="Question is too long"
    ):
        asyncio.run(
            query_rewriter.rewrite_question(
                "x" * (
                    query_rewriter.MAX_QUESTION_CHARS + 1
                ),
                []
            )
        )

    mock_llm.assert_not_called()


def test_whitespace_normalization(mock_llm):
    result = asyncio.run(
        query_rewriter.rewrite_question(
            "  What is FastAPI?  ",
            []
        )
    )

    assert result == "What is FastAPI?"


def test_remove_surrounding_quotes(history, mock_llm):
    mock_llm.return_value = (
        '"Who manages Project Aurora?"'
    )

    result = asyncio.run(
        query_rewriter.rewrite_question(
            "Who manages it?",
            history
        )
    )

    assert result == "Who manages Project Aurora?"


def test_empty_rewritten_question(history, mock_llm):
    mock_llm.return_value = '""'

    result = asyncio.run(
        query_rewriter.rewrite_question(
            "Who manages it?",
            history
        )
    )

    assert result == "Who manages it?"


def test_oversized_rewritten_question(history, mock_llm):
    mock_llm.return_value = "x" * (
        query_rewriter.MAX_QUESTION_CHARS + 1
    )

    result = asyncio.run(
        query_rewriter.rewrite_question(
            "Who manages it?",
            history
        )
    )

    assert result == "Who manages it?"


def test_history_message_limit():
    messages = [
        {
            "role": "user",
            "content": f"History message {i:02d}"
        }
        for i in range(10)
    ]

    prompt = query_rewriter.build_rewrite_prompt(
        "Explain it.",
        messages
    )

    assert "History message 00" not in prompt
    assert "History message 03" not in prompt
    assert "History message 04" in prompt
    assert "History message 09" in prompt


def test_history_character_limit():
    messages = [
        {
            "role": "user",
            "content": "x" * 4000
        },
        {
            "role": "assistant",
            "content": "Recent valid answer."
        }
    ]

    prompt = query_rewriter.build_rewrite_prompt(
        "Explain it.",
        messages
    )

    assert "Recent valid answer." in prompt
    assert "x" * 4000 not in prompt


def test_invalid_history_messages():
    messages = [
        {
            "role": "system",
            "content": "Invalid system instruction."
        },
        {
            "role": "user",
            "content": "   "
        },
        {
            "role": "assistant",
            "content": None
        },
        {
            "role": "user",
            "content": "Valid previous question."
        }
    ]

    prompt = query_rewriter.build_rewrite_prompt(
        "Explain it.",
        messages
    )

    assert "Invalid system instruction." not in prompt
    assert "Valid previous question." in prompt
    assert '"content": null' not in prompt


def test_rewrite_prompt_instructions(history):
    prompt = query_rewriter.build_rewrite_prompt(
        "Who manages it?",
        history
    )

    assert "Do not answer the question." in prompt
    assert "Do not invent information." in prompt
    assert "Preserve the original meaning" in prompt


def test_llm_failure(history, mock_llm):
    mock_llm.side_effect = RuntimeError(
        "LLM unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="LLM unavailable"
    ):
        asyncio.run(
            query_rewriter.rewrite_question(
                "Who manages it?",
                history
            )
        )
