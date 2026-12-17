
import asyncio
from uuid import UUID, uuid4
from unittest.mock import AsyncMock

import pytest

from app.services import conversation


@pytest.fixture
def mock_services(monkeypatch):

    history = AsyncMock(return_value=[])

    rewriter = AsyncMock(
        side_effect=lambda question, history: question
    )

    rag = AsyncMock(
        return_value={
            "question": "Who manages Project Aurora?",
            "answer": "Alex Morgan. [Source 1]",
            "sources": [
                {
                    "source_number": 1,
                    "document_id": "doc-001",
                    "filename": "aurora.txt",
                    "chunk_index": 0,
                    "score": 0.85,
                    "text": "Alex Morgan manages Project Aurora."
                }
            ]
        }
    )

    save = AsyncMock()
    booking = AsyncMock(return_value=None)
    finalize = AsyncMock()

    monkeypatch.setattr(
        conversation, "get_history", history
    )

    monkeypatch.setattr(
        conversation, "rewrite_question", rewriter
    )

    monkeypatch.setattr(
        conversation, "answer_question", rag
    )

    monkeypatch.setattr(
        conversation, "save_conversation", save
    )

    monkeypatch.setattr(
        conversation, "handle_booking_message", booking
    )

    monkeypatch.setattr(
        conversation, "finalize_booking", finalize
    )

    return {
        "history": history,
        "rewriter": rewriter,
        "rag": rag,
        "save": save,
        "booking": booking,
        "finalize": finalize
    }


# ==========================================
# Existing conversation tests
# ==========================================


def test_new_session(mock_services):

    result = asyncio.run(
        conversation.conversational_answer(
            "Who manages Project Aurora?"
        )
    )

    session_id = result["session_id"]

    assert UUID(session_id).version == 4
    assert result["answer"] == "Alex Morgan. [Source 1]"

    mock_services["history"].assert_awaited_once_with(
        session_id
    )


def test_existing_session(mock_services):

    session_id = str(uuid4())

    result = asyncio.run(
        conversation.conversational_answer(
            "Who manages Project Aurora?",
            session_id
        )
    )

    assert result["session_id"] == session_id


def test_follow_up_question(mock_services):

    session_id = str(uuid4())

    history = [
        {
            "role": "user",
            "content": "Who manages Project Aurora?"
        },
        {
            "role": "assistant",
            "content": "Alex Morgan."
        }
    ]

    original = "How many engineers are on his team?"

    rewritten = (
        "How many engineers are on Project Aurora's team?"
    )

    mock_services["history"].return_value = history

    mock_services["rewriter"].side_effect = None
    mock_services["rewriter"].return_value = rewritten

    mock_services["rag"].return_value = {
        "question": rewritten,
        "answer": "Seven engineers.",
        "sources": []
    }

    result = asyncio.run(
        conversation.conversational_answer(
            original,
            session_id
        )
    )

    assert result["question"] == original
    assert result["rewritten_question"] == rewritten
    assert result["answer"] == "Seven engineers."

    mock_services["rewriter"].assert_awaited_once_with(
        original,
        history
    )

    mock_services["rag"].assert_awaited_once_with(
        rewritten,
        fallback_query=(
            "Who manages Project Aurora? "
            + rewritten
        )
    )

    mock_services["save"].assert_awaited_once_with(
        session_id=session_id,
        question=original,
        answer="Seven engineers."
    )


def test_original_question_is_saved(mock_services):

    session_id = str(uuid4())

    mock_services["rewriter"].side_effect = None

    mock_services["rewriter"].return_value = (
        "Who manages Project Aurora?"
    )

    asyncio.run(
        conversation.conversational_answer(
            "Who manages it?",
            session_id
        )
    )

    mock_services["save"].assert_awaited_once_with(
        session_id=session_id,
        question="Who manages it?",
        answer="Alex Morgan. [Source 1]"
    )


def test_sources_preserved(mock_services):

    result = asyncio.run(
        conversation.conversational_answer(
            "Who manages Project Aurora?"
        )
    )

    assert result["sources"] == (
        mock_services["rag"].return_value["sources"]
    )


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(question, mock_services):

    with pytest.raises(
        ValueError,
        match="Question must not be empty"
    ):

        asyncio.run(
            conversation.conversational_answer(question)
        )

    mock_services["history"].assert_not_called()


def test_long_question(mock_services):

    with pytest.raises(
        ValueError,
        match="Question is too long"
    ):

        asyncio.run(
            conversation.conversational_answer(
                "x" * (
                    conversation.MAX_QUESTION_CHARS + 1
                )
            )
        )

    mock_services["history"].assert_not_called()


@pytest.mark.parametrize(
    "session_id",
    ["invalid-session", "", "12345"]
)
def test_invalid_session_id(session_id, mock_services):

    with pytest.raises(
        ValueError,
        match="Invalid session ID"
    ):

        asyncio.run(
            conversation.conversational_answer(
                "Valid question",
                session_id
            )
        )

    mock_services["history"].assert_not_called()


def test_whitespace_normalization(mock_services):

    result = asyncio.run(
        conversation.conversational_answer(
            "  Who manages Project Aurora?  "
        )
    )

    assert result["question"] == (
        "Who manages Project Aurora?"
    )


def test_redis_read_failure(mock_services):

    mock_services["history"].side_effect = (
        ConnectionError("Redis unavailable")
    )

    with pytest.raises(ConnectionError):

        asyncio.run(
            conversation.conversational_answer(
                "Valid question"
            )
        )

    mock_services["rewriter"].assert_not_called()
    mock_services["rag"].assert_not_called()
    mock_services["save"].assert_not_called()


def test_rewriting_failure(mock_services):

    mock_services["rewriter"].side_effect = (
        RuntimeError("Rewriting failed")
    )

    with pytest.raises(RuntimeError):

        asyncio.run(
            conversation.conversational_answer(
                "Valid question"
            )
        )

    mock_services["rag"].assert_not_called()
    mock_services["save"].assert_not_called()


def test_rag_failure(mock_services):

    mock_services["rag"].side_effect = (
        RuntimeError("RAG failed")
    )

    with pytest.raises(RuntimeError):

        asyncio.run(
            conversation.conversational_answer(
                "Valid question"
            )
        )

    mock_services["save"].assert_not_called()


def test_redis_write_failure(mock_services):

    mock_services["save"].side_effect = (
        ConnectionError("Redis write failed")
    )

    with pytest.raises(ConnectionError):

        asyncio.run(
            conversation.conversational_answer(
                "Valid question"
            )
        )

    mock_services["rag"].assert_awaited_once()
    mock_services["save"].assert_awaited_once()


# ==========================================
# Fallback retrieval tests
# ==========================================


def test_build_fallback_query():

    history = [
        {
            "role": "user",
            "content": "Who manages Project Aurora?"
        },
        {
            "role": "assistant",
            "content": "Alex Morgan."
        }
    ]

    result = conversation.build_fallback_query(
        question="How many engineers are on his team?",
        rewritten_question=(
            "How many engineers are on Alex Morgan's team?"
        ),
        history=history
    )

    assert result == (
        "Who manages Project Aurora? "
        "How many engineers are on Alex Morgan's team?"
    )


def test_fallback_without_history():

    result = conversation.build_fallback_query(
        question="Who manages it?",
        rewritten_question="Who manages Project Aurora?",
        history=[]
    )

    assert result is None


def test_fallback_unchanged_question():

    result = conversation.build_fallback_query(
        question="What is Python?",
        rewritten_question="What is Python?",
        history=[
            {
                "role": "user",
                "content": "Who manages Project Aurora?"
            }
        ]
    )

    assert result is None


def test_fallback_uses_latest_user_question():

    history = [
        {"role": "user", "content": "Older question"},
        {"role": "assistant", "content": "Older answer"},
        {"role": "user", "content": "Latest question"},
        {"role": "assistant", "content": "Latest answer"}
    ]

    result = conversation.build_fallback_query(
        question="What about it?",
        rewritten_question="What about Project Aurora?",
        history=history
    )

    assert result == (
        "Latest question What about Project Aurora?"
    )


def test_fallback_ignores_invalid_history():

    history = [
        {"role": "user", "content": "Valid question"},
        {"role": "user", "content": "   "},
        {"role": "user", "content": None},
        {"role": "assistant", "content": "Some answer"}
    ]

    result = conversation.build_fallback_query(
        question="Explain it.",
        rewritten_question="Explain Project Aurora.",
        history=history
    )

    assert result == (
        "Valid question Explain Project Aurora."
    )


def test_fallback_exceeds_character_limit():

    result = conversation.build_fallback_query(
        question="Explain it.",
        rewritten_question="Explain Project Aurora.",
        history=[
            {
                "role": "user",
                "content": "x" * conversation.MAX_QUESTION_CHARS
            }
        ]
    )

    assert result is None


# ==========================================
# Booking and RAG integration tests
# ==========================================


def test_normal_question_uses_rag(mock_services):

    session_id = str(uuid4())

    result = asyncio.run(
        conversation.conversational_answer(
            "Who manages Project Aurora?",
            session_id
        )
    )

    assert result["mode"] == "rag"
    assert result["booking_success"] is None
    assert result["booking"] is None

    mock_services["booking"].assert_awaited_once_with(
        session_id=session_id,
        message="Who manages Project Aurora?"
    )

    mock_services["rag"].assert_awaited_once()
    mock_services["save"].assert_awaited_once()
    mock_services["finalize"].assert_not_called()


def test_booking_request_bypasses_rag(mock_services):

    session_id = str(uuid4())

    mock_services["booking"].return_value = {
        "answer": "What is your full name?",
        "booking_ready": False
    }

    result = asyncio.run(
        conversation.conversational_answer(
            "I want to book an interview",
            session_id
        )
    )

    assert result["mode"] == "booking"
    assert result["answer"] == "What is your full name?"
    assert result["sources"] == []
    assert result["booking_success"] is None
    assert result["booking"] is None

    mock_services["history"].assert_not_called()
    mock_services["rewriter"].assert_not_called()
    mock_services["rag"].assert_not_called()
    mock_services["save"].assert_not_called()
    mock_services["finalize"].assert_not_called()


def test_confirmed_booking_executes(mock_services):

    session_id = str(uuid4())

    booking_details = {
        "candidate_name": "Alex Smith",
        "email": "alex@example.com"
    }

    mock_services["booking"].return_value = {
        "answer": "Booking details confirmed.",
        "booking_ready": True,
        "booking": booking_details
    }

    mock_services["finalize"].return_value = {
        "answer": "Interview successfully booked.",
        "booking_success": True,
        "booking": {"id": 1}
    }

    result = asyncio.run(
        conversation.conversational_answer(
            "confirm",
            session_id
        )
    )

    assert result["mode"] == "booking"
    assert result["booking_success"] is True
    assert result["booking"]["id"] == 1
    assert result["sources"] == []

    mock_services["finalize"].assert_awaited_once_with(
        session_id=session_id,
        booking=booking_details
    )

    mock_services["rag"].assert_not_called()
    mock_services["save"].assert_not_called()


def test_booking_conflict_response(mock_services):

    mock_services["booking"].return_value = {
        "answer": "Booking details confirmed.",
        "booking_ready": True,
        "booking": {}
    }

    mock_services["finalize"].return_value = {
        "answer": "Slot occupied. Try 11:30 AM.",
        "booking_success": False,
        "booking": None
    }

    result = asyncio.run(
        conversation.conversational_answer("confirm")
    )

    assert result["mode"] == "booking"
    assert result["booking_success"] is False
    assert result["booking"] is None
    assert "11:30 AM" in result["answer"]

    mock_services["rag"].assert_not_called()
    mock_services["save"].assert_not_called()


def test_booking_execution_failure(mock_services):

    mock_services["booking"].return_value = {
        "booking_ready": True,
        "booking": {}
    }

    mock_services["finalize"].side_effect = (
        RuntimeError("Database unavailable")
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable"
    ):

        asyncio.run(
            conversation.conversational_answer(
                "confirm"
            )
        )

    mock_services["rag"].assert_not_called()
    mock_services["save"].assert_not_called()


def test_return_to_rag_after_booking(mock_services):

    session_id = str(uuid4())

    mock_services["booking"].side_effect = [
        {
            "booking_ready": True,
            "booking": {}
        },
        None
    ]

    mock_services["finalize"].return_value = {
        "answer": "Interview successfully booked.",
        "booking_success": True,
        "booking": {"id": 1}
    }

    async def run_conversation():

        booking_result = (
            await conversation.conversational_answer(
                "confirm",
                session_id
            )
        )

        rag_result = (
            await conversation.conversational_answer(
                "Who manages Project Aurora?",
                session_id
            )
        )

        return booking_result, rag_result

    booking_result, rag_result = asyncio.run(
        run_conversation()
    )

    assert booking_result["mode"] == "booking"
    assert booking_result["booking_success"] is True

    assert rag_result["mode"] == "rag"
    assert rag_result["booking_success"] is None

    assert booking_result["session_id"] == session_id
    assert rag_result["session_id"] == session_id

    mock_services["rag"].assert_awaited_once()

    mock_services["save"].assert_awaited_once_with(
        session_id=session_id,
        question="Who manages Project Aurora?",
        answer="Alex Morgan. [Source 1]"
    )
