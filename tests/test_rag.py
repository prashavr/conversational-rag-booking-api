
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services import rag


def create_result(text, score=0.85, index=0):
    return {
        "id": f"point-{index}",
        "score": score,
        "payload": {
            "document_id": "doc-001",
            "filename": "sample.txt",
            "chunk_index": index,
            "text": text
        }
    }


@pytest.fixture
def mock_services(monkeypatch):
    validation = MagicMock()

    embeddings = AsyncMock(
        return_value=[[0.1] * 384]
    )

    search = AsyncMock(
        return_value=[
            create_result("FastAPI is a Python framework.")
        ]
    )

    llm = AsyncMock(
        return_value="FastAPI is a Python framework. [Source 1]"
    )

    monkeypatch.setattr(
        rag, "validate_question", validation
    )

    monkeypatch.setattr(
        rag, "generate_embeddings", embeddings
    )

    monkeypatch.setattr(
        rag, "search_chunks", search
    )

    monkeypatch.setattr(
        rag, "generate_answer", llm
    )

    return {
        "validation": validation,
        "embeddings": embeddings,
        "search": search,
        "llm": llm
    }


def test_successful_rag_answer(mock_services):
    result = asyncio.run(
        rag.answer_question("What is FastAPI?")
    )

    assert result["question"] == "What is FastAPI?"
    assert "[Source 1]" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["filename"] == "sample.txt"

    mock_services["embeddings"].assert_awaited_once_with(
        ["What is FastAPI?"]
    )

    mock_services["search"].assert_awaited_once_with(
        [0.1] * 384,
        limit=rag.TOP_K
    )

    mock_services["llm"].assert_awaited_once()

    prompt = mock_services["llm"].call_args.args[0]

    assert "FastAPI is a Python framework." in prompt
    assert "What is FastAPI?" in prompt


def test_no_search_results(mock_services):
    mock_services["search"].return_value = []

    result = asyncio.run(
        rag.answer_question("What is FastAPI?")
    )

    assert result["answer"] == rag.NO_CONTEXT_ANSWER
    assert result["sources"] == []

    mock_services["llm"].assert_not_called()


def test_low_relevance_results(mock_services):
    mock_services["search"].return_value = [
        create_result("Unrelated information.", score=0.1)
    ]

    result = asyncio.run(
        rag.answer_question("What is FastAPI?")
    )

    assert result["answer"] == rag.NO_CONTEXT_ANSWER
    assert result["sources"] == []

    mock_services["llm"].assert_not_called()


def test_filter_irrelevant_chunks(mock_services):
    mock_services["search"].return_value = [
        create_result("FastAPI is a framework.", 0.9, 0),
        create_result("Unrelated information.", 0.1, 1),
        create_result("FastAPI supports async APIs.", 0.8, 2)
    ]

    result = asyncio.run(
        rag.answer_question("What is FastAPI?")
    )

    assert len(result["sources"]) == 2
    assert result["sources"][0]["source_number"] == 1
    assert result["sources"][1]["source_number"] == 2

    prompt = mock_services["llm"].call_args.args[0]

    assert "Unrelated information." not in prompt


def test_empty_chunk(mock_services):
    mock_services["search"].return_value = [
        create_result("   ")
    ]

    result = asyncio.run(
        rag.answer_question("What is FastAPI?")
    )

    assert result["sources"] == []
    assert result["answer"] == rag.NO_CONTEXT_ANSWER

    mock_services["llm"].assert_not_called()


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(question):
    with pytest.raises(
        ValueError,
        match="Question must not be empty"
    ):
        asyncio.run(rag.answer_question(question))


def test_long_question():
    with pytest.raises(
        ValueError,
        match="Question is too long"
    ):
        asyncio.run(
            rag.answer_question(
                "a" * (rag.MAX_QUESTION_CHARS + 1)
            )
        )


def test_context_budget(mock_services):
    mock_services["search"].return_value = [
        create_result("First valid chunk.", 0.9, 0),
        create_result("x" * rag.MAX_CONTEXT_CHARS, 0.8, 1)
    ]

    result = asyncio.run(
        rag.answer_question("Explain the document.")
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["text"] == "First valid chunk."


def test_embedding_token_limit(monkeypatch):
    model = MagicMock()
    model.max_seq_length = 256
    model.tokenizer.encode.return_value = [1] * 300

    monkeypatch.setattr(
        rag, "get_embedding_model", lambda: model
    )

    with pytest.raises(
        ValueError,
        match="Question exceeds the embedding token limit"
    ):
        rag.validate_question("Long question")


def test_llm_failure(mock_services):
    mock_services["llm"].side_effect = RuntimeError(
        "LLM unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="LLM unavailable"
    ):
        asyncio.run(
            rag.answer_question("What is FastAPI?")
        )


def test_search_failure(mock_services):
    mock_services["search"].side_effect = RuntimeError(
        "Database unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable"
    ):
        asyncio.run(
            rag.answer_question("What is FastAPI?")
        )

    mock_services["llm"].assert_not_called()

def test_relative_relevance_filter(mock_services):
    mock_services["search"].return_value = [
        create_result("Project Aurora uses FastAPI.", 0.7959, 0),
        create_result("Unrelated resume content.", 0.3922, 1)
    ]

    result = asyncio.run(
        rag.answer_question("What does Project Aurora use?")
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["chunk_index"] == 0

    prompt = mock_services["llm"].call_args.args[0]

    assert "Project Aurora uses FastAPI." in prompt
    assert "Unrelated resume content." not in prompt


def test_relative_filter_retains_relevant_sources(mock_services):
    mock_services["search"].return_value = [
        create_result("FastAPI is the backend.", 0.9, 0),
        create_result("React is the frontend.", 0.8, 1),
        create_result("PostgreSQL is the database.", 0.7, 2)
    ]

    result = asyncio.run(
        rag.answer_question("What technologies are used?")
    )

    assert len(result["sources"]) == 3


def test_absolute_threshold_still_applies(mock_services):
    mock_services["search"].return_value = [
        create_result("Unrelated content.", 0.30, 0),
        create_result("Other unrelated content.", 0.25, 1)
    ]

    result = asyncio.run(
        rag.answer_question("Unknown topic")
    )

    assert result["sources"] == []
    assert result["answer"] == rag.NO_CONTEXT_ANSWER

    mock_services["llm"].assert_not_called()


def test_relative_threshold_boundary(mock_services):
    mock_services["search"].return_value = [
        create_result("Primary relevant content.", 1.0, 0),
        create_result("Boundary relevant content.", 0.70, 1),
        create_result("Below threshold content.", 0.69, 2)
    ]

    result = asyncio.run(
        rag.answer_question("Explain the document.")
    )

    assert len(result["sources"]) == 2
    assert result["sources"][1]["score"] == 0.70

def test_successful_fallback_retrieval(mock_services):

    mock_services["search"].side_effect = [
        [],
        [
            create_result(
                "The development team consists of seven engineers.",
                score=0.85
            )
        ]
    ]

    mock_services["llm"].return_value = (
        "Seven engineers. [Source 1]"
    )

    result = asyncio.run(
        rag.answer_question(
            "How many engineers are on Alex Morgan's team?",
            fallback_query=(
                "Who manages Project Aurora? "
                "How many engineers are on Alex Morgan's team?"
            )
        )
    )

    assert result["answer"] == "Seven engineers. [Source 1]"
    assert len(result["sources"]) == 1
    assert mock_services["search"].await_count == 2
    assert mock_services["embeddings"].await_count == 2
    assert mock_services["llm"].await_count == 1


def test_fallback_not_used_when_primary_succeeds(
    mock_services
):

    result = asyncio.run(
        rag.answer_question(
            "What is FastAPI?",
            fallback_query="Previous question What is FastAPI?"
        )
    )

    assert len(result["sources"]) == 1
    assert mock_services["search"].await_count == 1
    assert mock_services["embeddings"].await_count == 1


def test_both_retrieval_attempts_fail(mock_services):

    mock_services["search"].side_effect = [[], []]

    result = asyncio.run(
        rag.answer_question(
            "Who manages it?",
            fallback_query="Project Aurora Who manages it?"
        )
    )

    assert result["answer"] == rag.NO_CONTEXT_ANSWER
    assert result["sources"] == []
    assert mock_services["search"].await_count == 2

    mock_services["llm"].assert_not_called()


def test_fallback_preserves_answer_question(mock_services):

    mock_services["search"].side_effect = [
        [],
        [
            create_result(
                "The team consists of seven engineers."
            )
        ]
    ]

    question = "How many engineers are on Alex Morgan's team?"

    fallback = (
        "Who manages Project Aurora? " + question
    )

    result = asyncio.run(
        rag.answer_question(
            question,
            fallback_query=fallback
        )
    )

    prompt = mock_services["llm"].call_args.args[0]

    assert question in prompt
    assert fallback not in prompt
    assert result["question"] == question


def test_oversized_fallback_is_skipped(mock_services):

    mock_services["search"].return_value = []

    result = asyncio.run(
        rag.answer_question(
            "Who manages it?",
            fallback_query="x" * (
                rag.MAX_QUESTION_CHARS + 1
            )
        )
    )

    assert result["sources"] == []
    assert result["answer"] == rag.NO_CONTEXT_ANSWER
    assert mock_services["search"].await_count == 1


def test_identical_fallback_is_skipped(mock_services):

    mock_services["search"].return_value = []

    result = asyncio.run(
        rag.answer_question(
            "What is FastAPI?",
            fallback_query="What is FastAPI?"
        )
    )

    assert result["sources"] == []
    assert mock_services["search"].await_count == 1


def test_fallback_embedding_token_limit(mock_services):

    mock_services["search"].return_value = []

    mock_services["validation"].side_effect = [
        None,
        ValueError(
            "Question exceeds the embedding token limit."
        )
    ]

    result = asyncio.run(
        rag.answer_question(
            "Who manages it?",
            fallback_query="Project Aurora Who manages it?"
        )
    )

    assert result["answer"] == rag.NO_CONTEXT_ANSWER
    assert result["sources"] == []
    assert mock_services["search"].await_count == 1

    mock_services["llm"].assert_not_called()
