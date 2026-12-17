
import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from app.services import ingestion


def test_successful_ingestion(monkeypatch):
    mock_chunker = MagicMock(
        return_value=["First chunk", "Second chunk"]
    )

    mock_embeddings = AsyncMock(
        return_value=[[0.1] * 384, [0.2] * 384]
    )

    mock_storage = AsyncMock(return_value=2)

    monkeypatch.setattr(
        ingestion, "chunk_text_by_tokens", mock_chunker
    )

    monkeypatch.setattr(
        ingestion, "generate_embeddings", mock_embeddings
    )

    monkeypatch.setattr(
        ingestion, "store_chunks", mock_storage
    )

    result = asyncio.run(
        ingestion.ingest_document(
            "sample.txt",
            "Sample document content."
        )
    )

    assert result["status"] == "success"
    assert result["filename"] == "sample.txt"
    assert result["chunks_created"] == 2
    assert result["chunks_stored"] == 2

    UUID(result["document_id"])

    mock_chunker.assert_called_once_with(
        "Sample document content."
    )

    mock_embeddings.assert_awaited_once_with(
        ["First chunk", "Second chunk"]
    )

    mock_storage.assert_awaited_once_with(
        document_id=result["document_id"],
        filename="sample.txt",
        chunks=["First chunk", "Second chunk"],
        embeddings=[[0.1] * 384, [0.2] * 384]
    )


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_document(text):
    with pytest.raises(
        ValueError,
        match="Document contains no readable text"
    ):
        asyncio.run(
            ingestion.ingest_document("empty.txt", text)
        )


def test_no_chunks_generated(monkeypatch):
    monkeypatch.setattr(
        ingestion,
        "chunk_text_by_tokens",
        MagicMock(return_value=[])
    )

    mock_embeddings = AsyncMock()

    monkeypatch.setattr(
        ingestion, "generate_embeddings", mock_embeddings
    )

    with pytest.raises(
        ValueError,
        match="No valid chunks were generated"
    ):
        asyncio.run(
            ingestion.ingest_document("sample.txt", "Hello")
        )

    mock_embeddings.assert_not_called()


def test_embedding_failure(monkeypatch):
    monkeypatch.setattr(
        ingestion,
        "chunk_text_by_tokens",
        MagicMock(return_value=["Hello"])
    )

    monkeypatch.setattr(
        ingestion,
        "generate_embeddings",
        AsyncMock(side_effect=RuntimeError("Embedding failed"))
    )

    mock_storage = AsyncMock()

    monkeypatch.setattr(
        ingestion, "store_chunks", mock_storage
    )

    with pytest.raises(RuntimeError, match="Embedding failed"):
        asyncio.run(
            ingestion.ingest_document("sample.txt", "Hello")
        )

    mock_storage.assert_not_called()


def test_storage_failure(monkeypatch):
    monkeypatch.setattr(
        ingestion,
        "chunk_text_by_tokens",
        MagicMock(return_value=["Hello"])
    )

    monkeypatch.setattr(
        ingestion,
        "generate_embeddings",
        AsyncMock(return_value=[[0.1] * 384])
    )

    monkeypatch.setattr(
        ingestion,
        "store_chunks",
        AsyncMock(side_effect=RuntimeError("Storage failed"))
    )

    with pytest.raises(RuntimeError, match="Storage failed"):
        asyncio.run(
            ingestion.ingest_document("sample.txt", "Hello")
        )

def test_incomplete_storage(monkeypatch):
    monkeypatch.setattr(
        ingestion,
        "chunk_text_by_tokens",
        MagicMock(return_value=["First chunk", "Second chunk"])
    )

    monkeypatch.setattr(
        ingestion,
        "generate_embeddings",
        AsyncMock(
            return_value=[[0.1] * 384, [0.2] * 384]
        )
    )

    monkeypatch.setattr(
        ingestion,
        "store_chunks",
        AsyncMock(return_value=1)
    )

    with pytest.raises(
        RuntimeError,
        match="Not all document chunks were stored successfully"
    ):
        asyncio.run(
            ingestion.ingest_document(
                "sample.txt",
                "Sample document content."
            )
        )
