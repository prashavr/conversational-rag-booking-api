
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from qdrant_client.models import Distance, VectorParams

from app.services import vector_store
from app.services.vector_store import (
    ensure_collection,
    store_chunks,
    search_chunks
)


def create_mock_client():
    mock_client = AsyncMock()

    mock_client.collection_exists.return_value = True

    mock_collection = MagicMock()

    mock_collection.config.params.vectors = VectorParams(
        size=384,
        distance=Distance.COSINE
    )

    mock_client.get_collection.return_value = mock_collection

    return mock_client



def test_create_collection(monkeypatch):
    mock_client = create_mock_client()
    mock_client.collection_exists.return_value = False

    monkeypatch.setattr(vector_store, "client", mock_client)

    asyncio.run(ensure_collection())

    mock_client.create_collection.assert_awaited_once()

    config = mock_client.create_collection.call_args.kwargs

    assert config["collection_name"] == "document_chunks"
    assert config["vectors_config"].size == 384
    assert config["vectors_config"].distance.value == "Cosine"


def test_existing_collection(monkeypatch):
    mock_client = create_mock_client()
    mock_client.collection_exists.return_value = True

    monkeypatch.setattr(vector_store, "client", mock_client)

    asyncio.run(ensure_collection())

    mock_client.create_collection.assert_not_called()


def test_store_chunks(monkeypatch):
    mock_client = create_mock_client()
    mock_client.collection_exists.return_value = True

    monkeypatch.setattr(vector_store, "client", mock_client)

    count = asyncio.run(
        store_chunks(
            "doc-001",
            "sample.txt",
            ["FastAPI is a Python framework."],
            [[0.1] * 384]
        )
    )

    assert count == 1

    mock_client.upsert.assert_awaited_once()

    points = mock_client.upsert.call_args.kwargs["points"]

    assert len(points) == 1
    assert len(points[0].vector) == 384
    assert points[0].payload["document_id"] == "doc-001"
    assert points[0].payload["filename"] == "sample.txt"
    assert points[0].payload["chunk_index"] == 0
    assert points[0].payload["text"] == (
        "FastAPI is a Python framework."
    )


def test_mismatched_chunks_and_embeddings():
    with pytest.raises(ValueError):
        asyncio.run(
            store_chunks(
                "doc-001",
                "sample.txt",
                ["Hello"],
                []
            )
        )


def test_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        asyncio.run(
            store_chunks(
                "doc-001",
                "sample.txt",
                ["Hello"],
                [[0.1, 0.2]]
            )
        )


def test_search_chunks(monkeypatch):
    mock_client = create_mock_client()
    mock_client.collection_exists.return_value = True

    mock_point = MagicMock()
    mock_point.id = "point-001"
    mock_point.score = 0.95
    mock_point.payload = {
        "text": "FastAPI is a Python framework."
    }

    mock_response = MagicMock()
    mock_response.points = [mock_point]

    mock_client.query_points.return_value = mock_response

    monkeypatch.setattr(vector_store, "client", mock_client)

    results = asyncio.run(
        search_chunks([0.1] * 384, limit=1)
    )

    assert len(results) == 1
    assert results[0]["score"] == 0.95
    assert results[0]["payload"]["text"] == (
        "FastAPI is a Python framework."
    )

    mock_client.query_points.assert_awaited_once_with(
        collection_name="document_chunks",
        query=[0.1] * 384,
        limit=1,
        with_payload=True
    )


def test_invalid_query_dimension():
    with pytest.raises(ValueError):
        asyncio.run(search_chunks([0.1, 0.2]))


def test_invalid_search_limit():
    with pytest.raises(ValueError):
        asyncio.run(
            search_chunks([0.1] * 384, limit=0)
        )


def test_deterministic_point_ids(monkeypatch):
    mock_client = create_mock_client()
    mock_client.collection_exists.return_value = True

    monkeypatch.setattr(vector_store, "client", mock_client)

    async def run_test():
        for _ in range(2):
            await store_chunks(
                "doc-001",
                "sample.txt",
                ["Hello"],
                [[0.1] * 384]
            )

    asyncio.run(run_test())

    calls = mock_client.upsert.call_args_list

    first_id = calls[0].kwargs["points"][0].id
    second_id = calls[1].kwargs["points"][0].id

    assert first_id == second_id


def test_collection_dimension_mismatch(monkeypatch):
    mock_client = create_mock_client()

    mock_client.get_collection.return_value.config.params.vectors = (
        VectorParams(
            size=1536,
            distance=Distance.COSINE
        )
    )

    monkeypatch.setattr(vector_store, "client", mock_client)

    with pytest.raises(
        ValueError,
        match="Collection embedding dimension mismatch"
    ):
        asyncio.run(ensure_collection())


def test_collection_distance_mismatch(monkeypatch):
    mock_client = create_mock_client()

    mock_client.get_collection.return_value.config.params.vectors = (
        VectorParams(
            size=384,
            distance=Distance.EUCLID
        )
    )

    monkeypatch.setattr(vector_store, "client", mock_client)

    with pytest.raises(
        ValueError,
        match="Collection distance metric mismatch"
    ):
        asyncio.run(ensure_collection())


def test_unsupported_vector_configuration(monkeypatch):
    mock_client = create_mock_client()

    mock_client.get_collection.return_value.config.params.vectors = {}

    monkeypatch.setattr(vector_store, "client", mock_client)

    with pytest.raises(
        ValueError,
        match="Unsupported collection vector configuration"
    ):
        asyncio.run(ensure_collection())
