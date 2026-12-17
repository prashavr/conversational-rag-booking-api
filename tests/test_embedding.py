
import asyncio
from unittest.mock import MagicMock

import numpy as np

from app.services import embedding
from app.services.embedding import generate_embeddings


def test_empty_input():
    result = asyncio.run(generate_embeddings([]))

    assert result == []


def test_generate_embeddings_success(monkeypatch):
    mock_model = MagicMock()

    mock_model.encode.return_value = np.array([
        [0.1] * 384,
        [0.4] * 384
    ])

    monkeypatch.setattr(
        embedding,
        "get_embedding_model",
        lambda: mock_model
    )

    result = asyncio.run(
        generate_embeddings(["Hello", "World"])
    )

    assert len(result) == 2
    assert len(result[0]) == 384
    assert len(result[1]) == 384
    assert result[0] == [0.1] * 384
    assert result[1] == [0.4] * 384

    mock_model.encode.assert_called_once_with(
        ["Hello", "World"],
        normalize_embeddings=True
    )


def test_embedding_dimension():
    assert embedding.EMBEDDING_DIMENSION == 384
