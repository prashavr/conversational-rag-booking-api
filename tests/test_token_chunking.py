
import pytest

from app.services.embedding import get_embedding_model
from app.services.token_chunking import chunk_text_by_tokens


def test_empty_text():
    assert chunk_text_by_tokens("") == []


def test_whitespace_text():
    assert chunk_text_by_tokens("   \n\t  ") == []


def test_short_text():
    text = "FastAPI is a Python framework."

    chunks = chunk_text_by_tokens(text)

    assert chunks == [text]


def test_long_text():
    text = "Python is a programming language. " * 100

    chunks = chunk_text_by_tokens(text)

    assert len(chunks) > 1


def test_token_limit():
    text = "FastAPI is used to build APIs. " * 200

    chunks = chunk_text_by_tokens(text)

    model = get_embedding_model()

    for chunk in chunks:
        tokens = model.tokenizer.encode(
            chunk,
            add_special_tokens=True,
            truncation=False
        )

        assert len(tokens) <= model.max_seq_length


def test_chunk_overlap():
    text = "one two three four five six seven eight"

    chunks = chunk_text_by_tokens(
        text,
        chunk_size=4,
        overlap=2
    )

    assert chunks == [
        "one two three four",
        "three four five six",
        "five six seven eight"
    ]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text_by_tokens("Hello", chunk_size=0)


def test_negative_overlap():
    with pytest.raises(ValueError):
        chunk_text_by_tokens("Hello", overlap=-1)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text_by_tokens(
            "Hello",
            chunk_size=10,
            overlap=10
        )


def test_oversized_chunk():
    with pytest.raises(
        ValueError,
        match="Chunk size cannot exceed"
    ):
        chunk_text_by_tokens(
            "Hello",
            chunk_size=300
        )
