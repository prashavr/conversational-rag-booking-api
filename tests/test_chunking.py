
import pytest

from app.services.chunking import chunk_text


def test_fixed_chunking():
    text = "A" * 1000

    chunks = chunk_text(
        text,
        chunk_size=200,
        overlap=20,
        strategy="fixed"
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_fixed_chunk_overlap():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chunks = chunk_text(
        text,
        chunk_size=10,
        overlap=3,
        strategy="fixed"
    )

    assert chunks[0][-3:] == chunks[1][:3]


def test_recursive_chunking():
    text = (
        "First paragraph with some text.\n\n"
        "Second paragraph with more text.\n\n"
        "Third paragraph with additional text."
    )

    chunks = chunk_text(
        text,
        chunk_size=40,
        overlap=5,
        strategy="recursive"
    )

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)


def test_empty_text():
    assert chunk_text("") == []
