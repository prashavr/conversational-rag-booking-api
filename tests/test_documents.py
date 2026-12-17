
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.main import app
from app.routers import documents


client = TestClient(app)


def test_successful_txt_upload(monkeypatch):
    mock_ingestion = AsyncMock(
        return_value={
            "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
            "filename": "sample.txt",
            "chunks_created": 1,
            "chunks_stored": 1,
            "status": "success"
        }
    )

    monkeypatch.setattr(
        documents,
        "ingest_document",
        mock_ingestion
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Hello world",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "sample.txt"
    assert data["file_type"] == "txt"
    assert data["character_count"] == 11
    assert data["chunks_created"] == 1
    assert data["chunks_stored"] == 1
    assert data["chunking_strategy"] == "token"
    assert data["status"] == "success"

    mock_ingestion.assert_awaited_once_with(
        filename="sample.txt",
        text="Hello world"
    )


def test_unsupported_file_type():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "image.png",
                b"image data",
                "image/png"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF and TXT files are supported."
    )


def test_empty_file():
    response = client.post(
        "/documents/upload",
        files={
            "file": ("empty.txt", b"", "text/plain")
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The uploaded file is empty."
    )


def test_oversized_file():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "large.txt",
                b"a" * (10 * 1024 * 1024 + 1),
                "text/plain"
            )
        }
    )

    assert response.status_code == 413


def test_invalid_utf8():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "invalid.txt",
                b"\xff\xfe",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The TXT file must use UTF-8 encoding."
    )


def test_whitespace_document():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "blank.txt",
                b"   \n\t",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "No readable text was found in the document."
    )


def test_corrupted_pdf():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "broken.pdf",
                b"Not a valid PDF",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400


def test_ingestion_failure(monkeypatch):
    monkeypatch.setattr(
        documents,
        "ingest_document",
        AsyncMock(
            side_effect=RuntimeError("Database unavailable")
        )
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Hello world",
                "text/plain"
            )
        }
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Document ingestion failed."
    )


def test_missing_file():
    response = client.post("/documents/upload")

    assert response.status_code == 422
