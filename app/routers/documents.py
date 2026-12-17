
import asyncio
import logging
from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from pypdf import PdfReader

from app.services.ingestion import ingest_document
from app.schemas.document import DocumentUploadResponse


logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


def extract_document_text(
    contents: bytes,
    file_extension: str
) -> str:

    if file_extension == "txt":
        return contents.decode("utf-8")

    pdf = PdfReader(BytesIO(contents))

    if pdf.is_encrypted:
        raise HTTPException(
            status_code=400,
            detail="Encrypted PDF files are not supported."
        )

    return "\n".join(
        page.extract_text() or ""
        for page in pdf.pages
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse
)
async def upload_document(
    file: UploadFile = File(...)
):
    filename = file.filename or ""

    file_extension = (
        filename.lower().rsplit(".", 1)[-1]
        if "." in filename else ""
    )

    if file_extension not in {"pdf", "txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 10 MB."
        )

    try:
        extracted_text = await asyncio.to_thread(
            extract_document_text,
            contents,
            file_extension
        )

    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="The TXT file must use UTF-8 encoding."
        )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to extract text from this document."
        )

    if not extracted_text.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable text was found in the document."
        )

    try:
        result = await ingest_document(
            filename=filename,
            text=extracted_text
        )

    except Exception:
        logger.exception("Document ingestion failed.")

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed."
        )

    return {
        **result,
        "file_type": file_extension,
        "character_count": len(extracted_text),
        "chunking_strategy": "token"
    }
