
from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from pypdf import PdfReader
from app.services.chunking import chunk_text

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = 500,
    overlap: int = 50,
    strategy: str = "recursive"
):
    filename = file.filename or ""
    file_extension = filename.lower().rsplit(".", 1)[-1]

    if file_extension not in {"pdf", "txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 10 MB."
        )

    try:
        if file_extension == "txt":
            extracted_text = contents.decode("utf-8")

        else:
            pdf = PdfReader(BytesIO(contents))

            if pdf.is_encrypted:
                raise HTTPException(
                    status_code=400,
                    detail="Encrypted PDF files are not supported."
                )

            extracted_text = "\n".join(
                page.extract_text() or ""
                for page in pdf.pages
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

    if chunk_size <= 0 or chunk_size > 5000:
        raise HTTPException(
            status_code=400,
            detail="Chunk size must be between 1 and 5000."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="Overlap must be non-negative and smaller than chunk size."
        )

    if strategy not in {"fixed", "recursive"}:
        raise HTTPException(
            status_code=400,
            detail="Strategy must be 'fixed' or 'recursive'."
        )

    chunks = chunk_text(
        extracted_text,
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy
    )    

    return {
        "filename": filename,
        "file_type": file_extension,
        "character_count": len(extracted_text),
        "chunk_count": len(chunks),
        "chunking_strategy": strategy,
        "chunks": chunks
    }
