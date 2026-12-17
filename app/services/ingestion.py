
import asyncio
from uuid import uuid4

from app.services.token_chunking import chunk_text_by_tokens
from app.services.embedding import generate_embeddings
from app.services.vector_store import store_chunks


async def ingest_document(
    filename: str,
    text: str
) -> dict:

    if not text.strip():
        raise ValueError("Document contains no readable text.")

    document_id = str(uuid4())

    chunks = await asyncio.to_thread(
        chunk_text_by_tokens,
        text
    )

    if not chunks:
        raise ValueError("No valid chunks were generated.")

    embeddings = await generate_embeddings(chunks)

    stored_count = await store_chunks(
        document_id=document_id,
        filename=filename,
        chunks=chunks,
        embeddings=embeddings
    )

    if stored_count != len(chunks):
        raise RuntimeError(
            "Not all document chunks were stored successfully."
        )

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks_created": len(chunks),
        "chunks_stored": stored_count,
        "status": "success"
    }
