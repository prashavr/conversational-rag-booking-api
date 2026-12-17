from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams

from app.core.config import settings
from app.services.embedding import EMBEDDING_DIMENSION

from uuid import uuid5, NAMESPACE_URL
from qdrant_client.models import PointStruct


COLLECTION_NAME = "document_chunks"

client = AsyncQdrantClient(
    url=settings.QDRANT_URL
)



async def ensure_collection():
    exists = await client.collection_exists(
        collection_name=COLLECTION_NAME
    )

    if not exists:
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSION,
                distance=Distance.COSINE
            )
        )
        return

    collection = await client.get_collection(
        collection_name=COLLECTION_NAME
    )

    vectors = collection.config.params.vectors

    if not isinstance(vectors, VectorParams):
        raise ValueError(
            "Unsupported collection vector configuration."
        )

    if vectors.size != EMBEDDING_DIMENSION:
        raise ValueError(
            "Collection embedding dimension mismatch."
        )

    if vectors.distance != Distance.COSINE:
        raise ValueError(
            "Collection distance metric mismatch."
        )



async def store_chunks(
    document_id: str,
    filename: str,
    chunks: list[str],
    embeddings: list[list[float]]
) -> int:

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if not chunks:
        return 0

    for vector in embeddings:
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError("Invalid embedding dimension.")

    await ensure_collection()

    points = [
        PointStruct(
           id=str(uuid5(
    NAMESPACE_URL,
    f"{document_id}:{index}"
)),
            vector=vector,
            payload={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": index,
                "text": chunk
            }
        )
        for index, (chunk, vector) in enumerate(
            zip(chunks, embeddings)
        )
    ]

    await client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    return len(points)


async def search_chunks(
    query_embedding: list[float],
    limit: int = 5
) -> list[dict]:

    if len(query_embedding) != EMBEDDING_DIMENSION:
        raise ValueError("Invalid query embedding dimension.")

    if limit < 1:
        raise ValueError("Limit must be positive.")

    await ensure_collection()

    response = await client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=limit,
        with_payload=True
    )

    return [
        {
            "id": str(point.id),
            "score": point.score,
            "payload": point.payload
        }
        for point in response.points
    ]
