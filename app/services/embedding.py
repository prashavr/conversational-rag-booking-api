
import asyncio
from functools import lru_cache

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )



def encode_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()

    for index, text in enumerate(texts):
        token_ids = model.tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )

        if len(token_ids) > model.max_seq_length:
            raise ValueError(
                f"Text at index {index} exceeds the model's "
                f"maximum sequence length of "
                f"{model.max_seq_length} tokens."
            )

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()



async def generate_embeddings(
    texts: list[str]
) -> list[list[float]]:

    if not texts:
        return []

    return await asyncio.to_thread(encode_texts, texts)
