
from app.services.embedding import get_embedding_model


def chunk_text_by_tokens(
    text: str,
    chunk_size: int = 240,
    overlap: int = 40
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    if not text.strip():
        return []

    model = get_embedding_model()
    tokenizer = model.tokenizer

    max_tokens = (
        model.max_seq_length
        - tokenizer.num_special_tokens_to_add(pair=False)
    )

    if chunk_size > max_tokens:
        raise ValueError(
            f"Chunk size cannot exceed {max_tokens} tokens."
        )

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True
    )

    offsets = encoded["offset_mapping"]
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(offsets), step):
        end = min(start + chunk_size, len(offsets))

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk = text[char_start:char_end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(offsets):
            break

    return chunks
