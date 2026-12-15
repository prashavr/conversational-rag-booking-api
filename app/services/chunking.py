
def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    strategy: str = "recursive"
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    if strategy not in {"fixed", "recursive"}:
        raise ValueError("Strategy must be 'fixed' or 'recursive'.")

    if not text or not text.strip():
        return []

    chunks = []

    if strategy == "fixed":
        step = chunk_size - overlap

        for start in range(0, len(text), step):
            chunk = text[start:start + chunk_size]

            if chunk.strip():
                chunks.append(chunk.strip())

        return chunks

    # Recursive character chunking:
    # Prefer paragraphs, then lines, then spaces.
    separators = ["\n\n", "\n", " ", ""]

    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            for separator in separators:
                if not separator:
                    continue

                boundary = text.rfind(separator, start, end)

                if boundary > start:
                    end = boundary + len(separator)
                    break

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = end - overlap
        start = max(next_start, start + 1)

    return chunks
