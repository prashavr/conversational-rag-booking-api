
import asyncio

from app.services.embedding import (
    generate_embeddings,
    get_embedding_model
)
from app.services.vector_store import search_chunks
from app.services.llm import generate_answer
from app.services.prompt import (
    build_rag_prompt,
    MAX_CONTEXT_CHARS,
    MAX_QUESTION_CHARS,
    NO_CONTEXT_ANSWER
)


TOP_K = 5
MIN_RELEVANCE_SCORE = 0.35
RELATIVE_RELEVANCE_RATIO = 0.70


def validate_question(question: str) -> None:
    model = get_embedding_model()

    tokens = model.tokenizer.encode(
        question,
        add_special_tokens=True,
        truncation=False
    )

    if len(tokens) > model.max_seq_length:
        raise ValueError(
            "Question exceeds the embedding token limit."
        )


async def answer_question(question: str) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question must not be empty.")

    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError("Question is too long.")

    await asyncio.to_thread(validate_question, question)

    embeddings = await generate_embeddings([question])

    results = await search_chunks(
        embeddings[0],
        limit=TOP_K
    )

    # Calculate the dynamic relevance threshold
    best_score = max(
        (result["score"] for result in results),
        default=0.0
    )

    effective_threshold = max(
        MIN_RELEVANCE_SCORE,
        best_score * RELATIVE_RELEVANCE_RATIO
    )

    context_chunks = []
    sources = []
    remaining = MAX_CONTEXT_CHARS

    for result in results:

        # Exclude low-relevance search results
        if result["score"] < effective_threshold:
            continue

        payload = result.get("payload") or {}
        text = payload.get("text", "").strip()

        if not text:
            continue

        source_number = len(sources) + 1

        section = f"[Source {source_number}]\n{text}\n\n"

        if len(section) > remaining:
            break

        context_chunks.append(text)

        sources.append({
            "source_number": source_number,
            "document_id": payload.get("document_id"),
            "filename": payload.get("filename"),
            "chunk_index": payload.get("chunk_index"),
            "score": result["score"],
            "text": text
        })

        remaining -= len(section)

    # Return a fallback answer when no relevant context exists
    if not context_chunks:
        return {
            "question": question,
            "answer": NO_CONTEXT_ANSWER,
            "sources": []
        }

    # Construct the grounded RAG prompt
    prompt = build_rag_prompt(
        question=question,
        context_chunks=context_chunks
    )

    # Generate the answer using Ollama
    answer = await generate_answer(prompt)

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }
