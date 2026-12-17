
from uuid import UUID, uuid4

from app.services.memory import (
    get_history,
    save_conversation
)

from app.services.query_rewriter import rewrite_question
from app.services.rag import answer_question
from app.services.prompt import MAX_QUESTION_CHARS

from app.services.booking_workflow import (
    handle_booking_message
)

from app.services.booking_execution import (
    finalize_booking
)


def build_fallback_query(
    question: str,
    rewritten_question: str,
    history: list[dict]
) -> str | None:

    if question == rewritten_question:
        return None

    for message in reversed(history):

        if message.get("role") != "user":
            continue

        content = message.get("content", "")

        if not isinstance(content, str):
            continue

        previous_question = content.strip()

        if not previous_question:
            continue

        if previous_question == rewritten_question:
            continue

        fallback_query = (
            f"{previous_question} "
            f"{rewritten_question}"
        )

        if len(fallback_query) > MAX_QUESTION_CHARS:
            return None

        return fallback_query

    return None


async def conversational_answer(
    question: str,
    session_id: str | None = None
) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question must not be empty.")

    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError("Question is too long.")

    # Create or validate session ID
    if session_id is None:

        session_id = str(uuid4())

    else:

        try:

            session_id = str(UUID(session_id))

        except ValueError:

            raise ValueError(
                "Invalid session ID."
            ) from None

    # Check booking intent and active booking state
    booking_result = await handle_booking_message(
        session_id=session_id,
        message=question
    )

    # Handle conversational interview booking
    if booking_result is not None:

        if booking_result["booking_ready"]:

            execution_result = await finalize_booking(
                session_id=session_id,
                booking=booking_result["booking"]
            )

            return {
                "session_id": session_id,
                "question": question,
                "rewritten_question": question,
                "answer": execution_result["answer"],
                "sources": [],
                "mode": "booking",
                "booking_success": (
                    execution_result["booking_success"]
                ),
                "booking": execution_result["booking"]
            }

        return {
            "session_id": session_id,
            "question": question,
            "rewritten_question": question,
            "answer": booking_result["answer"],
            "sources": [],
            "mode": "booking",
            "booking_success": None,
            "booking": None
        }

    # Existing RAG pipeline
    history = await get_history(session_id)

    rewritten_question = await rewrite_question(
        question,
        history
    )

    fallback_query = build_fallback_query(
        question=question,
        rewritten_question=rewritten_question,
        history=history
    )

    if fallback_query:

        result = await answer_question(
            rewritten_question,
            fallback_query=fallback_query
        )

    else:

        result = await answer_question(
            rewritten_question
        )

    # Save only normal RAG conversations
    await save_conversation(
        session_id=session_id,
        question=question,
        answer=result["answer"]
    )

    return {
        "session_id": session_id,
        "question": question,
        "rewritten_question": rewritten_question,
        "answer": result["answer"],
        "sources": result["sources"],
        "mode": "rag",
        "booking_success": None,
        "booking": None
    }
