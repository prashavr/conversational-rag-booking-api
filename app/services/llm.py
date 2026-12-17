
import httpx

from app.core.config import settings


async def generate_answer(prompt: str) -> str:

    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")

    payload = {
        "model": settings.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": 512
        }
    }

    async with httpx.AsyncClient(
        timeout=settings.OLLAMA_TIMEOUT
    ) as client:

        response = await client.post(
            f"{settings.OLLAMA_URL}/api/generate",
            json=payload
        )

        response.raise_for_status()

        data = response.json()

    answer = data.get("response", "").strip()

    if not answer:
        raise RuntimeError("LLM returned an empty response.")

    return answer
