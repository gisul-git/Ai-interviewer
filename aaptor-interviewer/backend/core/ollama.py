import httpx
from typing import Any

from core.config import settings


class OllamaError(Exception):
    pass


def _format_response(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        raise OllamaError("Ollama response is missing choices")

    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if isinstance(message, dict):
        return message.get("content") or message.get("text") or ""

    return choice.get("content") or choice.get("text") or ""


async def _ollama_request(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = settings.OLLAMA_URL.rstrip("/") + path
    async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT) as client:
        try:
            response = await client.post(url, json=payload)
        except Exception as error:
            message = str(error) or error.__class__.__name__
            raise OllamaError(f"Ollama request failed: {message}") from error

    if response.status_code != 200:
        body = response.text
        raise OllamaError(
            f"Ollama request failed with status {response.status_code}: {body}"
        )

    try:
        return response.json()
    except Exception as error:
        raise OllamaError(f"Invalid Ollama JSON response: {error}") from error


async def ask_ollama(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.6,
    max_tokens: int = 200,
) -> str:
    payload: dict[str, Any] = {
        "model": model or settings.MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    response = await _ollama_request("/v1/chat/completions", payload)
    reply = _format_response(response)
    if reply is None:
        raise OllamaError("Ollama returned an empty assistant response")
    return str(reply).strip()
