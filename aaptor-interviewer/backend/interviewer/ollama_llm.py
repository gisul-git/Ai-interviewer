import uuid
import httpx
import re
from typing import Any

from livekit.agents import llm
from livekit.agents.llm.chat_context import ChatContext
from livekit.agents.llm.tool_context import Tool, ToolChoice
from livekit.agents.llm.llm import LLMStream as BaseLLMStream
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS, NotGivenOr, NOT_GIVEN

from core.config import settings


def _sanitize_voice_reply(content: str) -> str:
    cleaned = content.replace(settings.STT_UNCLEAR_TOKEN, "").strip()
    cleaned = re.sub(r"\(note:.*?\)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\[note:.*?\]", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class OllamaLLM(llm.LLM):
    def __init__(
        self,
        *,
        model: str | None = None,
        url: str | None = None,
        temperature: float = 0.6,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        self._model = model or settings.MODEL_NAME
        self._url = (url or settings.OLLAMA_URL).rstrip("/")
        self._temperature = temperature
        self._max_tokens = max_tokens or settings.VOICE_MAX_TOKENS
        self._client = httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT)

    @property
    def model(self) -> str:
        return self._model  

    @property
    def provider(self) -> str:
        return "ollama"

    async def aclose(self) -> None:
        await self._client.aclose()

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        return OllamaLLMStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            model=self._model,
            url=self._url,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            client=self._client,
        )


class OllamaLLMStream(BaseLLMStream):
    def __init__(
        self,
        llm_v: llm.LLM,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool],
        conn_options: APIConnectOptions,
        model: str,
        url: str,
        temperature: float,
        max_tokens: int,
        client: httpx.AsyncClient,
    ) -> None:
        super().__init__(llm_v, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._model = model
        self._url = url
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = client

    async def _run(self) -> None:
        messages, _ = self._chat_ctx.to_provider_format(format="openai")
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        try:
            response = await self._client.post(
                f"{self._url}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as error:
            raise RuntimeError(f"Ollama voice LLM request failed: {error}") from error

        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise RuntimeError("Ollama voice LLM returned an unexpected response")

        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None
        content = None
        if isinstance(message, dict):
            content = message.get("content") or message.get("text")
        if content is None:
            content = choice.get("content") or choice.get("text")

        if content is None:
            raise RuntimeError("Ollama voice LLM returned an empty response")

        content = _sanitize_voice_reply(str(content))
        if not content:
            content = "Could you repeat that once?"

        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=str(uuid.uuid4()),
                delta=llm.ChoiceDelta(role="assistant", content=content),
            )
        )
