import logging
import mimetypes
from pathlib import Path
from typing import Any

import httpx

from core.config import settings

logger = logging.getLogger(__name__)


def _require_url(url: str, service_name: str) -> str:
    normalized = url.strip()
    if not normalized:
        raise RuntimeError(f"{service_name} endpoint URL is not configured")
    return normalized


def _extract_text(payload: Any) -> str:
    if isinstance(payload, dict):
        text = payload.get("text") or payload.get("transcript") or payload.get("result")
        if text is not None:
            return str(text).strip()
    if isinstance(payload, str):
        return payload.strip()
    raise RuntimeError(f"Remote STT returned an unexpected response: {payload!r}")


def transcribe_audio_file(audio_path: Path) -> str:
    url = _require_url(settings.REMOTE_STT_URL, "Remote STT")
    field_name = settings.REMOTE_STT_FILE_FIELD.strip() or "file"
    content_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"

    logger.info("Sending audio to remote STT", extra={"remote_stt_url": url})
    with audio_path.open("rb") as audio_file:
        files = {
            field_name: (audio_path.name, audio_file, content_type),
        }
        with httpx.Client(timeout=settings.REMOTE_SPEECH_TIMEOUT_SECONDS) as client:
            response = client.post(url, files=files)

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise RuntimeError(
            f"Remote STT failed with HTTP {response.status_code}: {response.text[:500]}"
        ) from error

    try:
        payload = response.json()
    except ValueError as error:
        raise RuntimeError(
            f"Remote STT returned non-JSON response: {response.text[:500]}"
        ) from error

    return _extract_text(payload)


def synthesize_to_file(text: str, output_path: Path) -> None:
    url = _require_url(settings.REMOTE_TTS_URL, "Remote TTS")
    logger.info("Sending text to remote TTS", extra={"remote_tts_url": url})

    with httpx.Client(timeout=settings.REMOTE_TTS_TIMEOUT_SECONDS) as client:
        response = client.post(url, json={"text": text})

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise RuntimeError(
            f"Remote TTS failed with HTTP {response.status_code}: {response.text[:500]}"
        ) from error

    if not response.content:
        raise RuntimeError("Remote TTS returned an empty audio response")

    output_path.write_bytes(response.content)
