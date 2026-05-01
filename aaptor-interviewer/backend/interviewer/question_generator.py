import json
import logging
import re

from core.config import settings
from core.ollama import ask_ollama
from interviewer.prompts import build_question_generation_prompt
from models.schemas import InterviewConfig, Question

logger = logging.getLogger(__name__)


def _extract_json_array(text: str) -> str:
    cleaned = text.strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json") :].lstrip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```") :].lstrip()

    if cleaned.endswith("```"):
        cleaned = cleaned[: -len("```")].rstrip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array found in model response")

    cleaned = cleaned[start : end + 1]

    # Repair a few common LLM JSON issues.
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")

    return cleaned


def _parse_questions(raw_response: str) -> list[Question]:
    parsed = json.loads(_extract_json_array(raw_response))
    if not isinstance(parsed, list):
        raise ValueError("Question response was not a JSON array")
    return [Question(**item) for item in parsed]


async def generate_questions(config: InterviewConfig) -> list[Question]:
    raw_response = None
    try:
        prompt = build_question_generation_prompt(config)

        for attempt in range(2):
            raw_response = await ask_ollama(
                messages=[{"role": "user", "content": prompt}],
                model=settings.MODEL_NAME,
                temperature=0.3,
                max_tokens=2500,
            )
            try:
                questions = _parse_questions(raw_response)
                if len(questions) != config.num_questions:
                    raise ValueError(
                        f"Expected {config.num_questions} questions, got {len(questions)}"
                    )
                return questions
            except Exception:
                if attempt == 1:
                    raise
                logger.warning("Question generation parse failed, retrying once")
    except Exception as error:
        logger.error("Raw question generation response: %s", locals().get("raw_response"))
        raise ValueError(f"Question generation failed: {error}") from error
