import json
import logging
import re

from core.config import settings
from core.ollama import ask_ollama
from interviewer.prompts import (
    build_question_generation_prompt,
    build_remaining_question_generation_prompt,
)
from models.schemas import InterviewConfig, Question

logger = logging.getLogger(__name__)


def _extract_json_array(text: str) -> str:
    cleaned = text.strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].lstrip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].lstrip()

    if cleaned.endswith("```"):
        cleaned = cleaned[:-len("```")].rstrip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array found in model response")

    cleaned = cleaned[start:end + 1]

    # Repair common LLM JSON issues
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
                        f"Expected {config.num_questions} questions, "
                        f"got {len(questions)}"
                    )
                return questions
            except Exception:
                if attempt == 1:
                    raise
                logger.warning(
                    "Question generation parse failed, retrying once"
                )
    except Exception as error:
        logger.error(
            "Raw question generation response: %s",
            locals().get("raw_response"),
        )
        raise ValueError(
            f"Question generation failed: {error}"
        ) from error


async def generate_initial_question(config: InterviewConfig) -> list[Question]:
    role = config.role.strip() or "this role"
    domain = config.domain.strip()
    context = f" in {domain}" if domain else ""

    # Generate a role-specific warm-up tied directly to the JD
    # rather than using a static template
    try:
        prompt = (
            "Generate one warm-up interview question for a screening interview.\n\n"
            f"Role: {role}\n"
            f"Domain: {domain or 'general'}\n"
            f"Experience: {config.experience_min}-{config.experience_max} years\n"
            "Job description snippet:\n"
            f"{config.jd.strip()[:400]}\n\n"
            "The question must:\n"
            f"  - Ask the candidate to walk through a recent project or piece of work "
            f"directly relevant to {role}{context}.\n"
            "  - Be open-ended. Not technical yet.\n"
            "  - Feel like the natural first question a real interviewer would ask.\n"
            "  - NOT ask 'tell me about yourself' generically.\n"
            "  - Reference the role or domain specifically.\n\n"
            "Return ONLY the question text as a plain string. "
            "No JSON. No explanation. No quotes around it."
        )
        raw = await ask_ollama(
            messages=[{"role": "user", "content": prompt}],
            model=settings.MODEL_NAME,
            temperature=0.3,
            max_tokens=80,
        )
        question_text = raw.strip().strip('"').strip("'")
        if not question_text or len(question_text) < 20:
            raise ValueError("LLM returned empty or too-short warm-up question")
    except Exception as error:
        logger.warning(
            "LLM warm-up generation failed, using fallback: %s", error
        )
        # Fallback: role-specific (not generic) static question
        question_text = (
            f"To start, could you walk me through a recent project related to "
            f"{role}{context} and what your main responsibilities were?"
        )

    return [
        Question(
            id=1,
            text=question_text,
            rubric=(
                f"A strong answer describes a relevant {role} project with clear "
                "personal ownership, specific technical decisions made, measurable "
                "impact, and honest reflection on challenges or lessons learned. "
                "Vague team-level descriptions without personal ownership score low."
            ),
            difficulty_tag="warm_up",
            weight=10,
        )
    ]


async def generate_remaining_questions(
    config: InterviewConfig, existing_questions: list[Question]
) -> list[Question]:
    remaining_count = max(config.num_questions - len(existing_questions), 0)
    if remaining_count == 0:
        return []

    raw_response = None
    try:
        prompt = build_remaining_question_generation_prompt(
            config, existing_questions
        )
        start_id = len(existing_questions) + 1

        for attempt in range(2):
            raw_response = await ask_ollama(
                messages=[{"role": "user", "content": prompt}],
                model=settings.MODEL_NAME,
                temperature=0.3,
                max_tokens=1800,
            )
            try:
                parsed_questions = _parse_questions(raw_response)
                if len(parsed_questions) != remaining_count:
                    raise ValueError(
                        f"Expected {remaining_count} questions, "
                        f"got {len(parsed_questions)}"
                    )
                return [
                    question.model_copy(
                        update={"id": start_id + index, "weight": 10}
                    )
                    for index, question in enumerate(parsed_questions)
                ]
            except Exception:
                if attempt == 1:
                    raise
                logger.warning(
                    "Remaining question generation parse failed, retrying once"
                )
    except Exception as error:
        logger.error(
            "Raw remaining question generation response: %s",
            locals().get("raw_response"),
        )
        raise ValueError(
            f"Remaining question generation failed: {error}"
        ) from error


def generate_fallback_remaining_questions(
    config: InterviewConfig, existing_questions: list[Question]
) -> list[Question]:
    role = config.role.strip() or "this role"
    domain = config.domain.strip() or "the product domain"

    # Role/domain-interpolated scenario templates.
    # Each is a (text, rubric, difficulty_tag) tuple.
    # No MERN-specific assumptions — all work for any stack.
    templates = [
        (
            f"Walk me through a specific {role} challenge you faced at work — "
            "what was the constraint, what did you personally do, "
            "and what was the result?",
            (
                f"Strong answer names the constraint, the candidate's specific action, "
                f"and a measurable outcome. Generic 'we did X' without personal "
                f"ownership scores low."
            ),
            "core",
        ),
        (
            f"Imagine you joined a {role} team last month and found the codebase had "
            "significant technical debt affecting delivery speed. What would you do "
            "first, and how would you prioritise what to fix?",
            (
                "Strong answer describes an assessment process, evidence-based "
                "prioritisation, incremental delivery strategy, and awareness of "
                "team and business constraints."
            ),
            "core",
        ),
        (
            f"Tell me about the most complex {domain}-related feature you built. "
            "How did you design it, what broke, and what would you do differently?",
            (
                "Strong answer has a concrete architecture or design decision, "
                "a real failure or unexpected problem, and a genuine reflection — "
                "not just 'I'd test more'."
            ),
            "stretch",
        ),
        (
            f"In {domain}, how do you balance shipping fast and keeping quality high? "
            "Give me a real example where you had to make that tradeoff.",
            (
                "Strong answer names an actual project, the specific tradeoff made, "
                "and the consequence — positive or negative — of that decision."
            ),
            "core",
        ),
        (
            "Describe how you handle a situation where requirements changed "
            "significantly mid-project. What did you do and what was the outcome?",
            (
                "Strong answer names a real project, describes the change, "
                "the candidate's decision or escalation, and the actual result."
            ),
            "core",
        ),
        (
            f"What is the most significant performance problem you have debugged in "
            f"a {role} context? How did you find it and fix it?",
            (
                "Strong answer names a specific bottleneck (query, render, memory, "
                "network), the debugging process, the fix implemented, and the "
                "measured improvement."
            ),
            "stretch",
        ),
        (
            f"You are asked to extend an existing {domain} system to support a major "
            "new requirement. Walk me through how you would approach the design.",
            (
                "Strong answer shows system thinking: identifying constraints, "
                "considering existing architecture, proposing an extensible design, "
                "and flagging risks and tradeoffs."
            ),
            "stretch",
        ),
    ]

    remaining_count = max(config.num_questions - len(existing_questions), 0)
    start_id = len(existing_questions) + 1
    questions: list[Question] = []

    for index in range(remaining_count):
        text, rubric, tag = templates[index % len(templates)]
        questions.append(
            Question(
                id=start_id + index,
                text=text,
                rubric=rubric,
                difficulty_tag=tag,
                weight=10,
            )
        )
    return questions