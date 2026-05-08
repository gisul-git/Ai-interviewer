import asyncio
import json
import logging
import re
import tempfile
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from livekit import api as livekit_api
from livekit.protocol.agent_dispatch import CreateAgentDispatchRequest
from pydantic import BaseModel

from core.ollama import ask_ollama

from core.config import settings
from interviewer.question_generator import (
    generate_fallback_remaining_questions,
    generate_initial_question,
    generate_remaining_questions,
)
from interviewer.prompts import (
    build_answer_assessment_prompt,
    build_answer_reaction_prompt,
    build_dynamic_follow_up_prompt,
    build_interview_scorer_prompt,
    build_interviewer_system_prompt,
    build_scoring_prompt,
)
from interviewer.session_manager import session_manager
from models.schemas import (
    ChatRequest,
    InterviewConfig,
    Question,
    SessionState,
    SetupRequest,
    Turn,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/interview")
_question_plan_tasks: dict[str, asyncio.Task] = {}
_livekit_setup_tasks: dict[str, asyncio.Task] = {}

# Give Ollama enough time to generate the follow-up. The frontend chat timeout
# is longer than this, so fallback should only happen when the model truly fails.
ANSWER_ASSESSMENT_TIMEOUT_SECONDS = 12.0
DYNAMIC_FOLLOWUP_TIMEOUT_SECONDS = 45.0
ANSWER_REACTION_TIMEOUT_SECONDS = 2.5


def _log_error(error: Exception) -> str:
    return str(error) or error.__class__.__name__


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```json"):
        stripped = stripped[len("```json") :].lstrip()
    elif stripped.startswith("```"):
        stripped = stripped[len("```") :].lstrip()
    if stripped.endswith("```"):
        stripped = stripped[: -len("```")].rstrip()
    return stripped


def _build_question_bank_from_questions(questions: list[Question]) -> dict:
    bank = {
        "warmup": [],
        "surface": [],
        "depth": [],
        "scenario": [],
        "resume_crosscheck": [],
        "edge_cases": [],
    }
    for question in questions:
        text = question.text
        lowered = text.lower()
        if question.difficulty_tag == "warm_up":
            bank["warmup"].append(text)
        elif "scenario" in lowered or "imagine" in lowered or "situation" in lowered:
            bank["scenario"].append(text)
        elif "project" in lowered or "resume" in lowered or "mentioned" in lowered:
            bank["resume_crosscheck"].append(text)
        elif question.difficulty_tag == "stretch" or "break" in lowered or "scale" in lowered:
            bank["edge_cases"].append(text)
        else:
            bank["surface"].append(text)
            bank["depth"].append(f"Why did you choose that approach, and when would it be the wrong choice?")
    if not bank["warmup"]:
        bank["warmup"].append("Tell me about yourself and what drew you to this role.")
    return bank


async def _complete_question_plan(session_id: str) -> None:
    session = await session_manager.get_session(session_id)
    if not session:
        logger.warning("Cannot complete question plan; session not found: %s", session_id)
        return
    if len(session.questions) >= session.config.num_questions:
        return

    fallback_questions = generate_fallback_remaining_questions(
        session.config, session.questions
    )
    if fallback_questions:
        fallback_plan = [*session.questions, *fallback_questions]
        await session_manager.replace_questions(session_id, fallback_plan)
        logger.info(
            "Saved fallback question plan for session %s: %s/%s questions",
            session_id,
            len(fallback_plan),
            session.config.num_questions,
        )

    remaining_questions = await generate_remaining_questions(
        session.config, session.questions
    )
    latest_session = await session_manager.get_session(session_id)
    if not latest_session:
        logger.warning("Cannot save question plan; session not found: %s", session_id)
        return
    if len(latest_session.questions) >= latest_session.config.num_questions:
        return

    completed_questions = [*latest_session.questions, *remaining_questions]
    await session_manager.replace_questions(session_id, completed_questions)
    logger.info(
        "Completed question plan for session %s: %s/%s questions",
        session_id,
        len(completed_questions),
        latest_session.config.num_questions,
    )


def _start_question_plan_task(session_id: str) -> None:
    task = _question_plan_tasks.get(session_id)
    if task and not task.done():
        return

    async def runner() -> None:
        try:
            await _complete_question_plan(session_id)
        except Exception as error:
            logger.exception(
                "Background question generation failed for session %s: %s",
                session_id,
                error,
            )

    _question_plan_tasks[session_id] = asyncio.create_task(runner())


async def _ensure_question_plan(session_id: str) -> None:
    session = await session_manager.get_session(session_id)
    if not session or len(session.questions) >= session.config.num_questions:
        return

    task = _question_plan_tasks.get(session_id)
    if task and not task.done():
        await task

    session = await session_manager.get_session(session_id)
    if session and len(session.questions) < session.config.num_questions:
        await _complete_question_plan(session_id)


def _build_livekit_token(room_name: str, session_id: str, candidate_name: str) -> str:
    return (
        livekit_api.AccessToken(
            settings.LIVEKIT_API_KEY,
            settings.LIVEKIT_API_SECRET,
        )
        .with_identity(f"candidate-{session_id[:8]}")
        .with_name(candidate_name)
        .with_grants(
            livekit_api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
            )
        )
        .to_jwt()
    )


async def _setup_livekit_room(room_name: str, session_id: str) -> None:
    lk = livekit_api.LiveKitAPI(
        url=settings.livekit_url,
        api_key=settings.LIVEKIT_API_KEY,
        api_secret=settings.LIVEKIT_API_SECRET,
    )
    await lk.room.create_room(
        livekit_api.CreateRoomRequest(
            name=room_name,
            metadata=json.dumps({"session_id": session_id}),
            empty_timeout=300,
        )
    )
    await lk.agent_dispatch.create_dispatch(
        CreateAgentDispatchRequest(
            room=room_name,
            metadata=json.dumps({"session_id": session_id}),
        )
    )


def _start_livekit_setup_task(room_name: str, session_id: str) -> None:
    task = _livekit_setup_tasks.get(session_id)
    if task and not task.done():
        return

    async def runner() -> None:
        try:
            await asyncio.wait_for(
                _setup_livekit_room(room_name, session_id),
                timeout=settings.LIVEKIT_SETUP_TIMEOUT_SECONDS,
            )
        except Exception as error:
            logger.warning(
                "Background LiveKit setup failed for session %s: %s",
                session_id,
                error,
            )

    _livekit_setup_tasks[session_id] = asyncio.create_task(runner())


async def _run_question_plan_background(session_id: str) -> None:
    current_task = asyncio.current_task()
    if current_task:
        _question_plan_tasks[session_id] = current_task
    try:
        await _complete_question_plan(session_id)
    except Exception as error:
        logger.exception(
            "Background question generation failed for session %s: %s",
            session_id,
            error,
        )


async def _run_livekit_setup_background(room_name: str, session_id: str) -> None:
    current_task = asyncio.current_task()
    if current_task:
        _livekit_setup_tasks[session_id] = current_task
    try:
        await asyncio.wait_for(
            _setup_livekit_room(room_name, session_id),
            timeout=settings.LIVEKIT_SETUP_TIMEOUT_SECONDS,
        )
    except Exception as error:
        logger.warning(
            "Background LiveKit setup failed for session %s: %s",
            session_id,
            error,
        )


def _schedule_detached(coro_factory) -> None:
    async def delayed_runner() -> None:
        await asyncio.sleep(5.0)
        await coro_factory()

    asyncio.create_task(delayed_runner())


def _schedule_threaded(coro_factory, delay_seconds: float = 5.0) -> None:
    def runner() -> None:
        time.sleep(delay_seconds)
        asyncio.run(coro_factory())

    threading.Thread(target=runner, daemon=True).start()


class ScoreRequest(BaseModel):
    session_id: str


class SpeakRequest(BaseModel):
    text: str
    session_id: str


def _first_name(full_name: str) -> str:
    return full_name.strip().split()[0] if full_name.strip() else "there"


def _answer_acknowledgement(answer: str) -> str:
    word_count = len(answer.split())
    if word_count < 8:
        return "I need a bit more detail before we move on."
    if word_count < 30:
        return "That gives me a useful snapshot of your approach."
    return "That example helps me understand how you think through the work."


def _answer_has_knowledge_gap(candidate_answer: str) -> bool:
    normalized = candidate_answer.lower().strip()
    gap_phrases = (
        "i don't know",
        "i dont know",
        "don't know",
        "dont know",
        "do not know",
        "no idea",
        "not sure",
        "can't say",
        "cannot say",
        "don't have enough knowledge",
        "dont have enough knowledge",
        "do not have enough knowledge",
        "switch to the next question",
        "next question please",
        "i'm not aware",
        "im not aware",
    )
    return any(phrase in normalized for phrase in gap_phrases)


def _contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


BUZZWORDS = [
    "synergy", "leverage", "paradigm", "scalable", "cloud-native",
    "microservices", "agile", "blockchain", "ai-driven", "data-driven",
    "robust", "seamless", "cutting-edge", "innovative", "best practices",
    "full-stack", "end-to-end", "holistic", "dynamic", "ecosystem",
]

DEFLECTION_PHRASES = [
    "great question", "that's a really good question", "fantastic question",
    "i love this company", "you're a great interviewer", "amazing opportunity",
]

VAGUE_PHRASES = [
    "i've worked with it", "i know it well", "i have experience in",
    "i'm familiar with", "i've used it before", "i've dealt with",
]

HYPOTHETICAL_SIGNALS = [
    "i would", "i'd probably", "i think i would", "in that case i would",
    "my approach would be", "i'd likely",
]

REFUSAL_PHRASES = [
    "don't want to answer", "don't want to respond", "rather not say",
    "rather not answer", "skip this", "skip that", "pass on this",
    "i'll pass", "not going to answer", "prefer not to", "prefer not to discuss",
]

EARLY_END_PHRASES = [
    "i'm done", "want to stop", "want to end", "i need to go", "i want to finish",
    "can we end this", "end the interview",
]

CONFIDENTIAL_PHRASES = [
    "confidential", "nda", "non-disclosure", "proprietary",
    "not allowed to say", "can't share", "cannot share", "can't disclose",
]

REPEAT_PHRASES = [
    "repeat that", "say that again", "didn't catch", "pardon",
    "come again", "what was the question", "could you repeat", "can you repeat",
    "please repeat", "repeat the question", "sorry what",
    "can you explain", "i didn't understand", "i didnt understand",
    "what do you mean", "describe more in depth", "explain the question",
    "what kind of question",
]

DISTRESS_PHRASES = [
    "i'm nervous", "really anxious", "i'm blanking", "my mind went blank",
    "i'm so stressed", "bad day", "i'm panicking", "i'm freezing up",
]


def classify_answer(transcript: str, current_question: str, session: SessionState) -> dict:
    t = transcript.lower().strip()
    words = t.split()
    word_count = len(words)
    flags = {
        "behaviour": None,
        "action": None,
        "response": None,
        "log_as": None,
        "is_weak": False,
        "is_buzzword_heavy": False,
        "is_textbook": False,
        "is_vague_claim": False,
        "is_hypothetical": False,
        "is_flattery": False,
        "is_deflection": False,
        "probe_instruction": None,
        "score_penalty": 0.0,
        "flag_names": [],
    }

    if any(phrase in t for phrase in EARLY_END_PHRASES):
        flags.update(
            {
                "behaviour": "early_end",
                "action": "end_interview",
                "response": f"Of course - thanks so much for your time today, {_first_name(session.config.candidate_name)}. We'll be in touch.",
                "log_as": "early_end_requested",
            }
        )
        return flags

    if any(phrase in t for phrase in REFUSAL_PHRASES):
        flags.update(
            {
                "behaviour": "refusal",
                "action": "acknowledge_and_move_on",
                "response": "Of course, no problem - let's move to something else.",
                "log_as": "refused",
            }
        )
        return flags

    if any(_contains_phrase(t, phrase) for phrase in CONFIDENTIAL_PHRASES):
        flags.update(
            {
                "behaviour": "confidentiality",
                "action": "offer_general_version",
                "response": "Totally understandable. Can you speak to the general approach without the specific details?",
                "log_as": "confidential_claimed",
            }
        )
        return flags

    if any(phrase in t for phrase in REPEAT_PHRASES):
        flags.update(
            {
                "behaviour": "repeat_request",
                "action": "repeat_question",
                "response": f"Of course - {current_question}",
            }
        )
        return flags

    if any(phrase in t for phrase in DISTRESS_PHRASES):
        flags.update(
            {
                "behaviour": "distress",
                "action": "pause_and_comfort",
                "response": "That's completely normal - take a breath, there's no rush at all.",
                "log_as": "candidate_expressed_anxiety",
            }
        )
        return flags

    dont_know_signals = [
        "i don't know", "i dont know", "no idea", "not sure", "idk",
        "haven't heard of", "not familiar", "never used",
    ]
    if any(phrase in t for phrase in dont_know_signals):
        if session.dont_know_count >= 2:
            flags.update(
                {
                    "behaviour": "repeated_dont_know",
                    "action": "shift_to_strengths",
                    "response": "Let's try a different angle - tell me about something technical you've worked on recently that you're proud of.",
                    "log_as": "repeated_knowledge_gaps",
                    "score_penalty": 0.5,
                    "probe_instruction": "short_answer",
                }
            )
        else:
            flags.update(
                {
                    "behaviour": "dont_know",
                    "action": "probe",
                    "log_as": "unanswered",
                    "score_penalty": 0.3,
                    "probe_instruction": "knowledge_gap_recovery",
                }
            )
        return flags

    if word_count < 8:
        flags["is_weak"] = True
        flags["probe_instruction"] = "short_answer"
        flags["flag_names"].append("short_answer")

    buzzword_hits = sum(1 for buzzword in BUZZWORDS if buzzword in t)
    if buzzword_hits >= 2 and word_count < 40:
        flags["is_buzzword_heavy"] = True
        flags["probe_instruction"] = "demand_concrete_example"
        flags["score_penalty"] += 0.5
        flags["flag_names"].append("buzzword_heavy")

    if any(phrase in t for phrase in DEFLECTION_PHRASES):
        flags["is_flattery"] = True
        if not flags["probe_instruction"]:
            flags["probe_instruction"] = "ignore_flattery_continue"
        flags["flag_names"].append("flattery_attempts")

    if any(phrase in t for phrase in VAGUE_PHRASES) and word_count < 25:
        flags["is_vague_claim"] = True
        flags["probe_instruction"] = "demand_specific_project"
        flags["score_penalty"] += 0.3
        flags["flag_names"].append("vague_experience_claims")

    hypothetical_hits = sum(1 for signal in HYPOTHETICAL_SIGNALS if signal in t)
    if hypothetical_hits >= 2:
        flags["is_hypothetical"] = True
        flags["probe_instruction"] = "pin_to_reality"
        flags["score_penalty"] += 0.5
        flags["flag_names"].append("hypothetical_framing")

    if any(
        phrase in t
        for phrase in [
            "is defined as", "refers to", "is a type of", "is when you",
            "is the process of", "stands for",
        ]
    ):
        flags["is_textbook"] = True
        flags["probe_instruction"] = "demand_personal_experience"
        flags["score_penalty"] += 0.3
        flags["flag_names"].append("textbook_recitation")

    if flags["flag_names"]:
        flags["log_as"] = flags["flag_names"][0]
    return flags


def _clarify_current_question(question: Question) -> str:
    return (
        f"Of course. The question is: {question.text} "
        "In simple terms, I want one concrete example with the situation, what you personally did, and what happened as a result."
    )


def _clarify_active_prompt(question: Question, active_prompt: str) -> str:
    prompt = active_prompt.strip() or question.text
    if prompt != question.text:
        lowered = prompt.lower()
        if "realistic alternative" in lowered or "alternative" in lowered:
            return (
                "By alternative, I mean another viable implementation for the same feature. "
                "For example, React Query versus Redux or manual useEffect fetching, local component state versus a shared store, or a REST resource endpoint versus a page-specific endpoint. "
                "Pick the alternative you considered and explain why your choice was better for this case."
            )
        if "tradeoff" in lowered:
            return (
                "By tradeoff, I mean what your choice gave you and what it made harder. "
                "For example, React Query can reduce manual loading and cache code, but you still have to handle stale data, invalidation, and refetch timing. "
                "Tell me one benefit and one downside of the approach you described."
            )
        if "failure mode" in lowered or "break" in lowered:
            return (
                "I am asking what is most likely to go wrong when the feature grows or gets real traffic. "
                "For a React feature, that could be stale server data, unnecessary re-renders, race conditions, slow API responses, or state living in the wrong place. "
                "Pick the most likely failure and explain how you would catch or fix it."
            )
        return (
            f"Of course. The follow-up question is: {prompt} "
            "In simple terms, I want you to explain the reasoning, tradeoff, or failure mode behind the answer you just gave."
        )
    return _clarify_current_question(question)


def _knowledge_gap_recovery(question: Question, attempt: int) -> str:
    if attempt <= 0:
        return (
            f"Let me simplify the same question: {question.text} "
            "Take a guess based on what you know. How would you start thinking about the API, data model, or frontend state flow?"
        )
    return (
        f"Let's try one last angle on the same question: {question.text} "
        "If you had to learn this this week, what would you look up first and why?"
    )


ANSWER_ANCHOR_STOP_WORDS = {
    "about", "actually", "after", "again", "always", "answer", "because",
    "before", "being", "build", "built", "candidate", "could", "design",
    "doing", "feature", "first", "front-end", "frontend", "handle", "having",
    "interview", "question", "really", "should", "something", "specific", "start", "their", "there",
    "these", "thing", "think", "through", "usually", "using", "would", "worked",
    "working", "your",
}

GENERIC_FOLLOW_UP_PHRASES = {
    "can you explain more",
    "can you elaborate",
    "could you elaborate",
    "expand on that",
    "tell me more",
    "realistic alternative",
    "why did you choose react",
    "why choose react",
}

TECH_ANCHORS = [
    "server state", "local state", "optimistic update", "react query",
    "redux", "zustand", "context api", "useeffect", "usememo", "hooks",
    "next.js", "typescript", "tailwind", "supabase", "firebase", "clerk",
    "auth0", "reactjs", "react", "rest", "graphql", "endpoint", "mongodb",
    "postgres", "sql", "database", "schema", "index", "cache", "api",
    "authentication", "authorization", "jwt", "oauth", "websocket",
    "microservice", "docker", "kubernetes", "request batching",
    "event batching", "batching", "chunking", "queue", "redis", "state",
]


def _normalize_answer_for_matching(candidate_answer: str) -> str:
    normalized = candidate_answer.lower()
    replacements = {
        "react.js": "reactjs",
        "react js": "reactjs",
        "super base": "supabase",
        "superbase": "supabase",
        "super-base": "supabase",
        "clark": "clerk",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    return normalized


def _extract_answer_anchor(candidate_answer: str) -> str:
    normalized = _normalize_answer_for_matching(candidate_answer)
    for anchor in TECH_ANCHORS:
        if _contains_phrase(normalized, anchor):
            return anchor

    words = [
        word
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9+-]{4,}", normalized)
        if word not in ANSWER_ANCHOR_STOP_WORDS
    ]
    if not words:
        return ""

    frequency: dict[str, int] = {}
    for word in words:
        frequency[word] = frequency.get(word, 0) + 1
    return max(frequency, key=lambda word: (frequency[word], len(word)))


def _display_anchor(anchor: str) -> str:
    display = {
        "react": "React",
        "reactjs": "React",
        "request batching": "request batching",
        "event batching": "event batching",
        "batching": "batching",
        "chunking": "chunking",
        "react query": "React Query",
        "redux": "Redux",
        "zustand": "Zustand",
        "context api": "Context API",
        "next.js": "Next.js",
        "typescript": "TypeScript",
        "tailwind": "Tailwind",
        "supabase": "Supabase",
        "firebase": "Firebase",
        "clerk": "Clerk",
        "auth0": "Auth0",
        "useeffect": "useEffect",
        "usememo": "useMemo",
        "api": "API",
        "rest": "REST",
        "graphql": "GraphQL",
        "mongodb": "MongoDB",
        "postgres": "Postgres",
        "sql": "SQL",
        "jwt": "JWT",
        "oauth": "OAuth",
        "redis": "Redis",
        "docker": "Docker",
        "kubernetes": "Kubernetes",
    }
    return display.get(anchor, anchor)


def _mentioned_technologies(candidate_answer: str) -> set[str]:
    normalized = _normalize_answer_for_matching(candidate_answer)
    technologies: set[str] = set()
    for anchor in TECH_ANCHORS:
        if _contains_phrase(normalized, anchor):
            technologies.add(anchor)
    return technologies


def _extract_feature_phrase(candidate_answer: str) -> str:
    normalized = _normalize_answer_for_matching(candidate_answer)
    feature_patterns = [
        ("appointment booking flow", ["appoint doctors", "appointment", "book doctor", "doctor booking"]),
        ("medical reports flow", ["medical reports", "reports"]),
        ("emergency alert flow", ["emergency alert", "alert number", "emergency"]),
        ("user dashboard", ["dashboard"]),
        ("authentication flow", ["login", "sign up", "authentication", "auth"]),
        ("heavy request processing flow", ["heavy chunks", "heavy request", "heavier data", "batching", "chunking"]),
    ]
    for feature, triggers in feature_patterns:
        if any(trigger in normalized for trigger in triggers):
            return feature
    return ""


def _extract_answer_key_points(candidate_answer: str) -> list[str]:
    key_points: list[str] = []
    for technology in sorted(_mentioned_technologies(candidate_answer)):
        display = _display_anchor(technology)
        if display not in key_points:
            key_points.append(display)

    feature = _extract_feature_phrase(candidate_answer)
    if feature and feature not in key_points:
        key_points.append(feature)

    context = _extract_context_phrase(candidate_answer)
    if context and context not in key_points:
        key_points.append(context)

    normalized = _normalize_answer_for_matching(candidate_answer)
    ownership_patterns = [
        ("frontend screens", ["frontend screens", "front-end screens", "screens"]),
        ("API calls", ["api calls", "connected api", "api integration"]),
        ("data flow", ["data flow", "managed the data", "data management"]),
        ("auth flow", ["auth", "authentication", "login", "session"]),
        ("medical reports", ["medical reports", "reports"]),
    ]
    for label, triggers in ownership_patterns:
        if any(trigger in normalized for trigger in triggers) and label not in key_points:
            key_points.append(label)

    return key_points[:8]


def _extract_context_phrase(candidate_answer: str) -> str:
    normalized = _normalize_answer_for_matching(candidate_answer)
    matches = re.findall(
        r"(?:a |an |the |my |our )?((?:[a-z][a-z0-9+-]*\s+){0,4}"
        r"(?:system|app|application|dashboard|portal|workflow|platform|project))",
        normalized,
    )
    generic = {"system", "app", "application", "dashboard", "project"}
    for match in matches:
        phrase = " ".join(match.split())
        phrase = re.sub(
            r"^(i\s+was\s+building|i\s+built|we\s+built|built|created|developed|worked on|made|designed)\s+",
            "",
            phrase,
        )
        phrase = re.sub(r"^(a|an|the|my|our)\s+", "", phrase)
        if phrase not in generic:
            return phrase
    return ""


def _answer_reference_terms(candidate_answer: str) -> set[str]:
    normalized = _normalize_answer_for_matching(candidate_answer)
    terms = {
        word
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9+-]{3,}", normalized)
        if word not in ANSWER_ANCHOR_STOP_WORDS
    }
    for anchor in TECH_ANCHORS:
        if _contains_phrase(normalized, anchor):
            terms.add(anchor)
    return terms


def _message_references_answer(message: str, candidate_answer: str) -> bool:
    lowered = message.lower()
    terms = _answer_reference_terms(candidate_answer)
    return any(term in lowered for term in terms)


def _message_is_generic(message: str) -> bool:
    lowered = message.lower()
    return any(phrase in lowered for phrase in GENERIC_FOLLOW_UP_PHRASES)


def _message_is_role_misaligned(
    message: str, config: InterviewConfig, candidate_answer: str
) -> bool:
    lowered = message.lower()
    role_context = f"{config.role} {config.domain}".lower()
    answer = _normalize_answer_for_matching(candidate_answer)
    if "frontend" in role_context or "front-end" in role_context or "react" in role_context:
        if "backend implementation decision" in lowered:
            return True
        if (
            "backend" in lowered
            and any(tool in answer for tool in ["supabase", "firebase", "clerk", "auth0"])
            and not any(
                frontend_term in lowered
                for frontend_term in ["frontend", "react", "ui", "client", "browser", "auth", "session", "loading", "error"]
            )
        ):
            return True
    return False


def _answer_is_too_thin(candidate_answer: str) -> bool:
    words = [word for word in candidate_answer.split() if word.strip()]
    return (
        candidate_answer.strip() == settings.STT_UNCLEAR_TOKEN
        or _answer_has_knowledge_gap(candidate_answer)
        or len(words) < 18
    )


def _fallback_follow_up(question: Question, candidate_answer: str) -> str:
    if candidate_answer.strip() == settings.STT_UNCLEAR_TOKEN:
        return f"Please repeat your answer to this question clearly: {question.text}"
    if _answer_has_knowledge_gap(candidate_answer):
        return (
            f"Let me simplify the same question: {question.text} "
            "What problem were you solving, and what part did you personally handle?"
        )
    anchor = _extract_answer_anchor(candidate_answer)
    if anchor:
        anchor_display = _display_anchor(anchor)
        return (
            f"You mentioned {anchor_display}. What was one specific decision you personally made around {anchor_display}, "
            "and what did that decision change in the project?"
        )
    return (
        "Which part of that answer was your own technical decision, and what evidence shows it worked?"
    )


def _answer_specific_fallback_follow_up(
    config: InterviewConfig, question: Question, candidate_answer: str, purpose: str
) -> str:
    anchor = _extract_answer_anchor(candidate_answer)
    anchor_display = _display_anchor(anchor)
    context_phrase = _extract_context_phrase(candidate_answer)
    feature_phrase = _extract_feature_phrase(candidate_answer)
    technologies = _mentioned_technologies(candidate_answer)
    role_context = f"{config.role} {config.domain} {question.text}".lower()
    answer_words = candidate_answer.strip().split()
    project_phrase = context_phrase or "project"

    if "frontend" in role_context or "front-end" in role_context or "react" in role_context:
        if {"event batching", "request batching", "batching", "chunking"} & technologies:
            return (
                "You mentioned batching heavy chunks on the frontend. What exactly are you batching, what condition flushes the batch, "
                "and how would you prevent UI blocking or lost requests if one batch fails?"
            )
        if "clerk" in technologies:
            return (
                "You said you would use Clerk. For this app, which auth flow would you implement with Clerk, "
                "and how would your frontend prove the user is authenticated before calling protected APIs?"
            )
        if "supabase" in technologies:
            flow = feature_phrase or project_phrase
            return (
                f"You mentioned React with Supabase for the {flow}. Which Supabase table or query did your React screen use, "
                "and how did you handle auth, loading, and error states in that flow?"
            )
        if {"react", "reactjs", "react query", "redux", "zustand", "context api", "state"} & technologies:
            flow = feature_phrase or project_phrase
            return (
                f"You mentioned building the {flow} in React. Pick one screen from that flow: "
                "how did you split the components, where did the state live, and what API data changed on user action?"
            )
        if "api" in technologies or "rest" in technologies or "graphql" in technologies:
            flow = feature_phrase or project_phrase
            return (
                f"In the {flow}, which API call did the frontend make, what response shape did it expect, "
                "and how did the UI behave when that call failed?"
            )

    if anchor and len(answer_words) >= 10:
        if context_phrase:
            return (
                f"For that {context_phrase}, what exact {anchor_display} implementation decision did you personally make, "
                "and what user or technical problem did it solve?"
            )
        return (
            f"Staying with {anchor_display}, what exact implementation decision did you make, and what problem did that decision solve?"
        )
    if anchor:
        return (
            f"You only gave me {anchor_display} as the signal. "
            f"What did you personally build or decide around {anchor_display}, and what was the concrete result?"
        )
    return _fallback_follow_up(question, candidate_answer)


async def _build_dynamic_interviewer_response(
    session: SessionState,
    question: Question,
    current_prompt: str,
    candidate_answer: str,
    purpose: str,
    action: str,
    key_points_from_answer: list[str] | None = None,
    follow_up_count: int = 0,
) -> dict[str, str]:
    fallback_message = _answer_specific_fallback_follow_up(
        session.config, question, candidate_answer, purpose
    )
    fallback = {
        "analysis": "Fallback used because the dynamic follow-up model did not return a usable answer-specific response.",
        "decision": "PARTIAL" if action == "FOLLOW_UP" else "WEAK",
        "action": action,
        "message": fallback_message,
        "current_question": question.text,
        "active_prompt": fallback_message,
        "base_question": question.text,
        "next_question": "",
    }

    try:
        raw_response = await asyncio.wait_for(
            ask_ollama(
                messages=[
                    {
                        "role": "user",
                        "content": build_dynamic_follow_up_prompt(
                            session.config,
                            current_prompt,
                            candidate_answer,
                            _recent_context(session),
                            purpose,
                            key_points_from_answer or [],
                            follow_up_count,
                        ),
                    }
                ],
                model=settings.MODEL_NAME,
                temperature=0.35,
                max_tokens=180,
            ),
            timeout=min(float(settings.OLLAMA_TIMEOUT), DYNAMIC_FOLLOWUP_TIMEOUT_SECONDS),
        )
        parsed = json.loads(_strip_markdown_fences(raw_response))
    except Exception as error:
        logger.warning(
            "Dynamic follow-up generation failed; using fallback: %s",
            _log_error(error),
        )
        return fallback

    if not isinstance(parsed, dict):
        return fallback

    message = str(parsed.get("message", "")).strip().strip('"')
    if not message or "?" not in message:
        return fallback
    if (
        _message_is_generic(message)
        or _message_is_role_misaligned(message, session.config, candidate_answer)
        or not _message_references_answer(message, candidate_answer)
    ):
        return fallback

    return {
        "analysis": str(parsed.get("analysis") or fallback["analysis"]).strip(),
        "decision": str(parsed.get("decision") or fallback["decision"]).strip().upper(),
        "action": action,
        "message": message,
        "current_question": question.text,
        "active_prompt": message,
        "base_question": question.text,
        "next_question": "",
    }


def _fallback_answer_reaction(question: Question, candidate_answer: str) -> str:
    normalized = candidate_answer.lower()
    rubric_terms = [
        term.strip(".,:;()[]{}").lower()
        for term in question.rubric.replace("/", " ").split()
        if len(term.strip(".,:;()[]{}")) > 4
    ]
    matched_terms: list[str] = []
    for term in rubric_terms:
        if term in normalized and term not in matched_terms:
            matched_terms.append(term)
        if len(matched_terms) == 2:
            break

    if matched_terms:
        return f"Good, I heard you touch on {' and '.join(matched_terms)}."

    return _answer_acknowledgement(candidate_answer)


def _blank_assessment() -> dict[str, str]:
    return {
        "analysis": "",
        "decision": "WEAK",
        "action": "REASK",
        "message": "",
        "current_question": "",
        "next_question": "",
    }


def _fallback_assessment(question: Question, candidate_answer: str) -> dict[str, str]:
    assessment = _blank_assessment()

    if candidate_answer.strip() == settings.STT_UNCLEAR_TOKEN:
        assessment.update(
            {
                "analysis": "The answer was unclear or not transcribed reliably.",
                "decision": "WEAK",
                "action": "REASK",
                "message": _fallback_follow_up(question, candidate_answer),
                "current_question": question.text,
            }
        )
        return assessment

    if _answer_has_knowledge_gap(candidate_answer):
        assessment.update(
            {
                "analysis": "The candidate explicitly said they do not know.",
                "decision": "NO_ANSWER",
                "action": "REASK",
                "message": _fallback_follow_up(question, candidate_answer),
                "current_question": question.text,
            }
        )
        return assessment

    if _answer_is_too_thin(candidate_answer):
        assessment.update(
            {
                "analysis": "The answer is too short or vague to evaluate.",
                "decision": "WEAK",
                "action": "REASK",
                "message": _fallback_follow_up(question, candidate_answer),
                "current_question": question.text,
            }
        )
        return assessment

    if _fallback_should_advance(question, candidate_answer):
        assessment.update(
            {
                "analysis": "The answer is relevant and has enough concrete detail to continue.",
                "decision": "STRONG",
                "action": "NEXT_QUESTION",
                "message": _fallback_answer_reaction(question, candidate_answer),
                "current_question": question.text,
            }
        )
        return assessment

    assessment.update(
        {
            "analysis": "The answer is relevant but needs more depth and clearer specifics.",
            "decision": "PARTIAL",
            "action": "FOLLOW_UP",
            "message": _fallback_follow_up(question, candidate_answer),
            "current_question": question.text,
        }
    )
    return assessment


def _question_keyword_matches(question: Question, candidate_answer: str) -> int:
    stop_words = {
        "about",
        "after",
        "answer",
        "before",
        "candidate",
        "could",
        "explain",
        "question",
        "should",
        "strong",
        "their",
        "there",
        "these",
        "through",
        "using",
        "would",
        "your",
    }
    source = f"{question.text} {question.rubric}".lower().replace("/", " ")
    keywords = {
        term.strip(".,:;()[]{}")
        for term in source.split()
        if len(term.strip(".,:;()[]{}")) > 4
        and term.strip(".,:;()[]{}") not in stop_words
    }
    normalized_answer = candidate_answer.lower()
    return sum(1 for keyword in keywords if keyword in normalized_answer)


def _fallback_should_advance(question: Question, candidate_answer: str) -> bool:
    if _answer_is_too_thin(candidate_answer):
        return False

    word_count = len(candidate_answer.split())
    keyword_matches = _question_keyword_matches(question, candidate_answer)
    if word_count >= 35:
        return True
    return word_count >= 24 and keyword_matches >= 2


def _recent_context(session: SessionState, max_turns: int = 6) -> str:
    recent_turns = session.turns[-max_turns:]
    if not recent_turns:
        return "No previous answer yet."
    return "\n".join([f"{turn.role}: {turn.text}" for turn in recent_turns])


async def _build_answer_reaction(
    session: SessionState, question: Question, candidate_answer: str
) -> str:
    if candidate_answer.strip() == settings.STT_UNCLEAR_TOKEN:
        return "I could not hear that clearly."

    try:
        reaction = await asyncio.wait_for(
            ask_ollama(
                messages=[
                    {
                        "role": "user",
                        "content": build_answer_reaction_prompt(
                            session.config, question, candidate_answer
                        ),
                    }
                ],
                model=settings.MODEL_NAME,
                temperature=0.35,
                max_tokens=45,
            ),
            timeout=min(float(settings.OLLAMA_TIMEOUT), ANSWER_REACTION_TIMEOUT_SECONDS),
        )
    except Exception as error:
        logger.warning(
            "Answer reaction generation failed; using fallback: %s",
            _log_error(error),
        )
        return _fallback_answer_reaction(question, candidate_answer)

    reaction = _strip_markdown_fences(reaction).strip().strip('"')
    if not reaction:
        return _fallback_answer_reaction(question, candidate_answer)
    return reaction.splitlines()[0]


async def _assess_answer(
    session: SessionState, question: Question, candidate_answer: str
) -> dict[str, str]:
    if _answer_is_too_thin(candidate_answer):
        return _fallback_assessment(question, candidate_answer)

    try:
        raw_assessment = await asyncio.wait_for(
            ask_ollama(
                messages=[
                    {
                        "role": "user",
                        "content": build_answer_assessment_prompt(
                            session.config,
                            question,
                            candidate_answer,
                            _recent_context(session),
                        ),
                    }
                ],
                model=settings.MODEL_NAME,
                temperature=0.25,
                max_tokens=120,
            ),
            timeout=min(float(settings.OLLAMA_TIMEOUT), ANSWER_ASSESSMENT_TIMEOUT_SECONDS),
        )
        assessment = json.loads(_strip_markdown_fences(raw_assessment))
    except Exception as error:
        logger.warning(
            "Answer assessment failed; using fallback: %s",
            _log_error(error),
        )
        return _fallback_assessment(question, candidate_answer)

    if not isinstance(assessment, dict):
        return _fallback_assessment(question, candidate_answer)

    normalized = _blank_assessment()
    normalized["analysis"] = str(assessment.get("analysis", "")).strip()
    normalized["decision"] = str(assessment.get("decision", "")).strip().upper()
    normalized["action"] = str(assessment.get("action", "")).strip().upper()
    normalized["message"] = str(assessment.get("message", "")).strip().strip('"')
    normalized["current_question"] = str(
        assessment.get("current_question", question.text)
    ).strip().strip('"') or question.text
    normalized["next_question"] = str(assessment.get("next_question", "")).strip().strip('"')

    if normalized["decision"] not in {"STRONG", "PARTIAL", "WEAK", "NO_ANSWER", "CLARIFICATION_REQUEST"}:
        return _fallback_assessment(question, candidate_answer)
    if normalized["action"] not in {"FOLLOW_UP", "REASK", "NEXT_QUESTION", "CLARIFY"}:
        return _fallback_assessment(question, candidate_answer)

    expected_action = {
        "STRONG": "NEXT_QUESTION",
        "PARTIAL": "FOLLOW_UP",
        "WEAK": "REASK",
        "NO_ANSWER": "REASK",
        "CLARIFICATION_REQUEST": "CLARIFY",
    }[normalized["decision"]]
    if normalized["action"] != expected_action:
        normalized["action"] = expected_action

    if normalized["action"] != "NEXT_QUESTION":
        normalized["next_question"] = ""
    if not normalized["message"]:
        fallback = _fallback_assessment(question, candidate_answer)
        normalized["message"] = fallback["message"]
    if normalized["action"] == "NEXT_QUESTION" and "?" in normalized["message"]:
        normalized["message"] = _fallback_answer_reaction(question, candidate_answer)
    if normalized["action"] in {"FOLLOW_UP", "REASK", "CLARIFY"} and "?" not in normalized["message"]:
        normalized["message"] = _fallback_follow_up(question, candidate_answer)
    if not normalized["analysis"]:
        normalized["analysis"] = _fallback_assessment(question, candidate_answer)["analysis"]

    return normalized


async def _build_fast_interview_reply(
    session: SessionState, candidate_answer: str
) -> tuple[str, bool, int, dict[str, int], dict[str, str]]:
    question_index = max(session.current_question_index, 0)
    candidate_name = _first_name(session.config.candidate_name)
    follow_up_attempts = dict(session.follow_up_attempts)

    if question_index >= len(session.questions):
        assessment = {
            "analysis": "All planned questions are complete.",
            "decision": "STRONG",
            "action": "NEXT_QUESTION",
            "message": (
                f"Thank you so much for your time, {candidate_name}. "
                "That completes our interview. We really appreciate you sharing your experience."
            ),
            "next_question": "",
        }
        return (
            assessment["message"],
            True,
            question_index,
            follow_up_attempts,
            assessment,
        )

    current_question = session.questions[question_index]
    active_prompt = str(session.question_state.get("active_prompt") or "").strip()
    state_base_question = str(session.question_state.get("base_question") or "").strip()
    if not active_prompt or state_base_question != current_question.text:
        active_prompt = current_question.text

    hard_flags = classify_answer(candidate_answer, active_prompt, session)
    assessment = await _assess_answer(
        session, current_question, candidate_answer
    )
    assessment["current_question"] = current_question.text
    assessment["active_prompt"] = active_prompt
    assessment["base_question"] = current_question.text
    assessment["answered_prompt"] = active_prompt
    assessment["flags"] = hard_flags
    assessment["score_penalty"] = hard_flags.get("score_penalty", 0.0)
    assessment["log_as"] = hard_flags.get("log_as")
    assessment["question_text"] = current_question.text
    assessment["question_id"] = current_question.id
    assessment["depth_level"] = 1

    attempt_key = str(current_question.id)
    attempts = follow_up_attempts.get(attempt_key, 0)
    key_points_from_answer = _extract_answer_key_points(candidate_answer)
    assessment["key_points_from_answer"] = key_points_from_answer
    assessment["follow_up_count"] = attempts

    if hard_flags.get("action") == "end_interview":
        assessment.update(
            {
                "analysis": "Candidate asked to end the interview early.",
                "decision": "NO_ANSWER",
                "action": "NEXT_QUESTION",
                "message": hard_flags["response"],
                "next_question": "",
            }
        )
        return (
            assessment["message"],
            True,
            len(session.questions),
            follow_up_attempts,
            assessment,
        )

    if hard_flags.get("action") == "repeat_question":
        assessment.update(
            {
                "analysis": "Candidate asked for clarification on the current question.",
                "decision": "CLARIFICATION_REQUEST",
                "action": "CLARIFY",
                "message": _clarify_active_prompt(current_question, active_prompt),
                "current_question": current_question.text,
                "active_prompt": active_prompt,
                "base_question": current_question.text,
                "next_question": "",
            }
        )
        return (
            assessment["message"],
            False,
            question_index,
            follow_up_attempts,
            assessment,
        )

    if hard_flags.get("action") == "pause_and_comfort":
        assessment.update(
            {
                "analysis": "Candidate expressed emotional distress.",
                "decision": "WEAK",
                "action": "REASK",
                "message": hard_flags["response"],
                "current_question": current_question.text,
                "active_prompt": active_prompt,
                "base_question": current_question.text,
                "next_question": "",
            }
        )
        return (
            assessment["message"],
            False,
            question_index,
            follow_up_attempts,
            assessment,
        )

    if hard_flags.get("action") == "offer_general_version":
        if attempts < 1:
            assessment.update(
                {
                "analysis": "Candidate raised a confidentiality concern.",
                "decision": "PARTIAL",
                "action": "REASK",
                "message": hard_flags["response"],
                "current_question": current_question.text,
                "active_prompt": hard_flags["response"],
                "base_question": current_question.text,
                "next_question": "",
            }
        )
            follow_up_attempts[attempt_key] = attempts + 1
            return (
                assessment["message"],
                False,
                question_index,
                follow_up_attempts,
                assessment,
            )
        hard_flags["action"] = "acknowledge_and_move_on"

    if hard_flags.get("action") in {"acknowledge_and_move_on", "shift_to_strengths"}:
        assessment.update(
            {
                "analysis": "Candidate could not or chose not to answer after an appropriate recovery path.",
                "decision": "NO_ANSWER",
                "action": "NEXT_QUESTION",
                "message": hard_flags.get("response") or "We will park this one for now and continue.",
                "current_question": current_question.text,
                "active_prompt": active_prompt,
                "base_question": current_question.text,
                "next_question": "",
            }
        )

    if hard_flags.get("behaviour") == "dont_know":
        if attempts >= 1:
            assessment.update(
                {
                    "analysis": "Candidate still does not know after a recovery attempt.",
                    "decision": "NO_ANSWER",
                    "action": "NEXT_QUESTION",
                    "message": "We will park this one for now and continue.",
                    "current_question": current_question.text,
                    "active_prompt": active_prompt,
                    "base_question": current_question.text,
                    "next_question": "",
                }
            )
        else:
            recovery_prompt = _knowledge_gap_recovery(current_question, attempts)
            assessment.update(
                {
                    "analysis": "Candidate explicitly said they do not know the current question.",
                    "decision": "NO_ANSWER",
                    "action": "REASK",
                    "message": recovery_prompt,
                    "current_question": current_question.text,
                    "active_prompt": recovery_prompt,
                    "base_question": current_question.text,
                    "next_question": "",
                }
            )

    probe_instruction = hard_flags.get("probe_instruction")
    dynamic_intervention_done = False
    if (
        probe_instruction
        and probe_instruction != "knowledge_gap_recovery"
        and attempts < 2
        and hard_flags.get("action") not in {"acknowledge_and_move_on", "shift_to_strengths"}
    ):
        dynamic_probe = await _build_dynamic_interviewer_response(
            session=session,
            question=current_question,
            current_prompt=active_prompt,
            candidate_answer=candidate_answer,
            purpose=f"Hard classifier flagged {probe_instruction}; ask a specific probe from the candidate answer.",
            action="FOLLOW_UP" if not hard_flags.get("is_weak") else "REASK",
            key_points_from_answer=key_points_from_answer,
            follow_up_count=attempts,
        )
        assessment.update(
            {
                **dynamic_probe,
                "analysis": dynamic_probe.get("analysis")
                or "Hard classifier detected a weak or potentially manipulative answer pattern.",
                "current_question": current_question.text,
                "active_prompt": dynamic_probe["message"],
                "base_question": current_question.text,
                "next_question": "",
            }
        )
        dynamic_intervention_done = True

    if (
        not dynamic_intervention_done
        and assessment["action"] in {"FOLLOW_UP", "REASK"}
        and candidate_answer.strip() != settings.STT_UNCLEAR_TOKEN
        and hard_flags.get("behaviour")
        not in {"dont_know", "repeat_request", "distress", "confidentiality"}
        and hard_flags.get("action") not in {"acknowledge_and_move_on", "shift_to_strengths"}
    ):
        dynamic_response = await _build_dynamic_interviewer_response(
            session=session,
            question=current_question,
            current_prompt=active_prompt,
            candidate_answer=candidate_answer,
            purpose=(
                "The answer needs a follow-up or re-ask. Generate one question from the exact answer, "
                "targeting its missing implementation detail, assumption, evidence, or tradeoff."
            ),
            action=assessment["action"],
            key_points_from_answer=key_points_from_answer,
            follow_up_count=attempts,
        )
        assessment.update(
            {
                **dynamic_response,
                "current_question": current_question.text,
                "active_prompt": dynamic_response["message"],
                "base_question": current_question.text,
                "next_question": "",
            }
        )

    should_force_advance = (
        (assessment["decision"] == "NO_ANSWER" and attempts >= 1)
        or (assessment["decision"] in {"PARTIAL", "WEAK"} and attempts >= 2)
    )

    if should_force_advance:
        assessment = {
            **assessment,
            "action": "NEXT_QUESTION",
            "message": "We will park this one for now and continue.",
            "current_question": current_question.text,
            "active_prompt": active_prompt,
            "base_question": current_question.text,
            "next_question": "",
            "depth_level": max(int(assessment.get("depth_level") or 1), 1),
        }

    if (
        assessment["action"] == "NEXT_QUESTION"
        and assessment["decision"] == "STRONG"
        and attempts < 1
    ):
        depth_response = await _build_dynamic_interviewer_response(
            session=session,
            question=current_question,
            current_prompt=active_prompt,
            candidate_answer=candidate_answer,
            purpose=(
                "Depth drill. The candidate gave a usable answer; ask a fresh follow-up "
                "that tests the exact claim, decision, implementation detail, or assumption in that answer."
            ),
            action="FOLLOW_UP",
            key_points_from_answer=key_points_from_answer,
            follow_up_count=attempts,
        )
        depth_prompt = depth_response["message"]
        assessment.update(
            {
                "analysis": depth_response.get("analysis")
                or (
                    f"{assessment.get('analysis', '').strip()} "
                    "The answer is good enough at surface level, so the next step is a depth drill."
                ).strip(),
                "action": "FOLLOW_UP",
                "message": depth_prompt,
                "current_question": current_question.text,
                "active_prompt": depth_prompt,
                "base_question": current_question.text,
                "next_question": "",
                "depth_level": 2,
            }
        )
    elif (
        assessment["action"] == "NEXT_QUESTION"
        and assessment["decision"] == "STRONG"
        and attempts >= 1
    ):
        assessment["depth_level"] = 3

    if assessment["action"] != "NEXT_QUESTION":
        next_active_prompt = str(assessment.get("active_prompt") or "").strip()
        if not next_active_prompt:
            next_active_prompt = str(assessment.get("message") or active_prompt).strip()
        assessment["active_prompt"] = next_active_prompt
        assessment["current_question"] = current_question.text
        assessment["base_question"] = current_question.text
        follow_up_attempts[attempt_key] = attempts + 1
        return (
            assessment["message"],
            False,
            question_index,
            follow_up_attempts,
            assessment,
        )

    follow_up_attempts.pop(attempt_key, None)
    next_question_index = question_index + 1
    if next_question_index >= len(session.questions):
        assessment["next_question"] = ""
        return (
            f"{assessment['message']} Thank you so much for your time, {candidate_name}. "
            "That completes our interview. We really appreciate you sharing your experience.",
            True,
            next_question_index,
            follow_up_attempts,
            assessment,
        )

    question = session.questions[next_question_index]
    assessment["next_question"] = question.text
    assessment["current_question"] = question.text
    assessment["active_prompt"] = question.text
    assessment["base_question"] = question.text
    return (
        f"{assessment['message']} Let's move to the next question. {question.text}",
        False,
        next_question_index,
        follow_up_attempts,
        assessment,
    )


def _uses_remote_stt() -> bool:
    return settings.STT_PROVIDER.strip().lower() == "remote" or bool(
        settings.REMOTE_STT_URL.strip()
    )


def _uses_remote_tts() -> bool:
    return settings.VOICE_TTS_PROVIDER.strip().lower() == "remote"


@router.post("/transcribe")
async def transcribe_audio(session_id: str, audio: UploadFile = File(...)):
    session = await session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not settings.ENABLE_SERVER_STT:
        raise HTTPException(
            status_code=503,
            detail="Server-side speech transcription is disabled.",
        )

    if not audio.filename:
        raise HTTPException(status_code=400, detail="Missing audio file")

    suffix = Path(audio.filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        raw = await audio.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded audio is empty")
        tmp.write(raw)
        temp_path = Path(tmp.name)

    try:
        if _uses_remote_stt():
            from core.remote_speech import transcribe_audio_file
        elif settings.STT_PROVIDER.strip().lower() == "vosk":
            from core.vosk_stt import transcribe_audio_file
        else:
            from core.whisper_stt import transcribe_audio_file

        text = transcribe_audio_file(temp_path)
    except Exception as error:
        detail = f"Speech transcription failed: {error}"
        raise HTTPException(status_code=503, detail=detail) from error
    finally:
        temp_path.unlink(missing_ok=True)

    return {"text": text}


@router.post("/setup")
async def setup(payload: SetupRequest):
    try:
        config = InterviewConfig(**payload.model_dump())
        questions: list[Question] = await generate_initial_question(config)
        session: SessionState = await session_manager.create_session(
            config=config, questions=questions
        )
        session_id = session.session_id
        await session_manager.update_interview_intelligence(
            session_id,
            question_bank=_build_question_bank_from_questions(questions),
            question_state={
                **session.question_state,
                "current_question": questions[0].text if questions else "",
                "base_question": questions[0].text if questions else "",
                "active_prompt": questions[0].text if questions else "",
            },
        )
        session = await session_manager.get_session(session_id) or session
        if len(questions) < config.num_questions:
            _schedule_threaded(lambda: _run_question_plan_background(session_id))

        questions_response = [
            {
                "id": q.id,
                "text": q.text,
                "difficulty_tag": q.difficulty_tag,
                "weight": q.weight,
            }
            for q in questions
        ]

        room_name = f"interview-{session_id}"
        token = ""

        requested_voice_mode = settings.VOICE_MODE.strip().lower()
        use_livekit_voice = (
            settings.USE_LIVEKIT_VOICE
            or requested_voice_mode == "realtime"
        )
        active_voice_mode = "manual"

        if use_livekit_voice:
            try:
                token = _build_livekit_token(
                    room_name=room_name,
                    session_id=session_id,
                    candidate_name=config.candidate_name,
                )
                _schedule_threaded(
                    lambda: _run_livekit_setup_background(room_name, session_id)
                )
                active_voice_mode = "realtime"
            except Exception as error:
                if requested_voice_mode == "realtime" or settings.USE_LIVEKIT_VOICE:
                    logger.warning(
                        "LiveKit realtime setup failed; falling back to manual mode: %s",
                        error,
                    )
                else:
                    logger.info(
                        "LiveKit unavailable in auto voice mode; using manual mode: %s",
                        error,
                    )

        return {
            "session_id": session_id,
            "candidate_name": session.config.candidate_name,
            "role": session.config.role,
            "questions_count": session.config.num_questions,
            "questions": questions_response,
            "livekit_url": settings.livekit_url,
            "livekit_token": token,
            "room_name": room_name,
            "voice_mode": active_voice_mode,
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Setup failed: {error}") from error


@router.post("/chat")
async def chat(payload: ChatRequest):
    session = await session_manager.get_session(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.status == "completed":
        return {
            "reply": "This interview has already been completed.",
            "is_complete": True,
        }

    # 1) Add candidate turn
    await session_manager.add_turn(
        session_id=payload.session_id, role="candidate", text=payload.message
    )
    session = await session_manager.get_session(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if settings.INTERVIEW_FAST_MODE:
        candidate_turns = [turn for turn in session.turns if turn.role == "candidate"]
        if (
            len(candidate_turns) < session.config.num_questions
            and len(candidate_turns) >= len(session.questions)
        ):
            await _ensure_question_plan(payload.session_id)
            session = await session_manager.get_session(payload.session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")

        if (
            session.current_question_index >= len(session.questions) - 1
            and len(session.questions) < session.config.num_questions
        ):
            await _ensure_question_plan(payload.session_id)
            session = await session_manager.get_session(payload.session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")

        (
            reply,
            is_complete,
            current_question_index,
            follow_up_attempts,
            assessment,
        ) = await _build_fast_interview_reply(session, payload.message)
        await session_manager.set_interview_progress(
            payload.session_id, current_question_index, follow_up_attempts
        )
        flags = assessment.get("flags", {}) if isinstance(assessment, dict) else {}
        patterns = list(session.manipulation_patterns_detected)
        for flag_name in flags.get("flag_names", []):
            if flag_name and flag_name not in patterns:
                patterns.append(flag_name)
        log_as = flags.get("log_as") or assessment.get("log_as")
        if log_as and log_as not in {None, "unanswered", "refused", "confidential_claimed"}:
            if log_as not in patterns:
                patterns.append(str(log_as))

        question_text = str(assessment.get("question_text") or "")
        answered_prompt = str(assessment.get("answered_prompt") or question_text)
        active_prompt = str(
            assessment.get("active_prompt")
            or assessment.get("next_question")
            or assessment.get("current_question")
            or question_text
        )
        base_question = str(assessment.get("base_question") or question_text)
        answers_summary = session.answers_summary
        if flags.get("behaviour") != "repeat_request":
            answers_summary += f"\nQ: {answered_prompt}\nA: {payload.message}\n"

        answer_penalties = [
            *session.answer_penalties,
            float(assessment.get("score_penalty") or flags.get("score_penalty") or 0.0),
        ]
        flags_per_question = [
            *session.flags_per_question,
            {
                "question": answered_prompt,
                "base_question": question_text,
                "answer": payload.message,
                "assessment": {
                    key: assessment.get(key)
                    for key in [
                        "analysis",
                        "decision",
                        "action",
                        "message",
                        "current_question",
                        "next_question",
                        "active_prompt",
                        "base_question",
                    ]
                },
                "flags": flags,
            },
        ]
        if assessment.get("action") == "NEXT_QUESTION" and assessment.get("next_question"):
            active_prompt = str(assessment.get("next_question"))
            base_question = active_prompt
        elif assessment.get("action") == "NEXT_QUESTION" and is_complete:
            active_prompt = ""
        question_state = {
            **session.question_state,
            "current_question": active_prompt,
            "base_question": base_question,
            "active_prompt": active_prompt,
            "probe_count": follow_up_attempts.get(
                str(assessment.get("question_id") or ""), 0
            ),
            "max_probes": 2,
            "unanswered": assessment.get("decision") == "NO_ANSWER",
            "flags_detected": flags.get("flag_names", []),
        }
        depth_per_topic = dict(session.depth_per_topic)
        if question_text and assessment.get("decision") != "CLARIFICATION_REQUEST":
            decision = assessment.get("decision")
            fallback_depth = 3 if decision == "STRONG" else 2 if decision == "PARTIAL" else 1
            try:
                depth_level = int(assessment.get("depth_level") or fallback_depth)
            except (TypeError, ValueError):
                depth_level = fallback_depth
            topic_key = question_text[:80]
            existing_depth = depth_per_topic.get(topic_key, 0)
            try:
                existing_depth_int = int(existing_depth)
            except (TypeError, ValueError):
                existing_depth_int = 3 if existing_depth == "deep" else 0
            depth_per_topic[topic_key] = max(existing_depth_int, depth_level)

        unanswered_questions = list(session.unanswered_questions)
        refused_questions = list(session.refused_questions)
        confidential_questions = list(session.confidential_questions)
        refused_count = session.refused_count
        confidential_claims = session.confidential_claims
        dont_know_count = session.dont_know_count
        distress_shown = session.distress_shown

        if log_as == "unanswered":
            dont_know_count += 1
            if question_text and question_text not in unanswered_questions:
                unanswered_questions.append(question_text)
        elif log_as == "refused":
            refused_count += 1
            if question_text and question_text not in refused_questions:
                refused_questions.append(question_text)
        elif log_as == "confidential_claimed":
            confidential_claims += 1
            if question_text and question_text not in confidential_questions:
                confidential_questions.append(question_text)
        elif log_as == "candidate_expressed_anxiety":
            distress_shown = True
        elif log_as == "repeated_knowledge_gaps":
            dont_know_count += 1
            if "repeated_knowledge_gaps" not in patterns:
                patterns.append("repeated_knowledge_gaps")

        await session_manager.update_interview_intelligence(
            payload.session_id,
            answers_summary=answers_summary,
            answer_penalties=answer_penalties,
            flags_per_question=flags_per_question,
            question_state=question_state,
            manipulation_patterns_detected=patterns,
            depth_per_topic=depth_per_topic,
            refused_count=refused_count,
            confidential_claims=confidential_claims,
            dont_know_count=dont_know_count,
            distress_shown=distress_shown,
            unanswered_questions=unanswered_questions,
            refused_questions=refused_questions,
            confidential_questions=confidential_questions,
        )
        session_after_reply = await session_manager.add_turn(
            session_id=payload.session_id, role="interviewer", text=reply
        )
        if is_complete:
            await session_manager.mark_complete(payload.session_id)

        return {
            "reply": reply,
            "is_complete": is_complete,
            "turn_count": len(session_after_reply.turns),
            **assessment,
        }

    # 2) Prepare model messages for Ollama
    system_msg = {
        "role": "system",
        "content": build_interviewer_system_prompt(session.config, session.questions),
    }
    history = await session_manager.get_conversation_history(payload.session_id)

    # 3) Call Ollama
    try:
        reply = await ask_ollama(
            messages=[system_msg] + history,
            model=settings.MODEL_NAME,
            temperature=settings.CHAT_TEMPERATURE,
            max_tokens=settings.CHAT_MAX_TOKENS,
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Chat failed: {error}") from error

    # 4) Add interviewer reply
    session_after_reply = await session_manager.add_turn(
        session_id=payload.session_id, role="interviewer", text=reply
    )

    return {
        "reply": reply,
        "is_complete": False,
        "turn_count": len(session_after_reply.turns),
    }


@router.post("/score")
async def score(payload: ScoreRequest):
    session = await session_manager.get_session(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    transcript = "\n".join([f"{turn.role}: {turn.text}" for turn in session.turns])
    behavioural_signals = {
        "refusal_count": session.refused_count,
        "confidential_claims": session.confidential_claims,
        "distress_shown": session.distress_shown,
        "dont_know_count": session.dont_know_count,
        "repeated_knowledge_gaps": "repeated_knowledge_gaps"
        in session.manipulation_patterns_detected,
    }
    scorer_prompt = build_interview_scorer_prompt(
        config=session.config,
        transcript=transcript,
        manipulation_patterns_detected=session.manipulation_patterns_detected,
        answer_penalties=session.answer_penalties,
        depth_per_topic=session.depth_per_topic,
        unanswered_questions=session.unanswered_questions,
        behavioural_signals=behavioural_signals,
    )

    try:
        content = await ask_ollama(
            messages=[{"role": "user", "content": scorer_prompt}],
            model=settings.MODEL_NAME,
            temperature=0,
            max_tokens=1000,
        )
        parsed = json.loads(_strip_markdown_fences(content))
    except Exception as error:
        logger.warning("LLM scoring failed; using deterministic fallback: %s", error)
        def clamp_score(value: float) -> float:
            return max(0, min(10, round(value, 1)))

        assessed_turns = [
            item
            for item in session.flags_per_question
            if item.get("assessment", {}).get("decision")
            not in {None, "", "CLARIFICATION_REQUEST"}
        ]
        strong_items = [
            item
            for item in assessed_turns
            if item.get("assessment", {}).get("decision") == "STRONG"
        ]
        weak_items = [
            item
            for item in assessed_turns
            if item.get("assessment", {}).get("decision") in {"WEAK", "PARTIAL"}
        ]
        no_answer_items = [
            item
            for item in assessed_turns
            if item.get("assessment", {}).get("decision") == "NO_ANSWER"
        ]

        penalty_total = sum(session.answer_penalties)
        pattern_count = len(session.manipulation_patterns_detected)
        unanswered_count = max(len(session.unanswered_questions), len(no_answer_items))
        deep_topics = sum(
            1 for value in session.depth_per_topic.values() if value in {3, "deep"}
        )
        moderate_topics = sum(
            1 for value in session.depth_per_topic.values() if value in {2, "moderate"}
        )
        weak_count = len(weak_items)
        strong_count = len(strong_items)

        technical_score = clamp_score(
            8 - unanswered_count * 1.5 - weak_count * 0.7 - penalty_total
        )
        authenticity_score = clamp_score(8 - min(pattern_count, 3) - penalty_total * 0.3)
        depth_score = clamp_score(
            5.5
            + deep_topics * 1.25
            + moderate_topics * 0.45
            - unanswered_count * 0.9
            - weak_count * 0.25
        )
        communication_score = clamp_score(
            6 + strong_count * 0.25 - weak_count * 0.35 - unanswered_count * 0.5
        )
        confidence_score = clamp_score(
            6 + strong_count * 0.2 - unanswered_count * 0.6 - pattern_count * 0.25
        )
        relevance_score = clamp_score(
            7 + strong_count * 0.2 - weak_count * 0.5 - unanswered_count
        )
        overall_score = clamp_score(
            technical_score * 0.3
            + depth_score * 0.25
            + authenticity_score * 0.2
            + communication_score * 0.15
            + relevance_score * 0.1
        )
        recommendation = (
            "strong_yes"
            if overall_score >= 8
            else "yes"
            if overall_score >= 7
            else "maybe"
            if overall_score >= 5
            else "no"
        )
        strong_answers = [
            f"{item.get('question', '')}: {str(item.get('answer', '')).strip()[:160]}"
            for item in strong_items[:5]
        ]
        weak_answers = [
            f"{item.get('question', '')}: {item.get('assessment', {}).get('analysis', 'Needed more depth.')}"
            for item in weak_items[:5]
        ]
        bluffed = [
            item.get("question", "")
            for item in session.flags_per_question
            if item.get("flags", {}).get("is_buzzword_heavy")
            or item.get("flags", {}).get("is_vague_claim")
        ]
        red_flags = [
            pattern.replace("_", " ")
            for pattern in session.manipulation_patterns_detected
            if pattern not in {"candidate_expressed_anxiety"}
        ]
        if unanswered_count:
            red_flags.append(f"{unanswered_count} unanswered or parked question(s)")

        parsed = {
            "overall_score": overall_score,
            "communication_score": communication_score,
            "technical_score": technical_score,
            "confidence_score": confidence_score,
            "relevance_score": relevance_score,
            "depth_score": depth_score,
            "authenticity_score": authenticity_score,
            "recommendation": recommendation,
            "answer_quality": {
                "strong_answers": strong_answers,
                "weak_answers": weak_answers,
                "unanswered": session.unanswered_questions,
                "bluffed": bluffed,
            },
            "manipulation_patterns": {
                "buzzword_heavy": "buzzword_heavy" in session.manipulation_patterns_detected,
                "textbook_recitation": "textbook_recitation" in session.manipulation_patterns_detected,
                "hypothetical_framing": "hypothetical_framing" in session.manipulation_patterns_detected,
                "vague_experience_claims": "vague_experience_claims" in session.manipulation_patterns_detected,
                "overclaiming_credit": "overclaiming_credit" in session.manipulation_patterns_detected,
                "flattery_attempts": "flattery_attempts" in session.manipulation_patterns_detected,
            },
            "behavioural_signals": behavioural_signals,
            "depth_reached": session.depth_per_topic,
            "strengths": [
                "Gave concrete, relevant answers on multiple questions."
            ] if strong_count else [],
            "red_flags": red_flags,
            "improvements": [
                "Use concrete examples with ownership, tradeoffs, failure modes, and outcomes.",
                "Answer depth follow-ups with what actually happened, not only what you would do.",
            ],
            "summary": (
                f"The candidate gave {strong_count} strong answer(s), "
                f"{weak_count} partial or weak answer(s), and {unanswered_count} unanswered response(s). "
                f"They reached deep follow-up level on {deep_topics} topic(s). "
                "Scores are based on recorded answer quality, depth reached, penalties, and interview flags."
            ),
        }

    await session_manager.save_score(
        session_id=payload.session_id,
        question_id=0,
        score_data=parsed,
    )
    return {"session_id": payload.session_id, "scores": {}, "summary_scores": parsed}


@router.post("/speak")
async def speak(payload: SpeakRequest):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        output = Path(tmp.name)

    try:
        if _uses_remote_tts():
            from core.remote_speech import synthesize_to_file
        else:
            from core.piper_tts import synthesize_to_file

        synthesize_to_file(payload.text, output)
        audio_bytes = output.read_bytes()
    except Exception as error:
        logger.warning("Server TTS unavailable; browser fallback can speak this turn: %s", error)
        return Response(
            status_code=204,
            headers={
                "X-TTS-Fallback": "browser",
                "X-TTS-Error": error.__class__.__name__,
            },
        )
    finally:
        output.unlink(missing_ok=True)

    return StreamingResponse(iter([audio_bytes]), media_type="audio/wav")


@router.get("/session/{session_id}")
async def get_session(session_id: str):
    session = await session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session
