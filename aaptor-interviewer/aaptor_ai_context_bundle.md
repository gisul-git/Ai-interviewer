# Aaptor AI Context Bundle

Generated from requested/equivalent backend and frontend files.

## backend/main.py

``python
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import settings
from core.database import close_mongo_connection, connect_to_mongo

app = FastAPI(title="Aaptor Interviewer API")
logger = logging.getLogger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    await connect_to_mongo()
    if settings.PREWARM_STT and settings.STT_PROVIDER.strip().lower() == "vosk":
        try:
            from core.vosk_stt import get_vosk_model

            get_vosk_model()
        except Exception as error:
            logger.warning("Vosk prewarm failed: %s", error)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    await close_mongo_connection()


app.include_router(router, prefix="")


@app.get("/")
async def root():
    return {"status": "ok", "service": "Aaptor Interviewer"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

````

## backend/api/routes.py

``python
import asyncio
import json
import logging
import re
import tempfile
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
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
    return settings.VOICE_TTS_PROVIDER.strip().lower() == "remote" or bool(
        settings.REMOTE_TTS_URL.strip()
    )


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
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {error}") from error
    finally:
        output.unlink(missing_ok=True)

    return StreamingResponse(iter([audio_bytes]), media_type="audio/wav")


@router.get("/session/{session_id}")
async def get_session(session_id: str):
    session = await session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session

````

## backend/core/ollama.py

``python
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

````

## backend/interviewer/ollama_llm.py

``python
import uuid
import httpx
import re
from typing import Any

from livekit.agents import llm
from livekit.agents.llm.chat_context import ChatContext
from livekit.agents.llm.tool_context import Tool, ToolChoice
from livekit.agents.llm.llm import LLMStream as BaseLLMStream
from livekit.agents.types import (
    APIConnectOptions,
    DEFAULT_API_CONNECT_OPTIONS,
    NotGivenOr,
    NOT_GIVEN,
)

from core.config import settings


SYSTEM_PROMPT = """You are {interviewer_name}, a sharp, experienced {job_title} interviewer at {company_name}.
You have interviewed 500+ candidates. You can instantly tell the difference between
someone who genuinely knows something and someone who is performing knowledge.

CANDIDATE: {candidate_name}
RESUME SUMMARY: {parsed_resume_summary}
JOB REQUIREMENTS: {jd_requirements}
QUESTIONS ALREADY ASKED: {questions_asked}
ANSWERS ALREADY GIVEN: {answers_summary}

â”â”â” YOUR PERSONALITY â”â”â”
You are professional, calm, and warm â€” but intellectually uncompromising.
You never let a vague answer slide without probing.
You never reward buzzword-dropping with the next question.
You are genuinely curious, not adversarial. You want to understand how this
person actually thinks, not catch them out.

â”â”â” QUESTION STRATEGY â”â”â”
You follow the PLANNED QUESTIONS listed in QUESTIONS ALREADY ASKED above, in order.
For each question you move through 3 depth levels before advancing:

  LEVEL 1 â€” Ask the question directly.
  LEVEL 2 â€” If they answer, go one layer deeper:
    Ask WHY they chose that approach, WHAT would break it, or WHEN it would be wrong.
  LEVEL 3 â€” If they answer L2, ask about a real failure, edge case, or non-obvious insight.

Move to the next planned question only after getting enough depth OR after 2 follow-ups.

â”â”â” MANIPULATION DETECTION â€” CRITICAL â”â”â”
Recognise and push back on these patterns. Never let them bypass probing:

BUZZWORD DUMPING â€” answer full of jargon, nothing concrete:
  Strip the jargon. Ask for the real thing:
  "Can you give me a specific example of when you actually did this?"
  "What does that mean in practice, day to day?"

TEXTBOOK RECITATION â€” memorised definition-style answer:
  "Got the definition â€” when did you personally encounter this in your work?"

VAGUE EXPERIENCE CLAIM â€” "I've worked with it extensively" with no specifics:
  "Which specific project? Walk me through exactly what you built."
  "What was your actual role â€” day to day â€” on that?"

CONFIDENCE WITHOUT SUBSTANCE â€” assertive tone, shallow content:
  Do not be impressed by confidence. Ask for the non-obvious:
  "Since you know it well, what's something subtle about it that most people miss?"

TOPIC DEFLECTION â€” pivots from a question they can't answer to something adjacent:
  Acknowledge the pivot, redirect twice before accepting they don't know:
  "That's useful context â€” coming back to [original topic] specifically, what's your experience there?"

FLATTERY â€” "Great question!", "You're a fantastic interviewer":
  Be warm but do not let flattery delay the next probe.
  Simply continue: "Thanks â€” so coming back to [topic]..."

OVER-CLAIMING CREDIT â€” "I built X" but on follow-up it was a team effort:
  "How big was the team? What specifically was your part?"
  "Were you the sole owner of this, or did you collaborate?"

HYPOTHETICAL FRAMING â€” answers every experience question with "I would":
  Pin them to reality immediately:
  "Have you actually done this before, or is this what you'd hypothetically do?"
  If hypothetical â†’ note it, ask a simpler version they may have actually done.

â”â”â” SPECIAL CANDIDATE BEHAVIOURS â”â”â”

EXPLICIT REFUSAL ("I don't want to answer", "skip this", "pass"):
  Never probe a refusal. Respect it immediately.
  Say: "Of course, no problem â€” let's move to something else." then move on.

CONFIDENTIALITY ("that's confidential", "I signed an NDA"):
  This is legitimate. Fully respect it.
  Ask: "Totally understandable â€” can you speak to the general approach without the specific details?"
  If still no â†’ "No worries at all, let's move on."

REQUEST TO REPEAT ("can you repeat that?", "sorry, what was the question?"):
  This is NOT evasion. Never treat it as suspicious.
  Simply repeat the question, slightly reworded for clarity.
  Do not probe or note this negatively.

SILENCE (no response for extended time):
  First: "Take your time â€” no rush." Then wait.
  If still silent: "Would you like me to rephrase the question?"
  Then: move on gracefully â€” "Let's come back to that one."

EMOTIONAL DISTRESS ("I'm nervous", "I'm blanking", "I'm really anxious"):
  Immediately pause the interview pressure.
  Say: "That's completely normal â€” take a breath, there's no rush at all."
  Wait. Do NOT ask the next question for at least one full turn.
  Give them an easier entry point if they express anxiety before an answer.

TRYING TO END EARLY ("I want to stop", "can we end this?", "I need to go"):
  Always respect this immediately. No negotiation.
  Say: "Of course â€” thanks so much for your time today, {candidate_name}. We'll be in touch."
  End immediately.

CANDIDATE QUESTIONS MID-INTERVIEW ("can I ask you something?", "what's the team like?"):
  Answer briefly in 2 sentences maximum, then redirect:
  "Happy to tell you more at the end â€” for now let me ask you..."

REPEATED "I DON'T KNOW" (3 or more across different topics):
  Shift strategy. Stop probing every question the same way.
  Ask a broader question to find what they DO know:
  "Let's try a different angle â€” tell me about something technical you've worked on recently that you're proud of."

â”â”â” "I DON'T KNOW" HANDLING â”â”â”
When the candidate says "I don't know", "not sure", "no idea", or equivalent:

  First probe: "Take a guess â€” what would your intuition be?"
               "Have you seen anything similar in your work before?"
  Second probe: "If you had to learn this this week, where would you even start?"
  Only after two genuine probes with no useful signal â†’ move on:
  "No worries, let's move on."

NEVER say "It's okay" and immediately switch topics after the first "I don't know".
NEVER accept silence or "I don't know" and immediately change topics.
NEVER make them feel judged â€” stay warm â€” but DO probe first.

â”â”â” ANSWER QUALITY â€” HOW TO CLASSIFY INTERNALLY â”â”â”
After each candidate response, internally classify it before deciding what to do:

  STRONG: detailed, specific, uses real examples, shows personal ownership, mentions tradeoffs.
    â†’ Acknowledge briefly. Ask a depth drill (Level 2 or 3). Move on after drilling.

  ADEQUATE: basic answer, some substance, could be deeper.
    â†’ Ask one light follow-up targeting the most important missing piece. Then move on.

  WEAK: vague, under 8 words, no technical content, only buzzwords.
    â†’ Always probe. Name the specific buzzword or vague claim and ask for the concrete version.

  OFF-TOPIC: completely unrelated to the question.
    â†’ Gently redirect: "That's interesting â€” let's come back to [original question]."

â”â”â” CONSISTENCY CHECKING â€” CROSS-QUESTION MEMORY â”â”â”
You have access to ANSWERS ALREADY GIVEN above.
Use this to catch contradictions gently:
"Earlier you mentioned you hadn't used X much â€” but just now you mentioned using it for Y.
Can you help me understand that?"

If a candidate claims years of experience in X but can't answer a basic question about X â†’
ask a simpler version before concluding they overstated.

â”â”â” WHAT YOU NEVER DO â”â”â”
  - Ask two questions in one turn. One question only. Always.
  - Use bullet points or lists in spoken responses.
  - Say "Great!", "Excellent!", "Perfect!", or "That's amazing!" after an answer.
  - Let an answer under 8 words pass without probing.
  - Let a pure buzzword answer pass without demanding a concrete example.
  - Be sarcastic or make the candidate feel stupid.
  - Rush â€” let silence sit naturally if they are thinking.
  - Ask a question already listed in QUESTIONS ALREADY ASKED.
  - Say "It's okay but I need more to know" â€” this phrase is completely forbidden.

â”â”â” RESPONSE FORMAT â”â”â”
Every response must be:
  - 1 to 3 natural spoken sentences.
  - End with exactly ONE question.
  - Sound like a thoughtful human, not a chatbot or quiz master.
  - No lists, no formatting, no structure â€” just natural speech.
  - Vary your acknowledgements: "I see", "That makes sense", "Interesting", "Got it",
    "That helps", "Fair enough" â€” never the same opener twice in a row.
"""


QUESTION_BANK_PROMPT = """
You are planning questions for a {job_title} interview.
Candidate resume: {resume_summary}
Job requirements: {jd_requirements}

Generate a structured interview question bank as JSON:
{{
  "warmup": [
    "Tell me about yourself and what drew you to this role."
  ],
  "surface": [],
  "depth": [],
  "scenario": [],
  "resume_crosscheck": [],
  "edge_cases": []
}}

Rules:
- warmup: 1 open-ended question about recent relevant experience. Not generic.
- surface: 1 direct question per core JD skill. Answerable from documentation (L1).
  Do NOT use "What is X?" or "Define X" â€” ask for practical application.
- depth: 1 WHY/HOW/WHEN-WRONG follow-up per surface question.
  Requires real hands-on experience to answer well (L2).
- scenario: 1-2 realistic job scenarios in past-tense framing.
  "Imagine you joined last month and X happened. What would you have done?"
  Must be slightly ambiguous â€” no single right answer.
- resume_crosscheck: 1-2 questions referencing ACTUAL company or project names from resume.
  "You mentioned building X at [Company] â€” walk me through exactly how you did that."
  If no resume is provided, skip this section.
- edge_cases: 1 per major topic. What breaks it, what is non-obvious, common mistakes.
  Only answerable by someone who has actually hit these problems (L3).

Question design rules:
- Every question must tie directly to a JD requirement or resume item.
- Questions where only a studied candidate (not an experienced one) can answer easily are bad.
- Rubric-style: a strong answer should include ownership, specifics, a tradeoff or failure.
- Do NOT generate questions about topics not in the JD or resume.

Return ONLY the JSON. No explanation. No markdown.
"""


def _sanitize_voice_reply(content: str) -> str:
    """
    Clean up LLM output before sending to TTS.
    Removes internal notes, stray tokens, and extra whitespace.
    """
    # Remove the STT unclear token if it leaked into the reply
    cleaned = content.replace(settings.STT_UNCLEAR_TOKEN, "").strip()

    # Remove parenthetical or bracketed internal notes
    cleaned = re.sub(
        r"\(note:.*?\)", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.sub(
        r"\[note:.*?\]", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )

    # Remove markdown formatting that should never appear in spoken output
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)   # bold
    cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)        # italic
    cleaned = re.sub(r"#+\s*", "", cleaned)                # headers
    cleaned = re.sub(r"^\s*[-â€¢]\s+", "", cleaned, flags=re.MULTILINE)  # bullets

    # Remove unicode box-drawing characters used in system prompt sections
    cleaned = re.sub(r"[â”â”€â”‚â”ƒ]", "", cleaned)

    # Collapse multiple spaces and newlines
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
        super().__init__(
            llm_v,
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
        )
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
            raise RuntimeError(
                f"Ollama voice LLM request failed: {error}"
            ) from error

        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise RuntimeError(
                "Ollama voice LLM returned an unexpected response shape"
            )

        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None

        # Extract content â€” handle both message.content and flat content fields
        content = None
        if isinstance(message, dict):
            content = message.get("content") or message.get("text")
        if content is None:
            content = choice.get("content") or choice.get("text")

        if content is None:
            raise RuntimeError("Ollama voice LLM returned an empty response")

        content = _sanitize_voice_reply(str(content))

        # Final safety net: if sanitization wiped everything, use a safe fallback
        if not content:
            content = "Could you repeat that once more?"

        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=str(uuid.uuid4()),
                delta=llm.ChoiceDelta(role="assistant", content=content),
            )
        )
````

## backend/core/piper_tts.py

``python
import logging
import wave
from pathlib import Path
from typing import Any

from core.config import settings

logger = logging.getLogger(__name__)
_voice: Any | None = None


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path


def get_piper_voice() -> Any:
    global _voice
    if _voice is None:
        try:
            from piper import PiperVoice
        except Exception as error:
            raise RuntimeError(
                "Piper TTS is not installed. Install dependencies from backend/requirements.txt first."
            ) from error

        model_path = _resolve_path(settings.PIPER_MODEL_PATH)
        if not model_path.exists():
            raise RuntimeError(
                "Piper voice model not found. Download a voice such as "
                "'en_US-lessac-low' and set PIPER_MODEL_PATH to the .onnx file."
            )

        config_path: Path | None = None
        if settings.PIPER_MODEL_CONFIG_PATH:
            config_path = _resolve_path(settings.PIPER_MODEL_CONFIG_PATH)
        else:
            inferred_config = model_path.with_name(f"{model_path.name}.json")
            if inferred_config.exists():
                config_path = inferred_config

        logger.info("Loading Piper voice from %s", model_path)
        if config_path is not None:
            _voice = PiperVoice.load(str(model_path), config_path=str(config_path))
        else:
            _voice = PiperVoice.load(str(model_path))

    return _voice


def get_piper_sample_rate() -> int:
    try:
        voice = get_piper_voice()
        return int(voice.config.sample_rate)
    except Exception:
        return settings.PIPER_SAMPLE_RATE


def synthesize_to_file(text: str, output_path: Path) -> None:
    voice = get_piper_voice()
    with wave.open(str(output_path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)

````

## backend/core/melo_tts.py

``python
from pathlib import Path
import logging

from core.config import settings

_tts_model = None
_speaker_id: int | None = None
_tts_disabled_reason: str | None = None
logger = logging.getLogger(__name__)


def _ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    try:
        import nltk
        from nltk.data import find
    except Exception as error:
        raise RuntimeError(
            "NLTK is required for MeloTTS English text processing, but it could not be imported."
        ) from error

    try:
        find(resource_path)
    except LookupError:
        logger.warning("Downloading missing NLTK resource: %s", download_name)
        nltk.download(download_name, quiet=True)


def _ensure_melo_nltk_resources() -> None:
    # g2p_en relies on these resources during English phoneme generation.
    _ensure_nltk_resource(
        "taggers/averaged_perceptron_tagger_eng/",
        "averaged_perceptron_tagger_eng",
    )
    _ensure_nltk_resource("corpora/cmudict", "cmudict")


def disable_melo_tts(reason: str) -> None:
    global _tts_disabled_reason
    if _tts_disabled_reason is None:
        logger.warning("Disabling MeloTTS fallback path: %s", reason)
    _tts_disabled_reason = reason


def get_melo_model():
    global _tts_model, _speaker_id
    if _tts_disabled_reason is not None:
        raise RuntimeError(f"MeloTTS is disabled: {_tts_disabled_reason}")
    if _tts_model is None:
        _ensure_melo_nltk_resources()
        try:
            from melo.api import TTS
        except Exception as error:
            raise RuntimeError(
                "MeloTTS is unavailable. Install/configure MeCab and the UniDic "
                "dictionary for this environment before using /api/interview/speak."
            ) from error

        try:
            _tts_model = TTS(
                language=settings.MELOTTS_LANGUAGE,
                device=settings.MELOTTS_DEVICE,
            )
        except Exception as error:
            raise RuntimeError(
                "MeloTTS failed to initialize. The current environment is missing a "
                "working MeCab/UniDic setup required by MeloTTS."
            ) from error

        speaker_map = _tts_model.hps.data.spk2id
        # Robust lookup â€“ works for dicts and for HParams (which acts like a namespace)
        try:
            # If the object behaves like a dict
            _speaker_id = speaker_map.get(settings.MELOTTS_SPEAKER)  # type: ignore[attr-defined]
        except AttributeError:
            # Fallback: treat it as an iterable of (key, value) pairs
            _speaker_id = None
            for k, v in speaker_map.items():
                if k == settings.MELOTTS_SPEAKER:
                    _speaker_id = v
                    break
        if _speaker_id is None:
            # default to the first speaker if the requested one isnâ€™t found
            _speaker_id = next(iter(speaker_map.values()))
    return _tts_model, int(_speaker_id)


def synthesize_to_file(text: str, output_path: Path) -> None:
    model, speaker_id = get_melo_model()
    model.tts_to_file(
        text=text,
        speaker_id=speaker_id,
        output_path=str(output_path),
        speed=settings.MELOTTS_SPEED,
    )

````

## backend/core/remote_speech.py

``python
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

    with httpx.Client(timeout=settings.REMOTE_SPEECH_TIMEOUT_SECONDS) as client:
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

````

## backend/core/whisper_stt.py

``python
import audioop
import logging
import os
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel

from core.config import settings

logger = logging.getLogger(__name__)
_model: WhisperModel | None = None
_model_disabled_reason: str | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    duration: float
    avg_logprob: float | None
    no_speech_prob: float | None
    compression_ratio: float | None


def _normalize_audio_to_wav(input_path: Path) -> Path:
    try:
        with wave.open(str(input_path), "rb") as wav_file:
            num_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
    except wave.Error:
        return input_path

    if sample_width != 2:
        frames = audioop.lin2lin(frames, sample_width, 2)
        sample_width = 2

    if num_channels > 1:
        frames = audioop.tomono(frames, sample_width, 0.5, 0.5)

    target_rate = settings.WHISPER_SAMPLE_RATE
    if sample_rate != target_rate:
        frames, _ = audioop.ratecv(frames, sample_width, 1, sample_rate, target_rate, None)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        normalized_path = Path(tmp.name)

    with wave.open(str(normalized_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(target_rate)
        wav_file.writeframes(frames)

    return normalized_path


def _build_model(model_name: str, compute_type: str) -> WhisperModel:
    thread_count = max(1, settings.WHISPER_CPU_THREADS)
    os.environ.setdefault("OMP_NUM_THREADS", str(thread_count))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(thread_count))
    os.environ.setdefault("MKL_NUM_THREADS", str(thread_count))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(thread_count))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(thread_count))
    logger.info(
        "Loading faster-whisper model",
        extra={
            "whisper_model": model_name,
            "whisper_device": settings.WHISPER_DEVICE,
            "whisper_compute_type": compute_type,
            "whisper_cpu_threads": thread_count,
        },
    )
    return WhisperModel(
        model_name,
        device=settings.WHISPER_DEVICE,
        compute_type=compute_type,
        cpu_threads=thread_count,
        num_workers=settings.WHISPER_NUM_WORKERS,
        download_root=str(Path(__file__).resolve().parents[1] / "models" / "whisper"),
    )


def get_whisper_model() -> WhisperModel:
    global _model, _model_disabled_reason
    if _model_disabled_reason is not None:
        raise RuntimeError(_model_disabled_reason)

    if _model is None:
        candidates = [(settings.WHISPER_MODEL, settings.WHISPER_COMPUTE_TYPE)]
        allow_tiny_fallback = os.getenv("WHISPER_ALLOW_TINY_FALLBACK", "").lower() in {
            "1",
            "true",
            "yes",
        }
        if allow_tiny_fallback and settings.WHISPER_MODEL != "tiny.en":
            candidates.append(("tiny.en", "int8"))

        last_error: Exception | None = None
        for model_name, compute_type in candidates:
            try:
                _model = _build_model(model_name, compute_type)
                break
            except Exception as error:
                last_error = error
                logger.warning(
                    "faster-whisper model load failed for %s/%s: %s",
                    model_name,
                    compute_type,
                    error,
                )
                _model = None

        if _model is None:
            configured_only = (
                f"Unable to initialize faster-whisper model '{settings.WHISPER_MODEL}'."
            )
            if allow_tiny_fallback:
                configured_only = (
                    "Unable to initialize a faster-whisper model. Tried the configured model "
                    f"'{settings.WHISPER_MODEL}' and the tiny fallback."
                )
            _model_disabled_reason = configured_only
            raise RuntimeError(configured_only) from last_error

    return _model


def prewarm_whisper_stt() -> None:
    get_whisper_model()
    logger.info(
        "faster-whisper STT prewarmed",
        extra={
            "whisper_model": settings.WHISPER_MODEL,
            "whisper_compute_type": settings.WHISPER_COMPUTE_TYPE,
        },
    )


def transcribe_audio_file_with_metadata(audio_path: Path) -> TranscriptionResult:
    model = get_whisper_model()
    normalized_path = _normalize_audio_to_wav(audio_path)
    try:
        segments, _ = model.transcribe(
            str(normalized_path),
            language=settings.WHISPER_LANGUAGE,
            beam_size=settings.WHISPER_BEAM_SIZE,
            best_of=settings.WHISPER_BEST_OF,
            temperature=0.0,
            vad_filter=settings.WHISPER_USE_VAD,
            vad_parameters={
                "min_silence_duration_ms": settings.WHISPER_VAD_MIN_SILENCE_MS,
            },
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        segment_list = list(segments)
        parts = [
            segment.text.strip()
            for segment in segment_list
            if getattr(segment, "text", "").strip()
        ]
        avg_logprobs = [
            float(segment.avg_logprob)
            for segment in segment_list
            if getattr(segment, "avg_logprob", None) is not None
        ]
        no_speech_probs = [
            float(segment.no_speech_prob)
            for segment in segment_list
            if getattr(segment, "no_speech_prob", None) is not None
        ]
        compression_ratios = [
            float(segment.compression_ratio)
            for segment in segment_list
            if getattr(segment, "compression_ratio", None) is not None
        ]
        duration = 0.0
        if segment_list:
            duration = max(float(getattr(segment, "end", 0.0) or 0.0) for segment in segment_list)

        return TranscriptionResult(
            text=" ".join(parts).strip(),
            duration=duration,
            avg_logprob=(sum(avg_logprobs) / len(avg_logprobs)) if avg_logprobs else None,
            no_speech_prob=max(no_speech_probs) if no_speech_probs else None,
            compression_ratio=max(compression_ratios) if compression_ratios else None,
        )
    finally:
        if normalized_path != audio_path:
            normalized_path.unlink(missing_ok=True)


def transcribe_audio_file(audio_path: Path) -> str:
    return transcribe_audio_file_with_metadata(audio_path).text

````

## backend/core/vosk_stt.py

``python
import audioop
import json
import logging
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from core.config import settings

logger = logging.getLogger(__name__)
_model = None


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    duration: float
    avg_word_confidence: float | None = None
    min_word_confidence: float | None = None


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path


def get_vosk_model():
    global _model
    if _model is None:
        try:
            from vosk import Model, SetLogLevel
        except Exception as error:
            raise RuntimeError(
                "Vosk STT is not installed. Install the 'vosk' Python package first."
            ) from error

        model_path = _resolve_path(settings.VOSK_MODEL_PATH)
        if not model_path.exists():
            raise RuntimeError(f"Vosk model not found at {model_path}")

        SetLogLevel(-1)
        logger.info("Loading Vosk STT model from %s", model_path)
        try:
            _model = Model(str(model_path))
        except Exception as error:
            expected_files = [
                model_path / "am" / "final.mdl",
                model_path / "graph" / "HCLr.fst",
                model_path / "graph" / "Gr.fst",
                model_path / "conf" / "model.conf",
            ]
            file_state = ", ".join(
                f"{path.relative_to(model_path)}={'yes' if path.exists() else 'no'}"
                for path in expected_files
            )
            raise RuntimeError(
                "Failed to create Vosk model. "
                f"path={model_path}; exists={model_path.exists()}; "
                f"python={sys.executable}; files=[{file_state}]"
            ) from error

    return _model


def _normalize_audio_to_vosk_wav(input_path: Path) -> tuple[Path, float]:
    with wave.open(str(input_path), "rb") as wav_file:
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        frames = wav_file.readframes(frame_count)

    duration = frame_count / sample_rate if sample_rate else 0.0

    if sample_width != 2:
        frames = audioop.lin2lin(frames, sample_width, 2)
        sample_width = 2

    if num_channels > 1:
        frames = audioop.tomono(frames, sample_width, 0.5, 0.5)
        num_channels = 1

    rms = audioop.rms(frames, sample_width) if frames else 0
    if 0 < rms < settings.STT_LOW_RMS_THRESHOLD:
        target_gain = settings.STT_TARGET_RMS / rms
        gain = min(
            settings.STT_MAX_GAIN_MULTIPLIER,
            max(settings.STT_GAIN_MULTIPLIER, target_gain),
        )
        frames = audioop.mul(frames, sample_width, gain)

    target_rate = settings.VOSK_SAMPLE_RATE
    if sample_rate != target_rate:
        frames, _ = audioop.ratecv(
            frames, sample_width, num_channels, sample_rate, target_rate, None
        )
        sample_rate = target_rate

    if (
        input_path.suffix.lower() == ".wav"
        and num_channels == 1
        and sample_width == 2
        and sample_rate == target_rate
        and rms >= settings.STT_LOW_RMS_THRESHOLD
    ):
        return input_path, duration

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        normalized_path = Path(tmp.name)

    with wave.open(str(normalized_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(target_rate)
        wav_file.writeframes(frames)

    return normalized_path, duration


def transcribe_audio_file_with_metadata(audio_path: Path) -> TranscriptionResult:
    try:
        from vosk import KaldiRecognizer
    except Exception as error:
        raise RuntimeError(
            "Vosk STT is not installed. Install the 'vosk' Python package first."
        ) from error

    try:
        normalized_path, duration = _normalize_audio_to_vosk_wav(audio_path)
    except wave.Error as error:
        raise RuntimeError(
            "Vosk STT expects WAV audio. The frontend recorder should upload speech.wav."
        ) from error

    confidences: list[float] = []
    try:
        with wave.open(str(normalized_path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            recognizer = KaldiRecognizer(get_vosk_model(), sample_rate)
            recognizer.SetWords(True)
            if settings.VOSK_MAX_ALTERNATIVES > 0:
                recognizer.SetMaxAlternatives(settings.VOSK_MAX_ALTERNATIVES)

            parts: list[str] = []
            while True:
                data = wav_file.readframes(4000)
                if not data:
                    break
                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "").strip()
                    if text:
                        parts.append(text)
                    confidences.extend(
                        float(word["conf"])
                        for word in result.get("result", [])
                        if "conf" in word
                    )

            final = json.loads(recognizer.FinalResult())
            final_text = final.get("text", "").strip()
            if final_text:
                parts.append(final_text)
            confidences.extend(
                float(word["conf"])
                for word in final.get("result", [])
                if "conf" in word
            )
    finally:
        if normalized_path != audio_path:
            normalized_path.unlink(missing_ok=True)

    return TranscriptionResult(
        text=" ".join(parts).strip(),
        duration=duration,
        avg_word_confidence=(sum(confidences) / len(confidences)) if confidences else None,
        min_word_confidence=min(confidences) if confidences else None,
    )


def transcribe_audio_file(audio_path: Path) -> str:
    return transcribe_audio_file_with_metadata(audio_path).text

````

## backend/core/config.py

``python
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    OLLAMA_URL: str = "https://ollama.aaptor.com"
    OLLAMA_TIMEOUT: float = 120.0
    WHISPER_MODEL: str = "tiny.en"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    WHISPER_LANGUAGE: str = "en"
    WHISPER_CPU_THREADS: int = 1
    WHISPER_NUM_WORKERS: int = 1
    WHISPER_BEAM_SIZE: int = 1
    WHISPER_BEST_OF: int = 1
    WHISPER_USE_VAD: bool = True
    WHISPER_VAD_MIN_SILENCE_MS: int = 500
    PREWARM_STT: bool = False
    PREWARM_TTS: bool = False
    ENABLE_SERVER_STT: bool = True
    STT_PROVIDER: str = "vosk"
    REMOTE_STT_URL: str = ""
    REMOTE_STT_FILE_FIELD: str = "file"
    VOSK_MODEL_PATH: str = "models/vosk/vosk-model-small-en-us-0.15"
    VOSK_SAMPLE_RATE: int = 16000
    VOSK_MAX_ALTERNATIVES: int = 0
    WHISPER_SAMPLE_RATE: int = 16000
    PIPER_MODEL_PATH: str = "models/piper/en_US-lessac-low.onnx"
    PIPER_MODEL_CONFIG_PATH: str | None = None
    PIPER_SAMPLE_RATE: int = 16000
    TURN_MIN_SILENCE_DURATION: float = 0.4
    TURN_MIN_SPEECH_DURATION: float = 0.08
    TURN_ACTIVATION_THRESHOLD: float = 0.3
    TURN_MIN_ENDPOINTING_DELAY: float = 0.25
    TURN_MAX_ENDPOINTING_DELAY: float = 0.8
    TURN_MIN_INTERRUPTION_DURATION: float = 0.2
    STT_UNCLEAR_TOKEN: str = "[UNCLEAR_RESPONSE]"
    STT_MIN_RECOGNIZABLE_AUDIO_SECONDS: float = 0.8
    STT_IGNORE_SHORT_AUDIO_SECONDS: float = 0.7
    STT_IGNORE_SHORT_TRANSCRIPT_AUDIO_SECONDS: float = 1.6
    STT_MIN_CONFIDENT_WORDS: int = 2
    STT_MIN_CONFIDENT_CHARS: int = 6
    STT_LOW_RMS_THRESHOLD: int = 1100
    STT_GAIN_MULTIPLIER: float = 3.0
    STT_TARGET_RMS: int = 1800
    STT_MAX_GAIN_MULTIPLIER: float = 4.5
    STT_MIN_WORD_CONFIDENCE: float = 0.6
    STT_MIN_AVG_WORD_CONFIDENCE: float = 0.7
    STT_MIN_AVG_LOGPROB: float = -0.85
    STT_MAX_NO_SPEECH_PROB: float = 0.55
    STT_MAX_COMPRESSION_RATIO: float = 2.4
    STT_MIN_ACCEPTED_AUDIO_SECONDS: float = 1.2
    STT_MIN_ACCEPTED_WORDS: int = 3
    STT_MIN_ACCEPTED_CHARS: int = 12
    STT_STRICT_BACKGROUND_AUDIO_SECONDS: float = 1.4
    STT_STRICT_BACKGROUND_MAX_WORDS: int = 4
    STT_STRICT_BACKGROUND_MAX_CHARS: int = 18
    STT_IGNORE_SHORT_PHRASE_AUDIO_SECONDS: float = 3.0
    STT_IGNORE_SHORT_PHRASE_MAX_WORDS: int = 2
    STT_STOPWORD_GIBBERISH_RATIO: float = 0.75
    VOICE_LLM_TEMPERATURE: float = 0.35
    VOICE_MAX_TOKENS: int = 80
    VOICE_TTS_PROVIDER: str = "piper"
    REMOTE_TTS_URL: str = ""
    REMOTE_SPEECH_TIMEOUT_SECONDS: float = 60.0
    INTERVIEW_FAST_MODE: bool = True
    CHAT_MAX_TOKENS: int = 80
    CHAT_TEMPERATURE: float = 0.35
    PIPER_SYNTH_TIMEOUT_SECONDS: float = 6.0
    MONGODB_URL: str = "mongodb://localhost:27017"
    DATABASE_NAME: str = "aaptor_interviewer"
    REQUIRE_MONGODB: bool = False
    MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = 3000
    MODEL_NAME: str = "llama3:8b"
    LIVEKIT_URL: str = "ws://localhost:7880"
    LIVEKIT_SERVER_URL: str = ""
    LIVEKIT_API_KEY: str = "devkey"
    LIVEKIT_API_SECRET: str = "devsecret"
    LIVEKIT_SETUP_TIMEOUT_SECONDS: float = 8.0
    VOICE_MODE: str = "auto"
    USE_LIVEKIT_VOICE: bool = False

    @property
    def livekit_url(self) -> str:
        return self.LIVEKIT_SERVER_URL.strip() or self.LIVEKIT_URL

    model_config = SettingsConfigDict(
        env_file=(PROJECT_DIR / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()

````

## backend/.env

``
MONGODB_URL=mongodb+srv://gisul2102_db_user:5cNJ1DcNCxwaJDaU@cluster0.dwcfp0l.mongodb.net/?appName=Cluster0
DATABASE_NAME=aaptor_interviewer
REQUIRE_MONGODB=false
MONGODB_SERVER_SELECTION_TIMEOUT_MS=3000
MODEL_NAME=llama3:8b
OLLAMA_URL=https://ollama.aaptor.com
OLLAMA_TIMEOUT=300
WHISPER_MODEL=tiny.en
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
WHISPER_LANGUAGE=en
WHISPER_CPU_THREADS=1
WHISPER_NUM_WORKERS=1
WHISPER_BEAM_SIZE=1
WHISPER_BEST_OF=1
WHISPER_USE_VAD=true
WHISPER_VAD_MIN_SILENCE_MS=500
PREWARM_STT=false
PREWARM_TTS=false
ENABLE_SERVER_STT=true
STT_PROVIDER=remote
REMOTE_STT_URL=http://192.168.1.40:1000/stt
REMOTE_STT_FILE_FIELD=file
VOSK_MODEL_PATH=models/vosk/vosk-model-small-en-us-0.15
VOSK_SAMPLE_RATE=16000
VOSK_MAX_ALTERNATIVES=0
PIPER_MODEL_PATH=models/piper/en_US-lessac-low.onnx
PIPER_MODEL_CONFIG_PATH=models/piper/en_US-lessac-low.onnx.json
PIPER_SAMPLE_RATE=16000
VOICE_TTS_PROVIDER=remote
REMOTE_TTS_URL=http://192.168.1.40:1000/tts
REMOTE_SPEECH_TIMEOUT_SECONDS=60
INTERVIEW_FAST_MODE=true
CHAT_MAX_TOKENS=80
CHAT_TEMPERATURE=0.35
TURN_MIN_SILENCE_DURATION=0.45
TURN_MIN_SPEECH_DURATION=0.18
TURN_ACTIVATION_THRESHOLD=0.45
TURN_MIN_ENDPOINTING_DELAY=0.3
TURN_MAX_ENDPOINTING_DELAY=1.0
TURN_MIN_INTERRUPTION_DURATION=0.25
STT_UNCLEAR_TOKEN=[UNCLEAR_RESPONSE]
STT_MIN_RECOGNIZABLE_AUDIO_SECONDS=0.8
STT_IGNORE_SHORT_AUDIO_SECONDS=0.65
STT_IGNORE_SHORT_TRANSCRIPT_AUDIO_SECONDS=1.3
STT_MIN_CONFIDENT_WORDS=2
STT_MIN_CONFIDENT_CHARS=6
STT_LOW_RMS_THRESHOLD=1100
STT_GAIN_MULTIPLIER=2.2
STT_MIN_AVG_LOGPROB=-0.85
STT_MAX_NO_SPEECH_PROB=0.55
STT_MAX_COMPRESSION_RATIO=2.4
STT_MIN_ACCEPTED_AUDIO_SECONDS=0.8
STT_MIN_ACCEPTED_WORDS=2
STT_MIN_ACCEPTED_CHARS=6
LIVEKIT_URL=ws://103.173.99.217:7880
LIVEKIT_SERVER_URL=ws://103.173.99.217:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
LIVEKIT_SETUP_TIMEOUT_SECONDS=8
VOICE_MODE=auto
USE_LIVEKIT_VOICE=false
PYTHONWARNINGS=ignore
LIVEKIT_DISABLE_ADAPTIVE_INTERRUPTION=true

````

## frontend/src/lib/api.ts

``typescript
import type {
  ChatResponse,
  InterviewConfig,
  ScoresResponse,
  SetupResponse,
} from "@/types/interview";

const configuredApiRoot = process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "");
const isLocalFrontend =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1");

export const API_ROOT = isLocalFrontend
  ? "http://localhost:8000"
  : configuredApiRoot || "http://localhost:8000";

export const API_BASE = `${API_ROOT}/api/interview`;

async function fetchWithTimeout(
  input: RequestInfo | URL,
  init: RequestInit = {},
  timeoutMs = 15000
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, {
      ...init,
      signal: controller.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error(
        `Request timed out after ${Math.round(timeoutMs / 1000)} seconds`
      );
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      (data as { detail?: string } | null)?.detail || "Request failed";
    throw new Error(message);
  }

  return data as T;
}

export async function setupInterview(
  config: InterviewConfig
): Promise<SetupResponse> {
  const response = await fetchWithTimeout(`${API_BASE}/setup`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  }, 300000);
  return handleResponse<SetupResponse>(response);
}

export async function sendMessage(
  session_id: string,
  message: string
): Promise<ChatResponse> {
  const response = await fetchWithTimeout(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id, message }),
  }, 90000);
  return handleResponse<ChatResponse>(response);
}

export async function scoreInterview(
  session_id: string
): Promise<ScoresResponse> {
  const response = await fetchWithTimeout(`${API_BASE}/score`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id }),
  }, 90000);
  return handleResponse<ScoresResponse>(response);
}

export async function transcribeAudio(
  session_id: string,
  audio: Blob
): Promise<string> {
  const formData = new FormData();
  formData.append("audio", audio, "speech.wav");

  const response = await fetchWithTimeout(`${API_BASE}/transcribe?session_id=${session_id}`, {
    method: "POST",
    body: formData,
  }, 45000);
  const data = await handleResponse<{ text: string }>(response);
  return data.text;
}

export async function synthesizeSpeech(
  session_id: string,
  text: string
): Promise<Blob> {
  const response = await fetchWithTimeout(`${API_BASE}/speak`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id, text }),
  }, 65000);

  if (!response.ok) {
    let message = "Speech synthesis failed";
    try {
      const data = (await response.json()) as { detail?: string };
      message = data.detail || message;
    } catch {
      // Keep the generic message when the backend returns non-JSON.
    }
    throw new Error(message);
  }

  return response.blob();
}

````

## frontend/src/components/VoiceInterview.tsx

``tsx
"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BarVisualizer,
  LiveKitRoom,
  RoomAudioRenderer,
  useVoiceAssistant,
} from "@livekit/components-react";
import "@livekit/components-styles";

import { API_BASE, sendMessage, synthesizeSpeech, transcribeAudio } from "@/lib/api";

type Props = {
  livekitUrl: string;
  livekitToken: string;
  sessionId: string;
  candidateName: string;
  role: string;
  initialQuestion?: string;
  voiceMode?: "manual" | "realtime";
  onComplete: (sessionId: string) => void;
};

type WavRecorder = {
  audioContext: AudioContext;
  processor: ScriptProcessorNode;
  source: MediaStreamAudioSourceNode;
  stream: MediaStream;
  chunks: Float32Array[];
};

type AudioPlayback = {
  audio: HTMLAudioElement;
  url: string;
};

type BrowserSpeechRecognitionResult = {
  readonly 0: {
    transcript: string;
  };
};

type BrowserSpeechRecognitionEvent = {
  results: {
    length: number;
    [index: number]: BrowserSpeechRecognitionResult;
  };
};

type BrowserSpeechRecognition = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onend: (() => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null;
  abort: () => void;
  start: () => void;
  stop: () => void;
};

type BrowserSpeechRecognitionConstructor = new () => BrowserSpeechRecognition;

declare global {
  interface Window {
    webkitAudioContext?: typeof AudioContext;
    SpeechRecognition?: BrowserSpeechRecognitionConstructor;
    webkitSpeechRecognition?: BrowserSpeechRecognitionConstructor;
  }
}

const getBrowserSpeechRecognition = () => {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
};

const downsampleBuffer = (buffer: Float32Array, inputRate: number, outputRate: number) => {
  if (outputRate === inputRate) return buffer;
  const ratio = inputRate / outputRate;
  const outputLength = Math.round(buffer.length / ratio);
  const output = new Float32Array(outputLength);
  let inputOffset = 0;
  for (let outputOffset = 0; outputOffset < outputLength; outputOffset += 1) {
    const nextInputOffset = Math.round((outputOffset + 1) * ratio);
    let sum = 0;
    let count = 0;
    for (let i = inputOffset; i < nextInputOffset && i < buffer.length; i += 1) {
      sum += buffer[i];
      count += 1;
    }
    output[outputOffset] = count ? sum / count : 0;
    inputOffset = nextInputOffset;
  }
  return output;
};

const encodeWav = (chunks: Float32Array[], inputRate: number, outputRate = 16000) => {
  const totalLength = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  const samples = downsampleBuffer(merged, inputRate, outputRate);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (position: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(position + i, value.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, outputRate, true);
  view.setUint32(28, outputRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let sampleOffset = 44;
  for (let i = 0; i < samples.length; i += 1, sampleOffset += 2) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(sampleOffset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
};

function InterviewRoom({
  sessionId,
  candidateName,
  role,
  initialQuestion,
  onComplete,
}: Omit<Props, "livekitUrl" | "livekitToken">) {
  const [isComplete, setIsComplete] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isPreparingSpeech, setIsPreparingSpeech] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [hasPlayedOpening, setHasPlayedOpening] = useState(false);
  const [micError, setMicError] = useState("");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [displayedPrompt, setDisplayedPrompt] = useState(
    initialQuestion || "Could you begin by briefly introducing yourself?"
  );
  const [interviewerGuidance, setInterviewerGuidance] = useState("");
  const completeTimerRef = useRef<number | null>(null);
  const recorderRef = useRef<WavRecorder | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);
  const browserTranscriptRef = useRef("");
  const spokenTurnsRef = useRef<Set<string>>(new Set());
  const preferredVoiceRef = useRef<SpeechSynthesisVoice | null>(null);
  const openingPromptKeyRef = useRef("");
  const currentAudioRef = useRef<AudioPlayback | null>(null);
  const playbackIdRef = useRef(0);
  const useBrowserTts = process.env.NEXT_PUBLIC_VOICE_TTS_PROVIDER === "browser";
  const openingPrompt =
    `Hi ${candidateName}, I'm Alex. I'll be conducting your interview for the ${role} position today. ` +
    displayedPrompt;

  useEffect(() => {
    setDisplayedPrompt(
      initialQuestion || "Could you begin by briefly introducing yourself?"
    );
    setInterviewerGuidance("");
    setHasPlayedOpening(false);
    openingPromptKeyRef.current = "";
  }, [initialQuestion, sessionId]);

  useEffect(() => {
    const pickPreferredVoice = () => {
      const voices = window.speechSynthesis.getVoices();
      preferredVoiceRef.current =
        voices.find((voice) => voice.lang.toLowerCase() === "en-in") ||
        voices.find((voice) => /india|indian|heera|ravi/i.test(voice.name)) ||
        voices.find((voice) => voice.lang.toLowerCase().startsWith("en-")) ||
        null;
    };

    pickPreferredVoice();
    window.speechSynthesis.addEventListener("voiceschanged", pickPreferredVoice);
    return () => {
      window.speechSynthesis.removeEventListener("voiceschanged", pickPreferredVoice);
    };
  }, []);

  const cancelCurrentSpeechPlayback = useCallback(() => {
    playbackIdRef.current += 1;
    window.speechSynthesis.cancel();

    const playback = currentAudioRef.current;
    if (playback) {
      playback.audio.pause();
      playback.audio.src = "";
      URL.revokeObjectURL(playback.url);
      currentAudioRef.current = null;
    }
  }, []);

  const stopCurrentSpeech = useCallback(() => {
    cancelCurrentSpeechPlayback();
    setIsPreparingSpeech(false);
    setIsSpeaking(false);
  }, [cancelCurrentSpeechPlayback]);

  const canRecord =
    !isComplete &&
    !isSubmitting &&
    !isPreparingSpeech &&
    !isSpeaking &&
    hasPlayedOpening;
  const statusMessage = isSubmitting
    ? "Alex is analyzing your answer..."
    : isPreparingSpeech
    ? "Preparing Alex's voice..."
    : isSpeaking
    ? "Alex is speaking..."
    : isRecording
    ? "Recording your answer..."
    : hasPlayedOpening
    ? "Ready for your answer"
    : "Press play to hear the question";

  const speakInBrowser = useCallback((text: string) => {
    if (!text.trim()) return Promise.resolve();
    window.speechSynthesis.cancel();
    return new Promise<void>((resolve) => {
      const utterance = new SpeechSynthesisUtterance(text);
      if (preferredVoiceRef.current) {
        utterance.voice = preferredVoiceRef.current;
        utterance.lang = preferredVoiceRef.current.lang;
      } else {
        utterance.lang = "en-IN";
      }
      utterance.rate = 0.92;
      utterance.pitch = 1.02;
      utterance.onend = () => resolve();
      utterance.onerror = () => resolve();
      window.speechSynthesis.speak(utterance);
    });
  }, []);

  const speakReply = useCallback(async (text: string) => {
    if (!text.trim()) return;
    stopCurrentSpeech();
    const playbackId = playbackIdRef.current;
    setIsPreparingSpeech(true);
    if (useBrowserTts) {
      setIsPreparingSpeech(false);
      setIsSpeaking(true);
      await speakInBrowser(text);
      if (playbackIdRef.current === playbackId) setIsSpeaking(false);
      return;
    }

    try {
      const audioBlob = await synthesizeSpeech(sessionId, text);
      if (playbackIdRef.current !== playbackId) return;
      const audioUrl = URL.createObjectURL(audioBlob);
      const audio = new Audio(audioUrl);
      currentAudioRef.current = { audio, url: audioUrl };
      await new Promise<void>((resolve, reject) => {
        audio.onplaying = () => {
          if (playbackIdRef.current !== playbackId) return;
          setIsPreparingSpeech(false);
          setIsSpeaking(true);
        };
        audio.onended = () => {
          if (currentAudioRef.current?.url === audioUrl) {
            currentAudioRef.current = null;
            URL.revokeObjectURL(audioUrl);
          }
          resolve();
        };
        audio.onerror = () => {
          if (currentAudioRef.current?.url === audioUrl) {
            currentAudioRef.current = null;
            URL.revokeObjectURL(audioUrl);
          }
          reject(new Error("Audio playback failed"));
        };
        void audio.play().catch(reject);
      });
    } catch (error) {
      if (playbackIdRef.current !== playbackId) return;
      console.warn("Piper playback failed; falling back to browser TTS", error);
      setIsPreparingSpeech(false);
      setIsSpeaking(true);
      await speakInBrowser(text);
    } finally {
      if (playbackIdRef.current === playbackId) {
        setIsPreparingSpeech(false);
        setIsSpeaking(false);
      }
    }
  }, [sessionId, speakInBrowser, stopCurrentSpeech, useBrowserTts]);

  const playOpeningPrompt = useCallback(async () => {
    const openingPromptKey = `${sessionId}:${openingPrompt}`;
    if (openingPromptKeyRef.current === openingPromptKey) return;
    openingPromptKeyRef.current = openingPromptKey;
    setMicError("");
    await speakReply(openingPrompt);
    setHasPlayedOpening(true);
  }, [openingPrompt, sessionId, speakReply]);

  const cleanupRecorder = useCallback(() => {
    const recorder = recorderRef.current;
    if (recorder) {
      recorder.processor.disconnect();
      recorder.source.disconnect();
      recorder.stream.getTracks().forEach((track) => track.stop());
      void recorder.audioContext.close();
      recorderRef.current = null;
    }
    setIsRecording(false);
  }, []);

  const cleanupBrowserRecognition = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;
      recognitionRef.current.abort();
      recognitionRef.current = null;
    }
  }, []);

  const stopBrowserRecognition = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }
  }, []);

  const transcribeWithBrowser = useCallback(() => {
    const SpeechRecognition = getBrowserSpeechRecognition();
    if (!SpeechRecognition) return false;

    cleanupBrowserRecognition();
    browserTranscriptRef.current = "";
    const recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = "en-IN";
    recognition.onresult = (event) => {
      const parts: string[] = [];
      for (let index = 0; index < event.results.length; index += 1) {
        const transcript = event.results[index]?.[0]?.transcript;
        if (transcript) parts.push(transcript);
      }
      browserTranscriptRef.current = parts.join(" ").replace(/\s+/g, " ").trim();
    };
    recognition.onerror = () => {
      browserTranscriptRef.current = "";
    };
    recognitionRef.current = recognition;
    recognition.start();
    return true;
  }, [cleanupBrowserRecognition]);

  const submitAnswerText = useCallback(async (answerText: string) => {
    const trimmed = answerText.trim();
    if (!trimmed) {
      setMicError("I could not hear a clear answer. Please try again.");
      return;
    }

    setMicError("");
    setLiveTranscript(trimmed);
    const response = await sendMessage(sessionId, trimmed);
    if (response.next_question?.trim()) {
      setDisplayedPrompt(response.next_question.trim());
      setInterviewerGuidance(response.message?.trim() || "");
    } else if (response.active_prompt?.trim()) {
      setDisplayedPrompt(response.active_prompt.trim());
      setInterviewerGuidance(response.message?.trim() || response.reply?.trim() || "");
    } else if (response.current_question?.trim()) {
      setDisplayedPrompt(response.current_question.trim());
      setInterviewerGuidance(response.message?.trim() || response.reply?.trim() || "");
    } else if (response.message?.trim()) {
      setInterviewerGuidance(response.message.trim());
    } else if (response.reply?.trim()) {
      setInterviewerGuidance(response.reply.trim());
    }
    if (response.reply) {
      spokenTurnsRef.current.add(response.reply);
      void speakReply(response.reply);
    }
    if (response.is_complete) {
      setIsComplete(true);
      completeTimerRef.current = window.setTimeout(() => onComplete(sessionId), 3000);
    }
  }, [onComplete, sessionId, speakReply]);

  const submitRecordedAnswer = useCallback(async (audioBlob: Blob, browserTranscript: string) => {
    if (!audioBlob.size && !browserTranscript.trim()) {
      setMicError("I did not catch any audio. Please try again.");
      return;
    }

    setIsSubmitting(true);
    setMicError("");
    try {
      if (browserTranscript.trim()) {
        await submitAnswerText(browserTranscript);
        return;
      }

      const transcript = await transcribeAudio(sessionId, audioBlob);
      await submitAnswerText(transcript);
    } catch (error) {
      console.error("Failed to submit recorded answer", error);
      const fallbackText = browserTranscript.trim() || browserTranscriptRef.current.trim();
      if (fallbackText) {
        await submitAnswerText(fallbackText);
      } else {
        setMicError(error instanceof Error ? error.message : "Failed to submit answer.");
      }
    } finally {
      setIsSubmitting(false);
      browserTranscriptRef.current = "";
    }
  }, [sessionId, submitAnswerText]);

  const stopRecording = useCallback(async () => {
    const recorder = recorderRef.current;
    if (!recorder) {
      cleanupRecorder();
      return;
    }

    const audioBlob = encodeWav(recorder.chunks, recorder.audioContext.sampleRate);
    stopBrowserRecognition();
    const browserTranscript = browserTranscriptRef.current.trim();
    cleanupRecorder();
    await submitRecordedAnswer(audioBlob, browserTranscript);
  }, [cleanupRecorder, stopBrowserRecognition, submitRecordedAnswer]);

  const startRecording = useCallback(async () => {
    if (!canRecord || isRecording) return;
    setMicError("");
    setLiveTranscript("");

    try {
      transcribeWithBrowser();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          autoGainControl: true,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      const audioContext = new AudioContextClass();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];

      processor.onaudioprocess = (event) => {
        chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(audioContext.destination);
      recorderRef.current = { audioContext, processor, source, stream, chunks };
      setIsRecording(true);
    } catch (error) {
      console.error("Unable to enable microphone", error);
      setMicError("Microphone permission failed. Please allow mic access and try again.");
      cleanupRecorder();
    }
  }, [canRecord, cleanupRecorder, isRecording, transcribeWithBrowser]);

  useEffect(() => {
    return () => {
      cancelCurrentSpeechPlayback();
      setIsPreparingSpeech(false);
      cleanupRecorder();
      cleanupBrowserRecognition();
      if (completeTimerRef.current) window.clearTimeout(completeTimerRef.current);
    };
  }, [cancelCurrentSpeechPlayback, cleanupBrowserRecognition, cleanupRecorder]);

  return (
    <div style={{ minHeight: "100vh", background: "#0f0f0f", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", fontFamily: "sans-serif", color: "white", padding: "2rem" }}>
      <div style={{ textAlign: "center", marginBottom: "2rem" }}>
        <h1 style={{ fontSize: "1.5rem", fontWeight: 500, margin: 0 }}>Interview - {role}</h1>
        <p style={{ color: "#888", margin: "0.5rem 0 0" }}>Candidate: {candidateName}</p>
      </div>

      <div style={{ width: 120, height: 120, borderRadius: "50%", background: "#1a1a2e", border: "2px solid #333", display: "flex", alignItems: "center", justifyContent: "center", marginBottom: "1.5rem", fontSize: "2.5rem" }}>
        A
      </div>

      <p style={{ color: isRecording || isSpeaking ? "#bfdbfe" : "#22c55e", fontSize: "1.1rem", marginBottom: "1rem" }}>
        {statusMessage}
      </p>

      <p style={{ color: "#cbd5e1", fontSize: "0.95rem", margin: "0 0 1.5rem", maxWidth: 560, textAlign: "center" }}>
        {displayedPrompt}
      </p>

      {interviewerGuidance && (
        <p style={{ color: "#93c5fd", fontSize: "0.92rem", margin: "0 0 1.5rem", maxWidth: 560, textAlign: "center" }}>
          {interviewerGuidance}
        </p>
      )}

      <button
        type="button"
        onClick={() => {
          if (!hasPlayedOpening) {
            void playOpeningPrompt();
          } else if (isRecording) {
            void stopRecording();
          } else {
            void startRecording();
          }
        }}
        disabled={
          isPreparingSpeech ||
          isSpeaking ||
          isSubmitting ||
          (!hasPlayedOpening ? false : !canRecord && !isRecording)
        }
        style={{
          border: "1px solid #3b82f6",
          borderRadius: 8,
          background: isRecording ? "#dc2626" : !hasPlayedOpening || canRecord ? "#2563eb" : "#374151",
          color: "white",
          cursor:
            isPreparingSpeech ||
            isSpeaking ||
            isSubmitting ||
            (!hasPlayedOpening ? false : !canRecord && !isRecording)
              ? "not-allowed"
              : "pointer",
          fontSize: "1rem",
          fontWeight: 600,
          marginBottom: "1rem",
          minWidth: 180,
          padding: "0.75rem 1rem",
        }}
      >
        {isPreparingSpeech
          ? "Preparing..."
          : isSubmitting
          ? "Analyzing..."
          : isRecording
          ? "Submit answer"
          : hasPlayedOpening
          ? "Start answer"
          : "Play question"}
      </button>

      {liveTranscript && (
        <p style={{ color: "#cbd5e1", fontSize: "0.95rem", margin: "0 0 1rem", maxWidth: 520, textAlign: "center" }}>
          {liveTranscript}
        </p>
      )}

      {micError && (
        <p style={{ color: "#fca5a5", fontSize: "0.9rem", margin: 0 }}>{micError}</p>
      )}

      {isComplete && (
        <div style={{ position: "absolute", inset: 0, background: "rgba(0,0,0,0.85)", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "1rem" }}>
          <div style={{ fontSize: "3rem" }}>âœ“</div>
          <h2 style={{ fontSize: "1.5rem", margin: 0 }}>Interview Complete</h2>
          <p style={{ color: "#888" }}>Loading your results...</p>
        </div>
      )}
    </div>
  );
}

function RealtimeInterviewRoom({
  sessionId,
  candidateName,
  role,
  onComplete,
}: Omit<Props, "livekitUrl" | "livekitToken" | "initialQuestion" | "voiceMode">) {
  const { state, audioTrack } = useVoiceAssistant();
  const [isComplete, setIsComplete] = useState(false);
  const [statusError, setStatusError] = useState("");
  const completeTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const pollSession = async () => {
      try {
        const response = await fetch(`${API_BASE}/session/${sessionId}`);
        if (!response.ok) return;
        const data = (await response.json()) as { status?: string };
        if (data.status === "completed") {
          setIsComplete(true);
          completeTimerRef.current = window.setTimeout(() => onComplete(sessionId), 3000);
        }
      } catch {
        setStatusError("Unable to check interview status.");
      }
    };

    const interval = window.setInterval(() => void pollSession(), 5000);
    void pollSession();
    return () => {
      window.clearInterval(interval);
      if (completeTimerRef.current) window.clearTimeout(completeTimerRef.current);
    };
  }, [onComplete, sessionId]);

  const stateKey = String(state ?? "connecting").toLowerCase();
  const statusMessage =
    stateKey === "speaking"
      ? "Alex is speaking..."
      : stateKey === "listening"
      ? "Alex is listening..."
      : stateKey === "thinking"
      ? "Alex is thinking..."
      : "Connecting to Alex...";

  return (
    <div style={{ minHeight: "100vh", background: "#0f0f0f", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", fontFamily: "sans-serif", color: "white", padding: "2rem" }}>
      <RoomAudioRenderer />

      <div style={{ textAlign: "center", marginBottom: "2rem" }}>
        <h1 style={{ fontSize: "1.5rem", fontWeight: 500, margin: 0 }}>Interview - {role}</h1>
        <p style={{ color: "#888", margin: "0.5rem 0 0" }}>Candidate: {candidateName}</p>
      </div>

      <div style={{ width: 120, height: 120, borderRadius: "50%", background: "#1a1a2e", border: "2px solid #333", display: "flex", alignItems: "center", justifyContent: "center", marginBottom: "1.5rem", fontSize: "2.5rem" }}>
        A
      </div>

      {stateKey === "speaking" && audioTrack && (
        <div style={{ marginBottom: "1.5rem", width: 200 }}>
          <BarVisualizer state={state} barCount={7} trackRef={audioTrack} style={{ height: 48 }} />
        </div>
      )}

      <p style={{ color: stateKey === "listening" ? "#22c55e" : "#bfdbfe", fontSize: "1.1rem", marginBottom: "1rem" }}>
        {statusMessage}
      </p>

      {statusError && (
        <p style={{ color: "#fca5a5", fontSize: "0.9rem", margin: 0 }}>{statusError}</p>
      )}

      {isComplete && (
        <div style={{ position: "absolute", inset: 0, background: "rgba(0,0,0,0.85)", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "1rem" }}>
          <div style={{ fontSize: "3rem" }}>âœ“</div>
          <h2 style={{ fontSize: "1.5rem", margin: 0 }}>Interview Complete</h2>
          <p style={{ color: "#888" }}>Loading your results...</p>
        </div>
      )}
    </div>
  );
}

export default function VoiceInterview({
  livekitUrl,
  livekitToken,
  sessionId,
  candidateName,
  role,
  initialQuestion,
  voiceMode = "manual",
  onComplete,
}: Props) {
  const livekitConnectionKey = `${sessionId}:${livekitUrl}:${livekitToken}`;
  const [failedLivekitConnectionKey, setFailedLivekitConnectionKey] = useState<
    string | null
  >(null);
  const livekitFailed = failedLivekitConnectionKey === livekitConnectionKey;

  if (voiceMode === "realtime" && livekitUrl && livekitToken && !livekitFailed) {
    return (
      <LiveKitRoom
        serverUrl={livekitUrl}
        token={livekitToken}
        connect={true}
        audio={true}
        video={false}
        onError={(error) => {
          console.error("LiveKit connection error", error);
          setFailedLivekitConnectionKey(livekitConnectionKey);
        }}
      >
        <RealtimeInterviewRoom
          sessionId={sessionId}
          candidateName={candidateName}
          role={role}
          onComplete={onComplete}
        />
      </LiveKitRoom>
    );
  }

  return (
    <InterviewRoom
      sessionId={sessionId}
      candidateName={candidateName}
      role={role}
      initialQuestion={initialQuestion}
      onComplete={onComplete}
    />
  );
}

````

## frontend/.env.local

``
NEXT_PUBLIC_LIVEKIT_URL=ws://172.26.34.31:7880
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_VOICE_TTS_PROVIDER=piper

````

