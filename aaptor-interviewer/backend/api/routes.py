import json
import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from livekit import api as livekit_api
from livekit.protocol.agent_dispatch import CreateAgentDispatchRequest
from pydantic import BaseModel

from core.ollama import ask_ollama
from core.piper_tts import synthesize_to_file

from core.config import settings
from interviewer.question_generator import generate_questions
from interviewer.prompts import (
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


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```json"):
        stripped = stripped[len("```json") :].lstrip()
    elif stripped.startswith("```"):
        stripped = stripped[len("```") :].lstrip()
    if stripped.endswith("```"):
        stripped = stripped[: -len("```")].rstrip()
    return stripped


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
        return "Thanks, I got that."
    if word_count < 30:
        return "Thanks, that makes sense."
    return "Thanks for walking me through that."


def _build_fast_interview_reply(session: SessionState, candidate_answer: str) -> tuple[str, bool]:
    candidate_turns = [turn for turn in session.turns if turn.role == "candidate"]
    next_question_index = len(candidate_turns)
    candidate_name = _first_name(session.config.candidate_name)
    acknowledgement = _answer_acknowledgement(candidate_answer)

    if next_question_index >= len(session.questions):
        return (
            f"Thank you so much for your time, {candidate_name}. "
            "That completes our interview. We really appreciate you sharing your experience.",
            True,
        )

    question = session.questions[next_question_index]
    return (
        f"{acknowledgement} Let's move to the next question. {question.text}",
        False,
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
        if settings.STT_PROVIDER.strip().lower() == "vosk":
            from core.vosk_stt import transcribe_audio_file
        else:
            from core.whisper_stt import transcribe_audio_file

        text = transcribe_audio_file(temp_path)
    except Exception as error:
        detail = f"{settings.STT_PROVIDER} transcription failed: {error}"
        raise HTTPException(status_code=503, detail=detail) from error
    finally:
        temp_path.unlink(missing_ok=True)

    return {"text": text}


@router.post("/setup")
async def setup(payload: SetupRequest):
    try:
        config = InterviewConfig(**payload.model_dump())
        questions: list[Question] = await generate_questions(config)
        session: SessionState = await session_manager.create_session(
            config=config, questions=questions
        )
        session_id = session.session_id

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
            or requested_voice_mode in {"realtime", "auto"}
        )
        active_voice_mode = "manual"

        if use_livekit_voice:
            try:
                lk = livekit_api.LiveKitAPI(
                    url=settings.LIVEKIT_URL,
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

                token = (
                    livekit_api.AccessToken(
                        settings.LIVEKIT_API_KEY,
                        settings.LIVEKIT_API_SECRET,
                    )
                    .with_identity(f"candidate-{session_id[:8]}")
                    .with_name(config.candidate_name)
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
            "questions_count": len(questions_response),
            "questions": questions_response,
            "livekit_url": settings.LIVEKIT_URL,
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
        reply, is_complete = _build_fast_interview_reply(session, payload.message)
        session_after_reply = await session_manager.add_turn(
            session_id=payload.session_id, role="interviewer", text=reply
        )
        if is_complete:
            await session_manager.mark_complete(payload.session_id)

        return {
            "reply": reply,
            "is_complete": is_complete,
            "turn_count": len(session_after_reply.turns),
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

    candidate_turns = [t for t in session.turns if t.role == "candidate"]
    if len(candidate_turns) > len(session.questions):
        candidate_turns = candidate_turns[1:]
    max_pairs = min(len(candidate_turns), len(session.questions))

    scores: dict = {}
    try:
        for idx in range(max_pairs):
            question = session.questions[idx]
            candidate_answer = candidate_turns[idx].text

            scoring_prompt = build_scoring_prompt(question, candidate_answer)
            content = await ask_ollama(
                messages=[{"role": "user", "content": scoring_prompt}],
                model=settings.MODEL_NAME,
                temperature=0,
                max_tokens=300,
            )

            content = _strip_markdown_fences(content)
            parsed = json.loads(content)

            await session_manager.save_score(
                session_id=payload.session_id,
                question_id=question.id,
                score_data=parsed,
            )
            scores[question.id] = parsed
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {error}") from error

    return {"session_id": payload.session_id, "scores": scores}


@router.post("/speak")
async def speak(payload: SpeakRequest):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        output = Path(tmp.name)

    try:
        synthesize_to_file(payload.text, output)
        audio_bytes = output.read_bytes()
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Piper TTS failed: {error}") from error
    finally:
        output.unlink(missing_ok=True)

    return StreamingResponse(iter([audio_bytes]), media_type="audio/wav")


@router.get("/session/{session_id}")
async def get_session(session_id: str):
    session = await session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session
