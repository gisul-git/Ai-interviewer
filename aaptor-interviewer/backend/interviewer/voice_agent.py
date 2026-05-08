import sys
import os
import json
import asyncio
import logging
import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(
    dotenv_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
    override=False,
)

logging.getLogger("pymongo").setLevel(logging.WARNING)
logging.getLogger("pymongo.topology").setLevel(logging.WARNING)
logging.getLogger("pymongo.connection").setLevel(logging.WARNING)

from livekit import agents
from livekit.agents import (
    Agent,
    AgentSession,
    RoomInputOptions,
    TurnHandlingOptions,
    stt as agent_stt,
)
from livekit.plugins import silero

from core.config import settings
from interviewer.ollama_llm import OllamaLLM
from interviewer.livekit_oss_audio import BrowserTTS, PiperTTS, WhisperCppSTT

logger = logging.getLogger("voice-agent")


def _build_tts():
    provider = settings.VOICE_TTS_PROVIDER.strip().lower()
    if provider in {"piper", "remote"}:
        return PiperTTS()
    if provider != "browser":
        logger.warning("Unknown VOICE_TTS_PROVIDER=%s; using browser TTS", provider)
    return BrowserTTS()


async def entrypoint(ctx: agents.JobContext):
    logger.info(f"Job received for room: {ctx.room.name}")
    await ctx.connect()
    logger.info("Connected to LiveKit room")

    metadata = {}
    try:
        metadata = json.loads(ctx.room.metadata or "{}")
    except Exception:
        pass
    if not metadata:
        try:
            metadata = json.loads(getattr(ctx.job, "metadata", "") or "{}")
        except Exception:
            metadata = {}

    session_id = metadata.get("session_id")
    logger.info(f"Session ID: {session_id}")

    if not session_id:
        logger.error("No session_id in room metadata")
        return

    from interviewer.prompts import build_interviewer_system_prompt
    from interviewer.session_manager import session_manager

    session = await session_manager.get_session(session_id)
    if not session:
        logger.error(f"Session {session_id} not found")
        return

    config = session.config
    questions = session.questions
    total_questions = len(questions)

    logger.info(f"Loaded session: {config.candidate_name} - {config.role}")
    logger.info(f"Questions: {total_questions}")

    system_prompt = build_interviewer_system_prompt(config, questions)

    vad_instance = None
    try:
        vad_instance = ctx.proc.userdata.get("vad")
    except Exception:
        pass
    if not vad_instance:
        vad_instance = silero.VAD.load(
            min_silence_duration=settings.TURN_MIN_SILENCE_DURATION,
            min_speech_duration=settings.TURN_MIN_SPEECH_DURATION,
            activation_threshold=settings.TURN_ACTIVATION_THRESHOLD,
        )

    agent_session = AgentSession(
        vad=vad_instance,
        stt=agent_stt.StreamAdapter(
            stt=WhisperCppSTT(),
            vad=vad_instance,
        ),
        llm=OllamaLLM(
            model=settings.MODEL_NAME,
            url=settings.OLLAMA_URL,
            temperature=settings.VOICE_LLM_TEMPERATURE,
            max_tokens=settings.VOICE_MAX_TOKENS,
        ),
        tts=_build_tts(),
        turn_handling=TurnHandlingOptions(
            turn_detection="vad",
            endpointing={
                "mode": "fixed",
                "min_delay": settings.TURN_MIN_ENDPOINTING_DELAY,
                "max_delay": settings.TURN_MAX_ENDPOINTING_DELAY,
            },
            interruption={
                "enabled": True,
                "mode": "vad",
                "min_duration": settings.TURN_MIN_INTERRUPTION_DURATION,
                "resume_false_interruption": True,
            },
            preemptive_generation={
                "enabled": True,
                "preemptive_tts": True,
                "max_speech_duration": 5.0,
                "max_retries": 2,
            },
        ),
    )

    candidate_turns = 0
    agent_turns = 0

    @agent_session.on("conversation_item_added")
    def on_item(event):
        nonlocal candidate_turns, agent_turns
        try:
            item = getattr(event, "item", event)
            role = str(getattr(item, "role", "unknown"))
            content = (
                getattr(item, "content", None)
                or getattr(item, "text_content", "")
                or getattr(item, "text", "")
                or ""
            )
            if hasattr(content, "__iter__") and not isinstance(content, str):
                parts = []
                for c in content:
                    if hasattr(c, "text"):
                        parts.append(str(c.text))
                    else:
                        parts.append(str(c))
                text = " ".join(parts)
            else:
                text = str(content)

            logger.info(f"[ITEM role={role}]: {text[:80]}")

            if role in ("user", "human"):
                if settings.STT_UNCLEAR_TOKEN in text:
                    logger.info("[CANDIDATE unclear audio] not counting this turn")
                    return
                candidate_turns += 1
                logger.info(f"[CANDIDATE {candidate_turns}/{total_questions}]")
                asyncio.create_task(
                    session_manager.add_turn(session_id, "candidate", text)
                )

            elif role in ("assistant", "agent"):
                agent_turns += 1
                logger.info(f"[ALEX {agent_turns}]: {text[:80]}")
                asyncio.create_task(
                    session_manager.add_turn(session_id, "interviewer", text)
                )
                if "completes our interview" in text.lower():
                    asyncio.create_task(session_manager.mark_complete(session_id))

        except Exception as e:
            logger.error(f"Error in conversation_item_added: {e}")

    interviewer = Agent(instructions=system_prompt)

    await agent_session.start(
        interviewer,
        room=ctx.room,
        room_input_options=RoomInputOptions(),
    )

    greeting = (
        f"Hi {config.candidate_name}, I'm Alex. "
        f"I'll be conducting your interview for the {config.role} position today. "
        f"Let's get started. "
        f"{questions[0].text if questions else 'Could you begin by briefly introducing yourself?'}"
    )
    logger.info("Sending greeting...")
    await session_manager.add_turn(session_id, "interviewer", greeting)
    await agent_session.say(greeting, allow_interruptions=False)


def prewarm(proc: agents.JobProcess):
    logger.info("Prewarming Silero VAD...")
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=settings.TURN_MIN_SILENCE_DURATION,
        min_speech_duration=settings.TURN_MIN_SPEECH_DURATION,
        activation_threshold=settings.TURN_ACTIVATION_THRESHOLD,
    )
    try:
        if settings.PREWARM_STT:
            if settings.STT_PROVIDER.strip().lower() == "remote" or settings.REMOTE_STT_URL.strip():
                logger.info("Skipping remote STT prewarm")
            elif settings.STT_PROVIDER.strip().lower() == "vosk":
                from core.vosk_stt import get_vosk_model

                get_vosk_model()
                logger.info("Prewarmed Vosk STT")
            else:
                from core.whisper_stt import prewarm_whisper_stt

                prewarm_whisper_stt()
                logger.info("Prewarmed faster-whisper STT")

        if settings.PREWARM_TTS:
            if settings.VOICE_TTS_PROVIDER.strip().lower() == "remote":
                logger.info("Skipping remote TTS prewarm")
            else:
                from core.piper_tts import get_piper_voice

                get_piper_voice()
                logger.info("Prewarmed Piper TTS")
    except Exception as error:
        logger.warning("Model prewarm failed: %s", error)

    try:
        warmup_payload = {
            "model": settings.MODEL_NAME,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0,
        }
        with httpx.Client(timeout=5.0) as client:
            client.post(
                f"{settings.OLLAMA_URL.rstrip('/')}/v1/chat/completions",
                json=warmup_payload,
            )
        logger.info("Prewarmed Ollama voice model")
    except Exception as error:
        logger.warning("Ollama warmup failed: %s", error)

    logger.info("VAD prewarmed")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            ws_url=settings.livekit_url,
            api_key=settings.LIVEKIT_API_KEY,
            api_secret=settings.LIVEKIT_API_SECRET,
        )
    )
