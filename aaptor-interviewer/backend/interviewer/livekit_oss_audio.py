import asyncio
import io
import re
import tempfile
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
import logging

from livekit.agents import stt as agent_stt
from livekit.agents import tts as agent_tts
from livekit.agents.language import LanguageCode
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import audio as audio_utils
from livekit.agents.utils.audio import calculate_audio_duration

from core.config import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    duration: float
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    avg_word_confidence: float | None = None
    min_word_confidence: float | None = None

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "had",
    "has", "have", "he", "her", "him", "his", "i", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "so", "that", "the", "their", "them",
    "there", "they", "this", "to", "was", "we", "were", "what", "when", "with",
    "would", "you", "your",
}


def _build_silence_wav(sample_rate: int, num_channels: int, duration_ms: int = 250) -> bytes:
    frame_count = max(1, int(sample_rate * duration_ms / 1000))
    silence_frame = (0).to_bytes(2, byteorder="little", signed=True)
    raw_frames = silence_frame * num_channels * frame_count

    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(num_channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(raw_frames)
        return buffer.getvalue()


def _uses_remote_stt() -> bool:
    return settings.STT_PROVIDER.strip().lower() == "remote" or bool(
        settings.REMOTE_STT_URL.strip()
    )


def _uses_remote_tts() -> bool:
    return settings.VOICE_TTS_PROVIDER.strip().lower() == "remote"


def _get_tts_sample_rate() -> int:
    if _uses_remote_tts():
        return settings.PIPER_SAMPLE_RATE

    from core.piper_tts import get_piper_sample_rate

    return get_piper_sample_rate()


def _synthesize_to_file(text: str, output_path: Path) -> None:
    if _uses_remote_tts():
        from core.remote_speech import synthesize_to_file
    else:
        from core.piper_tts import synthesize_to_file

    synthesize_to_file(text, output_path)


def _looks_like_background_fragment(text: str, audio_duration: float) -> bool:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return audio_duration < settings.STT_IGNORE_SHORT_AUDIO_SECONDS

    if normalized.lower() in {"uh", "um", "hmm", "mm", "huh", "yeah", "yes"}:
        return audio_duration <= settings.STT_IGNORE_SHORT_TRANSCRIPT_AUDIO_SECONDS

    word_count = len(normalized.split())
    char_count = len(normalized.replace(" ", ""))
    if (
        audio_duration <= settings.STT_IGNORE_SHORT_PHRASE_AUDIO_SECONDS
        and word_count <= settings.STT_IGNORE_SHORT_PHRASE_MAX_WORDS
    ):
        return True

    words = [word for word in re.findall(r"[a-zA-Z']+", normalized.lower()) if word]
    if words:
        stopword_ratio = sum(1 for word in words if word in _STOPWORDS) / len(words)
        if (
            len(words) >= 4
            and stopword_ratio >= settings.STT_STOPWORD_GIBBERISH_RATIO
        ):
            return True

    if (
        audio_duration <= settings.STT_STRICT_BACKGROUND_AUDIO_SECONDS
        and word_count <= settings.STT_STRICT_BACKGROUND_MAX_WORDS
        and char_count <= settings.STT_STRICT_BACKGROUND_MAX_CHARS
    ):
        return True

    return (
        audio_duration <= settings.STT_IGNORE_SHORT_TRANSCRIPT_AUDIO_SECONDS
        and word_count < settings.STT_MIN_CONFIDENT_WORDS
        and char_count < settings.STT_MIN_CONFIDENT_CHARS
    )


def _has_acceptable_transcription_quality(
    result: TranscriptionResult, audio_duration: float
) -> bool:
    text = " ".join(result.text.split()).strip()
    if not text:
        return False

    word_count = len(text.split())
    char_count = len(text.replace(" ", ""))
    if (
        audio_duration < settings.STT_MIN_ACCEPTED_AUDIO_SECONDS
        and word_count < settings.STT_MIN_ACCEPTED_WORDS
        and char_count < settings.STT_MIN_ACCEPTED_CHARS
    ):
        return False

    if (
        result.avg_logprob is not None
        and result.avg_logprob < settings.STT_MIN_AVG_LOGPROB
    ):
        return False

    if (
        result.no_speech_prob is not None
        and result.no_speech_prob > settings.STT_MAX_NO_SPEECH_PROB
    ):
        return False

    if (
        result.avg_word_confidence is not None
        and result.avg_word_confidence < settings.STT_MIN_AVG_WORD_CONFIDENCE
    ):
        return False

    if (
        result.min_word_confidence is not None
        and word_count <= settings.STT_MIN_CONFIDENT_WORDS
        and result.min_word_confidence < settings.STT_MIN_WORD_CONFIDENCE
    ):
        return False

    return not (
        result.compression_ratio is not None
        and result.compression_ratio > settings.STT_MAX_COMPRESSION_RATIO
    )


class WhisperCppSTT(agent_stt.STT):
    def __init__(self) -> None:
        super().__init__(
            capabilities=agent_stt.STTCapabilities(
                streaming=False,
                interim_results=False,
                diarization=False,
            )
        )

    @property
    def provider(self) -> str:
        if _uses_remote_stt():
            return "remote"
        return settings.STT_PROVIDER.strip().lower()

    @property
    def model(self) -> str:
        if self.provider == "remote":
            return settings.REMOTE_STT_URL
        if self.provider == "vosk":
            return settings.VOSK_MODEL_PATH
        return settings.WHISPER_MODEL

    async def _recognize_impl(
        self,
        buffer: audio_utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> agent_stt.SpeechEvent:
        frame = audio_utils.merge_frames(buffer) if isinstance(buffer, list) else buffer
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(frame.to_wav_bytes())
            audio_path = Path(tmp.name)

        try:
            try:
                if _uses_remote_stt():
                    from core.remote_speech import transcribe_audio_file

                    text = transcribe_audio_file(audio_path).strip()
                    transcription = TranscriptionResult(text=text, duration=0.0)
                elif settings.STT_PROVIDER.strip().lower() == "vosk":
                    from core.vosk_stt import transcribe_audio_file_with_metadata

                    vosk_result = transcribe_audio_file_with_metadata(audio_path)
                    text = vosk_result.text.strip()
                    transcription = TranscriptionResult(**vosk_result.__dict__)
                else:
                    from core.whisper_stt import transcribe_audio_file_with_metadata

                    transcription = transcribe_audio_file_with_metadata(audio_path)
                    text = transcription.text.strip()
            except Exception:
                logger.exception("%s transcription failed", settings.STT_PROVIDER)
                transcription = TranscriptionResult(
                    text="",
                    duration=0.0,
                )
                text = ""
        finally:
            audio_path.unlink(missing_ok=True)

        audio_duration = calculate_audio_duration(buffer)
        if text:
            logger.info(
                "%s recognized candidate audio",
                settings.STT_PROVIDER,
                extra={"audio_duration": audio_duration, "transcript": text},
            )

        if _looks_like_background_fragment(text, audio_duration):
            logger.info(
                "Ignoring short background speech fragment",
                extra={"audio_duration": audio_duration, "transcript": text},
            )
            text = ""

        if text and not _has_acceptable_transcription_quality(transcription, audio_duration):
            logger.info(
                "Ignoring low-confidence or ambient transcript",
                extra={
                    "audio_duration": audio_duration,
                    "transcript": text,
                    "avg_logprob": transcription.avg_logprob,
                    "no_speech_prob": transcription.no_speech_prob,
                    "compression_ratio": transcription.compression_ratio,
                },
            )
            text = ""

        if not text and audio_duration < settings.STT_IGNORE_SHORT_AUDIO_SECONDS:
            logger.info(
                "Ignoring sub-threshold audio segment",
                extra={"audio_duration": audio_duration},
            )
            return agent_stt.SpeechEvent(
                type=agent_stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[],
            )

        if not text and audio_duration >= settings.STT_MIN_RECOGNIZABLE_AUDIO_SECONDS:
            logger.warning(
                "%s could not confidently transcribe a user turn",
                settings.STT_PROVIDER,
                extra={"audio_duration": audio_duration},
            )
            text = settings.STT_UNCLEAR_TOKEN

        alternatives = []
        if text:
            alternatives.append(
                agent_stt.SpeechData(
                    language=LanguageCode("en"),
                    text=text,
                )
            )

        return agent_stt.SpeechEvent(
            type=agent_stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=alternatives,
        )

    async def aclose(self) -> None:
        return None


class PiperTTS(agent_tts.TTS):
    def __init__(self) -> None:
        sample_rate = _get_tts_sample_rate()
        super().__init__(
            capabilities=agent_tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )

    @property
    def provider(self) -> str:
        return "remote" if _uses_remote_tts() else "piper"

    @property
    def model(self) -> str:
        return settings.REMOTE_TTS_URL if _uses_remote_tts() else "piper"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> agent_tts.ChunkedStream:
        return _PiperChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        return None


class _PiperChunkedStream(agent_tts.ChunkedStream):
    async def _run(self, output_emitter: agent_tts.AudioEmitter) -> None:
        wav_bytes: bytes | None = None
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            out_path = Path(tmp.name)

        try:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(_synthesize_to_file, self.input_text, out_path),
                    timeout=settings.PIPER_SYNTH_TIMEOUT_SECONDS,
                )
            except asyncio.CancelledError:
                logger.info("Piper TTS synthesis cancelled")
                wav_bytes = _build_silence_wav(
                    settings.PIPER_SAMPLE_RATE, self._tts.num_channels
                )
                raise
            except asyncio.TimeoutError:
                logger.warning("Piper TTS timed out; browser fallback can speak the turn")
                wav_bytes = _build_silence_wav(settings.PIPER_SAMPLE_RATE, self._tts.num_channels)
            except Exception:
                logger.exception("Piper TTS failed; browser fallback can speak the turn")
                wav_bytes = _build_silence_wav(settings.PIPER_SAMPLE_RATE, self._tts.num_channels)
            else:
                wav_bytes = out_path.read_bytes()
        finally:
            try:
                out_path.unlink(missing_ok=True)
            except PermissionError:
                logger.warning("Skipping delayed Piper temp cleanup for %s", out_path)

        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/wav",
            stream=False,
        )
        assert wav_bytes is not None
        output_emitter.push(wav_bytes)


class BrowserTTS(agent_tts.TTS):
    def __init__(self) -> None:
        super().__init__(
            capabilities=agent_tts.TTSCapabilities(streaming=False),
            sample_rate=settings.PIPER_SAMPLE_RATE,
            num_channels=1,
        )

    @property
    def provider(self) -> str:
        return "browser"

    @property
    def model(self) -> str:
        return "browser-speech-synthesis"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> agent_tts.ChunkedStream:
        return _BrowserChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        return None


class _BrowserChunkedStream(agent_tts.ChunkedStream):
    async def _run(self, output_emitter: agent_tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/wav",
            stream=False,
        )
        output_emitter.push(
            _build_silence_wav(
                sample_rate=self._tts.sample_rate,
                num_channels=self._tts.num_channels,
                duration_ms=80,
            )
        )
