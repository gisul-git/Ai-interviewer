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
