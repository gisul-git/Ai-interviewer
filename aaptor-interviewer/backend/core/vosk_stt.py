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
