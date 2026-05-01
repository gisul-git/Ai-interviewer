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
