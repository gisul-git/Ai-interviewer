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
        # Robust lookup – works for dicts and for HParams (which acts like a namespace)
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
            # default to the first speaker if the requested one isn’t found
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
