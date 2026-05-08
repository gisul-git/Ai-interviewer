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
    REMOTE_TTS_TIMEOUT_SECONDS: float = 12.0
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
