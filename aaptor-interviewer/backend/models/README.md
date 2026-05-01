Place your lightweight local speech models here.

Recommended defaults for this project:

Vosk STT
- Install `vosk`
- Download/extract `vosk-model-small-en-us-0.15`
- Place the extracted model in `backend/models/vosk/vosk-model-small-en-us-0.15/`
- Keep `STT_PROVIDER=vosk` and `VOSK_SAMPLE_RATE=16000`

Piper TTS
- Install `piper-tts`
- Download the voice `en_US-lessac-low`
- Place these files in `backend/models/piper/`
- `en_US-lessac-low.onnx`
- `en_US-lessac-low.onnx.json`

Example Piper download command:
```powershell
python -m piper.download_voices --data-dir backend/models/piper en_US-lessac-low
```

faster-whisper is still present as a fallback provider, but the fast local voice
path uses Vosk for STT and Piper for TTS.
