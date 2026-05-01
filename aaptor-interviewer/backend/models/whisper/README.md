This folder is used by `faster-whisper` as the local model cache.

Recommended CPU-friendly defaults for this project:
- `tiny.en`
- `base.en` only if your machine still has enough headroom

Example config:
- `WHISPER_MODEL=tiny.en`
- `WHISPER_COMPUTE_TYPE=int8`
