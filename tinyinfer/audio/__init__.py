"""Audio pipelines: Whisper transcription (features -> greedy decoding -> text)."""
from .whisper_transcriber import WhisperGenerationConfig, WhisperTranscriber

__all__ = ["WhisperGenerationConfig", "WhisperTranscriber"]
