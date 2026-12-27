"""Audio pipelines: Whisper and Paraformer transcription (features -> tokens -> text)."""
from .paraformer_transcriber import ParaformerTranscriber, split_on_silence
from .whisper_transcriber import WhisperGenerationConfig, WhisperTranscriber

__all__ = [
    "ParaformerTranscriber",
    "WhisperGenerationConfig",
    "WhisperTranscriber",
    "split_on_silence",
]
