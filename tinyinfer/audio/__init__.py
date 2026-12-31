"""Audio pipelines: Whisper / Paraformer / Qwen3-ASR transcription and TTS synthesis."""
from .paraformer_transcriber import ParaformerTranscriber, split_on_silence
from .qwen3_asr_transcriber import Qwen3ASRTranscriber
from .whisper_transcriber import WhisperGenerationConfig, WhisperTranscriber

__all__ = [
    "ParaformerTranscriber",
    "Qwen3ASRTranscriber",
    "WhisperGenerationConfig",
    "WhisperTranscriber",
    "split_on_silence",
]
