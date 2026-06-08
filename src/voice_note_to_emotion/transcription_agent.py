"""Speech-to-text transcription sub-agent using faster-whisper."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from faster_whisper import WhisperModel


@dataclass
class TranscriptionAgent:
    """Sub-agent that transcribes audio to text using faster-whisper.

    Uses CTranslate2-based Whisper for fast, efficient transcription
    without requiring ffmpeg.
    """

    model_name: str = "base"
    _model: WhisperModel | None = field(default=None, repr=False, init=False)

    @property
    def model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio_path: str) -> dict:
        """Transcribe an audio file to text.

        Args:
            audio_path: Path to the audio file.

        Returns:
            Dict with 'text' (str) and 'language' (str).

        Raises:
            FileNotFoundError: If the audio file does not exist.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        segments, info = self.model.transcribe(audio_path, beam_size=1)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        language = info.language if info.language else "unknown"

        return {"text": text, "language": language}

    def run(self, state: dict) -> dict:
        """Run as a LangGraph node.

        Args:
            state: State dict with 'audio_path' key.

        Returns:
            Dict with 'transcription_result' key.
        """
        audio_path = state["audio_path"]
        result = self.transcribe(audio_path)
        return {"transcription_result": result}
