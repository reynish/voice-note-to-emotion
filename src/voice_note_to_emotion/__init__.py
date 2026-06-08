"""Voice Note to Emotion - LangGraph Deep Agent.

Analyzes audio clips through two sub-agents:
1. Emotion recognition (wav2vec2-lg-xlsr-en-speech-emotion-recognition)
2. Speech-to-text transcription (OpenAI Whisper)

Results are orchestrated by a LangGraph agent.
"""

from voice_note_to_emotion.orchestrator import OrchestratorAgent

__all__ = ["OrchestratorAgent"]
