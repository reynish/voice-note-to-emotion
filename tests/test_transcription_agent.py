"""Tests for the speech-to-text transcription sub-agent."""

import numpy as np
import pytest

from voice_note_to_emotion.transcription_agent import TranscriptionAgent


class TestTranscriptionAgent:
    """Tests for the transcription sub-agent."""

    def test_init_with_default_model(self):
        agent = TranscriptionAgent()
        assert agent.model_name == "base"

    def test_init_with_custom_model(self):
        agent = TranscriptionAgent(model_name="tiny")
        assert agent.model_name == "tiny"

    def test_transcribe_returns_dict_with_text(self, tmp_path):
        """Agent should return a dict with 'text' key."""
        agent = TranscriptionAgent(model_name="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = agent.transcribe(str(audio_path))
        assert isinstance(result, dict)
        assert "text" in result
        assert isinstance(result["text"], str)

    def test_transcribe_returns_language(self, tmp_path):
        """Agent should return detected language."""
        agent = TranscriptionAgent(model_name="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = agent.transcribe(str(audio_path))
        assert "language" in result

    def test_transcribe_nonexistent_file_raises(self):
        agent = TranscriptionAgent(model_name="tiny")
        with pytest.raises(FileNotFoundError):
            agent.transcribe("/nonexistent/path.wav")

    def test_run_as_langgraph_node(self, tmp_path):
        """The agent should work as a LangGraph node accepting state dict."""
        agent = TranscriptionAgent(model_name="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        state = {"audio_path": str(audio_path)}
        result = agent.run(state)
        assert "transcription_result" in result
        assert "text" in result["transcription_result"]
        # Should only return the result, not echo the full state
        assert "audio_path" not in result


def _create_wav(path, duration_sec: float = 1.0, sample_rate: int = 16000):
    """Helper to create a minimal wav file with silence."""
    import soundfile as sf

    samples = np.zeros(int(sample_rate * duration_sec), dtype=np.float32)
    sf.write(str(path), samples, sample_rate)
