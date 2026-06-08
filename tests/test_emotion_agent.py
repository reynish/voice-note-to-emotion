"""Tests for the emotion recognition sub-agent."""

import numpy as np
import pytest

from voice_note_to_emotion.emotion_agent import EmotionAgent


class TestEmotionAgent:
    """Tests for the emotion recognition sub-agent."""

    def test_init_with_default_model(self):
        agent = EmotionAgent()
        assert agent.model_name == "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

    def test_init_with_custom_model(self):
        agent = EmotionAgent(model_name="custom-model")
        assert agent.model_name == "custom-model"

    def test_predict_returns_dict_with_emotion(self, tmp_path):
        """Agent should return a dict with at least 'emotion' and 'scores' keys."""
        agent = EmotionAgent()
        # Create a tiny synthetic wav file (1 second of silence at 16kHz)
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = agent.predict(str(audio_path))
        assert isinstance(result, dict)
        assert "emotion" in result
        assert "scores" in result
        assert isinstance(result["emotion"], str)
        assert isinstance(result["scores"], dict)

    def test_predict_emotion_is_valid_label(self, tmp_path):
        """The predicted emotion should be one of the known labels."""
        agent = EmotionAgent()
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = agent.predict(str(audio_path))
        valid_emotions = {
            "angry",
            "disgust",
            "fearful",
            "happy",
            "neutral",
            "sad",
            "surprise",
        }
        assert result["emotion"].lower() in valid_emotions

    def test_predict_nonexistent_file_raises(self):
        agent = EmotionAgent()
        with pytest.raises(FileNotFoundError):
            agent.predict("/nonexistent/path.wav")

    def test_run_as_langgraph_node(self, tmp_path):
        """The agent should work as a LangGraph node accepting state dict."""
        agent = EmotionAgent()
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        state = {"audio_path": str(audio_path)}
        result = agent.run(state)
        assert "emotion_result" in result
        assert "emotion" in result["emotion_result"]
        # Should only return the result, not echo the full state
        assert "audio_path" not in result


def _create_wav(path, duration_sec: float = 1.0, sample_rate: int = 16000):
    """Helper to create a minimal wav file with silence."""
    import soundfile as sf

    samples = np.zeros(int(sample_rate * duration_sec), dtype=np.float32)
    sf.write(str(path), samples, sample_rate)
