"""Tests for the orchestrator agent."""

import numpy as np
import pytest

from voice_note_to_emotion.orchestrator import OrchestratorAgent


class TestOrchestratorAgent:
    """Tests for the orchestrator that coordinates sub-agents."""

    def test_init_creates_agents(self):
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        assert orchestrator is not None

    def test_process_returns_combined_results(self, tmp_path):
        """process() should return both emotion and transcription results."""
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = orchestrator.process(str(audio_path))
        assert isinstance(result, dict)
        assert "emotion" in result
        assert "transcription" in result

    def test_process_emotion_result_structure(self, tmp_path):
        """Emotion result should have emotion and scores."""
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = orchestrator.process(str(audio_path))
        assert "emotion" in result["emotion"]
        assert "scores" in result["emotion"]

    def test_process_transcription_result_structure(self, tmp_path):
        """Transcription result should have text and language."""
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = orchestrator.process(str(audio_path))
        assert "text" in result["transcription"]
        assert "language" in result["transcription"]

    def test_process_nonexistent_file_raises(self):
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        with pytest.raises(FileNotFoundError):
            orchestrator.process("/nonexistent/path.wav")

    def test_run_graph_returns_state(self, tmp_path):
        """The LangGraph graph should execute and return full state."""
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = orchestrator.run_graph(str(audio_path))
        assert "audio_path" in result
        assert "emotion_result" in result
        assert "transcription_result" in result
        assert "final_result" in result

    def test_final_result_includes_audio_path(self, tmp_path):
        """Final result should echo back the audio path."""
        orchestrator = OrchestratorAgent(whisper_model="tiny")
        audio_path = tmp_path / "test.wav"
        _create_wav(audio_path, duration_sec=1.0, sample_rate=16000)

        result = orchestrator.run_graph(str(audio_path))
        assert result["audio_path"] == str(audio_path)


def _create_wav(path, duration_sec: float = 1.0, sample_rate: int = 16000):
    """Helper to create a minimal wav file with silence."""
    import soundfile as sf

    samples = np.zeros(int(sample_rate * duration_sec), dtype=np.float32)
    sf.write(str(path), samples, sample_rate)
