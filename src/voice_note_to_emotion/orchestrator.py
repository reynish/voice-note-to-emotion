"""Orchestrator agent using LangGraph to coordinate sub-agents."""

from __future__ import annotations

import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from voice_note_to_emotion.emotion_agent import EmotionAgent
from voice_note_to_emotion.transcription_agent import TranscriptionAgent


class AgentState(TypedDict, total=False):
    """State dict flowing through the LangGraph pipeline."""

    audio_path: str
    emotion_result: dict
    transcription_result: dict
    final_result: dict


class OrchestratorAgent:
    """Orchestrator that coordinates emotion and transcription sub-agents.

    Builds a LangGraph graph with two parallel sub-agent nodes:
    - emotion_node: runs EmotionAgent
    - transcription_node: runs TranscriptionAgent

    Both run on the same audio file and their results are combined
    in a final aggregation step.
    """

    def __init__(self, emotion_model: str | None = None, whisper_model: str = "tiny") -> None:
        self.emotion_agent = EmotionAgent(
            model_name=emotion_model or "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
        )
        self.transcription_agent = TranscriptionAgent(model_name=whisper_model)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph graph with parallel sub-agent nodes."""
        graph = StateGraph(AgentState)

        # Add sub-agent nodes
        graph.add_node("emotion_node", self.emotion_agent.run)
        graph.add_node("transcription_node", self.transcription_agent.run)
        graph.add_node("aggregate", self._aggregate)

        # Both sub-agents start from START and run in parallel conceptually
        graph.add_edge(START, "emotion_node")
        graph.add_edge(START, "transcription_node")

        # Both feed into the aggregate node
        graph.add_edge("emotion_node", "aggregate")
        graph.add_edge("transcription_node", "aggregate")
        graph.add_edge("aggregate", END)

        return graph.compile()

    def _aggregate(self, state: AgentState) -> dict:
        """Combine results from both sub-agents into a final result."""
        emotion_result = state.get("emotion_result", {})
        transcription_result = state.get("transcription_result", {})

        final_result = {
            "audio_path": state.get("audio_path", ""),
            "emotion": emotion_result,
            "transcription": transcription_result,
        }

        return {"final_result": final_result}

    def process(self, audio_path: str) -> dict:
        """Process an audio file through the full pipeline.

        Args:
            audio_path: Path to the audio file.

        Returns:
            Dict with 'emotion' and 'transcription' sub-dicts.

        Raises:
            FileNotFoundError: If the audio file does not exist.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        state = self.graph.invoke({"audio_path": audio_path})
        return state["final_result"]

    def run_graph(self, audio_path: str) -> dict:
        """Execute the full LangGraph and return the complete state.

        Args:
            audio_path: Path to the audio file.

        Returns:
            The full state dict after graph execution.

        Raises:
            FileNotFoundError: If the audio file does not exist.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        return self.graph.invoke({"audio_path": audio_path})
