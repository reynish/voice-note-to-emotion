"""Emotion recognition sub-agent using wav2vec2-lg-xlsr-en-speech-emotion-recognition."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import librosa
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


@dataclass
class EmotionAgent:
    """Sub-agent that classifies emotion from an audio file.

    Uses the HuggingFace model ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition
    to predict the emotion in a given audio clip.
    """

    model_name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
    _model: AutoModelForAudioClassification | None = field(default=None, repr=False, init=False)
    _feature_extractor: AutoFeatureExtractor | None = field(default=None, repr=False, init=False)

    @property
    def model(self) -> AutoModelForAudioClassification:
        if self._model is None:
            self._model = AutoModelForAudioClassification.from_pretrained(self.model_name)
        return self._model

    @property
    def feature_extractor(self) -> AutoFeatureExtractor:
        if self._feature_extractor is None:
            self._feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
        return self._feature_extractor

    def predict(self, audio_path: str) -> dict:
        """Predict emotion from an audio file.

        Args:
            audio_path: Path to the audio file.

        Returns:
            Dict with 'emotion' (str) and 'scores' (dict mapping labels to floats).

        Raises:
            FileNotFoundError: If the audio file does not exist.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        audio, sr = librosa.load(audio_path, sr=16000)

        inputs = self.feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.nn.functional.softmax(logits, dim=-1)[0]

        id2label = self.model.config.id2label
        scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
        predicted_id = int(torch.argmax(probs))
        emotion = id2label[predicted_id]

        return {"emotion": emotion, "scores": scores}

    def run(self, state: dict) -> dict:
        """Run as a LangGraph node.

        Args:
            state: State dict with 'audio_path' key.

        Returns:
            Dict with 'emotion_result' key.
        """
        audio_path = state["audio_path"]
        result = self.predict(audio_path)
        return {"emotion_result": result}
