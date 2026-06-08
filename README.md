# Voice Note to Emotion

A LangGraph deep agent that analyzes audio clips through two parallel sub-agents:

1. **Emotion Recognition** — Uses [wav2vec2-lg-xlsr-en-speech-emotion-recognition](https://huggingface.co/ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition) to classify the emotional tone of audio
2. **Speech-to-Text** — Uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2-based Whisper) to transcribe audio to text

## Quick Start

```bash
# Install dependencies
uv sync --group dev

# Run tests
uv run pytest tests/ -v

# Lint
uv run ruff check .
uv run ruff format --check .
```

## Usage

```python
from voice_note_to_emotion import OrchestratorAgent

orchestrator = OrchestratorAgent(whisper_model="tiny")
result = orchestrator.process("path/to/audio.wav")

print(result["emotion"])        # {"emotion": "happy", "scores": {...}}
print(result["transcription"])  # {"text": "hello world", "language": "en"}
```

## Architecture

```
         ┌─────────────────┐
         │  Orchestrator    │
         │  (LangGraph)     │
         └────────┬─────────┘
                  │
        ┌─────────┴──────────┐
        │                    │
┌───────▼────────┐  ┌────────▼───────┐
│ Emotion Agent  │  │ Transcription  │
│ (wav2vec2)     │  │ Agent (Whisper)│
└────────────────┘  └────────────────┘
```

Both sub-agents run as parallel nodes in a LangGraph `StateGraph` and their results are aggregated by the orchestrator.

## CI/CD

- **Pre-commit hook**: Runs `ruff` lint + format check and `pytest` on every commit
- **GitHub Actions**: Runs lint and tests on every push/PR to `main`
