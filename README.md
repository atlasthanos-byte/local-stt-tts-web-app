# TTS-STT Sentence-Level Editor

A Flask web application for speech-to-text (STT) transcription and text-to-speech (TTS) generation with sentence-level editing capabilities.

## Features

- **Speech-to-Text (STT)**: Transcribe audio files or YouTube videos using OpenAI Whisper
- **Text-to-Speech (TTS)**: Generate natural-sounding speech using Kokoro TTS
- **Sentence-Level Editing**: Edit, reorder, and regenerate individual sentences
- **AI Text Processing**: Format and enhance text using Ollama or GROQ AI models
- **Chunked Processing**: Handle long audio files efficiently with 1-minute chunks

## Requirements

- Python 3.11+
- FFmpeg (for audio processing)
- espeak (for phonemization in TTS)
- For GPU: CUDA-capable GPU with drivers installed

## Installation

### Using uv (recommended)

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv --python=3.11 venv

# Install pip (required for spacy models)
uv pip install pip --python venv/bin/python

# For CPU-only setup:
source venv/bin/activate && pip install -r requirements-cpu.txt

# For GPU setup (CUDA 12.x):
source venv/bin/activate && pip install -r requirements-gpu.txt
```

### Using pip

```bash
python3.11 -m venv venv
source venv/bin/activate

# For CPU:
pip install -r requirements-cpu.txt

# For GPU:
pip install -r requirements-gpu.txt
```

## System Dependencies

### Ubuntu/Debian
```bash
sudo apt update
sudo apt install ffmpeg espeak
```

### macOS
```bash
brew install ffmpeg espeak
```

### Windows
- Download and install FFmpeg from https://ffmpeg.org/download.html
- Download and install eSpeak from https://espeak.sourceforge.net/

## Running the Application

```bash
source venv/bin/activate
python AUDIO-STT-TTS-with-sentence-editor-and-Youtube-UP.py
```

The app will be available at:
- http://127.0.0.1:8008
- http://YOUR_IP:8008 (for network access)

## Usage

1. **Step 1 - Get Text**: Upload audio, paste YouTube URL, or enter text manually
2. **Step 2 - Process Text**: Use AI to format and enhance the text (optional)
3. **Step 3 - Generate Speech**: Choose voice settings and generate audio

### AI Providers
- **Ollama**: Local AI models (requires Ollama running on localhost:11434)
- **GROQ**: Cloud AI API (requires API key from https://groq.com)

### Voices Available
- Female: af_heart, af_alloy, af_bella
- Male: am_adam, am_echo, am_michael

## Troubleshooting

### CORS Errors with Ollama
If you see CORS errors when using Ollama, the app includes a proxy route (`/proxy/ollama/tags`) that bypasses this issue automatically.

### Kokoro Model Download
First TTS generation downloads models from HuggingFace (~300MB). This may take 1-2 minutes on first use.

### NumPy Compatibility
If you encounter `numpy.dtype size changed` errors, use the provided requirements files which pin NumPy to 1.x compatible versions.

### Memory Issues
- For long audio files, use chunked transcription
- GPU mode requires ~4GB VRAM minimum
- CPU mode works on systems with 8GB+ RAM

## Project Structure

```
├── AUDIO-STT-TTS-with-sentence-editor-and-Youtube-UP.py  # Main Flask app
├── requirements-cpu.txt                                   # CPU-only dependencies
├── requirements-gpu.txt                                   # GPU/CUDA dependencies
├── README.md                                              # This file
└── venv/                                                  # Virtual environment
```

## License

MIT License - Feel free to use and modify as needed.
