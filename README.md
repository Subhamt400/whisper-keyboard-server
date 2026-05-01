# Whisper Keyboard Server

A CUDA-accelerated inference server that powers the Whisper Keyboard Android IME.
Uses OpenAI Whisper (large-v3-turbo) for transcription and Google Gemma 4 E2B for
intelligent transcript cleanup.

## Stack
- faster-whisper (Whisper large-v3-turbo)
- llama-cpp-python (Gemma 4 E2B-it, GGUF quantized)
- Silero VAD
- FastAPI + Uvicorn

## Requirements
- Windows/Linux with NVIDIA GPU
- CUDA 12.x
- Python 3.10–3.12

## Setup
pip install -r requirements.txt

Download Gemma 4 E2B GGUF (Q4_K_M) from:
https://huggingface.co/bartowski/google_gemma-4-E2B-it-GGUF

Place it at: models/gemma-4-E2B-it-Q4_K_M.gguf

## Run
uvicorn server:app --host 0.0.0.0 --port 8000

## API
POST /transcribe
- Form field: audio (wav file)
- Returns: { "raw": "...", "clean": "..." }
