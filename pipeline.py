import torch
import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile
import os
from faster_whisper import WhisperModel
from llama_cpp import Llama
from silero_vad import VADIterator, load_silero_vad

# ── Config ────────────────────────────────────────────────────────────────────

WHISPER_MODEL_SIZE = "large-v3-turbo"
GEMMA_MODEL_PATH   = "models/gemma-4-E2B-it-Q4_K_M.gguf"
SAMPLE_RATE        = 16000
RECORD_SECONDS     = 5       # adjust as needed
vad_model = load_silero_vad()
vad_iterator = VADIterator(vad_model, sampling_rate=SAMPLE_RATE)

# ── Load models ───────────────────────────────────────────────────────────────

print("Loading Whisper...")
whisper = WhisperModel(
    WHISPER_MODEL_SIZE,
    device="cuda",
    compute_type="float16"   # efficient on NVIDIA
)

print("Loading Gemma...")
gemma = Llama(
    model_path=GEMMA_MODEL_PATH,
    n_gpu_layers=-1,          # offload all layers to GPU
    n_ctx=2048,
    verbose=False
)

print("Models ready.\n")

# ── Gemma cleanup prompt ──────────────────────────────────────────────────────

def clean_transcript(raw_text: str) -> str:
    prompt = f"""You are a transcript cleanup assistant. 
Your job is to take raw speech-to-text output and fix punctuation, 
capitalisation, and grammar. Do not change the meaning or add new content.
Only return the cleaned text, nothing else.

Raw transcript: {raw_text}
Cleaned text:"""

    response = gemma(
        prompt,
        max_tokens=512,
        temperature=0.2,      # low temp = consistent, predictable output
        stop=["\n\n"]
    )
    return response["choices"][0]["text"].strip()

# ── Audio recording ───────────────────────────────────────────────────────────

def record_audio() -> str:
    print("Listening... (will stop when you stop speaking)")
    chunk_size = 512
    recorded_chunks = []
    silence_count = 0
    max_silence_chunks = 60  # ~6 seconds of silence before stopping

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="float32", blocksize=chunk_size) as stream:
        while True:
            chunk, _ = stream.read(chunk_size)
            chunk_1d = chunk[:, 0]
            recorded_chunks.append(chunk_1d)

            speech = vad_iterator(torch.from_numpy(chunk_1d))
            if speech:
                silence_count = 0
            else:
                silence_count += 1
                if silence_count > max_silence_chunks and len(recorded_chunks) > 20:
                    break

    print("Speech ended, processing...")
    audio = np.concatenate(recorded_chunks)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio, SAMPLE_RATE)
    return tmp.name

# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline():
    audio_path = record_audio()

    try:
        # Stage 1: Transcribe
        print("Transcribing...")
        segments, info = whisper.transcribe(
            audio_path,
            beam_size=5,
            language="en"     # change or remove for auto-detect
        )
        raw_text = " ".join(seg.text.strip() for seg in segments)
        print(f"\nRaw transcript:  {raw_text}")

        # Stage 2: Clean up with Gemma
        print("Cleaning up with Gemma...")
        clean_text = clean_transcript(raw_text)
        print(f"Cleaned text:    {clean_text}")

        return clean_text

    finally:
        os.unlink(audio_path)  # clean up temp file

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    while True:
        input("\nPress Enter to record, Ctrl+C to quit...")
        result = run_pipeline()
        print(f"\n── Final output ──\n{result}\n")