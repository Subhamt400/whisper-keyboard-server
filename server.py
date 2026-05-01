from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tempfile, os, torch, numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from llama_cpp import Llama
from silero_vad import load_silero_vad, VADIterator

app = FastAPI()

WHISPER_MODEL_SIZE = "large-v3-turbo"
GEMMA_MODEL_PATH   = "models/gemma-4-E2B-it-Q4_K_M.gguf"

print("Loading Whisper...")
whisper = WhisperModel(WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")

print("Loading Gemma...")
gemma = Llama(model_path=GEMMA_MODEL_PATH, n_gpu_layers=-1, n_ctx=2048, verbose=False)

print("Server ready.")

def clean_transcript(raw_text: str) -> str:
    prompt = f"""You are a transcript cleanup assistant.
Fix punctuation, capitalisation, and grammar. Do not change meaning or add content.
Only return the cleaned text, nothing else.

Raw transcript: {raw_text}
Cleaned text:"""
    response = gemma(prompt, max_tokens=512, temperature=0.2, stop=["\n\n"])
    return response["choices"][0]["text"].strip()

@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        tmp.write(await audio.read())
        tmp.close()
        segments, _ = whisper.transcribe(tmp.name, beam_size=5, language="en")
        raw_text = " ".join(seg.text.strip() for seg in segments)
        clean_text = clean_transcript(raw_text)
        return JSONResponse({"raw": raw_text, "clean": clean_text})
    finally:
        os.unlink(tmp.name)