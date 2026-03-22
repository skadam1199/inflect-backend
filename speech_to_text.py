from fastapi import APIRouter, UploadFile, File
import httpx
import os

router = APIRouter()

ELEVENLABS_KEY = os.getenv("ELEVENLABS_API_KEY")

@router.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    if not ELEVENLABS_KEY:
        return {"error": "ELEVENLABS_API_KEY not set in environment"}

    audio_bytes = await audio.read()

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": ELEVENLABS_KEY},
            files={"file": (audio.filename, audio_bytes, audio.content_type)},
            data={"model_id": "scribe_v1"}
        )

    if response.status_code != 200:
        return {
            "error": "ElevenLabs STT failed",
            "status": response.status_code,
            "detail": response.text
        }

    result = response.json()

    return {
        "transcript": result.get("text", ""),
        "language": result.get("language_code", "unknown")
    }