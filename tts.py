from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import httpx
import os

router = APIRouter()

ELEVENLABS_KEY = os.getenv("ELEVENLABS_API_KEY")
VOICE_ID = os.getenv(
    "ELEVENLABS_VOICE_ID",
    "21m00Tcm4TlvDq8ikWAM"  # Rachel default
)

@router.post("/synthesize")
async def synthesize(payload: dict):
    if not ELEVENLABS_KEY:
        return {"error": "ELEVENLABS_API_KEY not set in environment"}
    
    text = payload.get("text", "")
    if not text:
        return {"error": "No text provided"}

    text = text[:500]

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}/stream"

    headers = {
        "xi-api-key": ELEVENLABS_KEY,
        "Content-Type": "application/json"
    }

    body = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": True
        }
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, headers=headers, json=body)

            if response.status_code == 200:
                return StreamingResponse(
                    iter([response.content]),
                    media_type="audio/mpeg",
                    headers={
                        "Content-Disposition": "attachment; filename=speech.mp3"
                    }
                )
            else:
                return {
                    "error": "ElevenLabs TTS failed",
                    "status": response.status_code,
                    "detail": response.text
                }
    except Exception as e:
        return {
            "error": str(e),
            "fallback": "Use browser TTS"
        }

@router.get("/voices")
async def list_voices():
    async with httpx.AsyncClient() as client:
        response = await client.get(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": ELEVENLABS_KEY}
        )
        return response.json()