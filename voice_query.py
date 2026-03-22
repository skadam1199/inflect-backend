from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse
import httpx
import os
from agent_router import ask_agent

router = APIRouter()

ELEVENLABS_KEY = os.getenv("ELEVENLABS_API_KEY")
VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

@router.post("/voice-query")
async def voice_query(audio: UploadFile = File(...)):
    # Step 1: Transcribe audio → text
    audio_bytes = await audio.read()

    async with httpx.AsyncClient(timeout=30.0) as client:
        stt_response = await client.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": ELEVENLABS_KEY},
            files={"file": (audio.filename, audio_bytes, audio.content_type)},
            data={"model_id": "scribe_v1"}
        )

    if stt_response.status_code != 200:
        return {"error": "STT failed", "detail": stt_response.text}

    transcript = stt_response.json().get("text", "")

    # Step 2: Send transcript to agent
    agent_text = await ask_agent(transcript)

    # Step 3: Convert agent reply to speech
    async with httpx.AsyncClient(timeout=30.0) as client:
        tts_response = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}/stream",
            headers={
                "xi-api-key": ELEVENLABS_KEY,
                "Content-Type": "application/json"
            },
            json={
                "text": agent_text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                    "style": 0.0,
                    "use_speaker_boost": True
                }
            }
        )

    if tts_response.status_code != 200:
        return {"error": "TTS failed", "detail": tts_response.text}

    # Return transcript + text + audio all together
    # We stream audio back but include transcript in headers
    return StreamingResponse(
        iter([tts_response.content]),
        media_type="audio/mpeg",
        headers={
            "X-Transcript": transcript,
            "X-Agent-Response": agent_text,
            "Content-Disposition": "attachment; filename=reply.mp3"
        }
    )