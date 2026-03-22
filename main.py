from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
import speech_to_text
import tts
import voice_query

app = FastAPI()

app.include_router(speech_to_text.router, prefix="/api")
app.include_router(tts.router, prefix="/api")
app.include_router(voice_query.router, prefix="/api")