import os, uuid
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from chatbot.engine import ChatEngine
from chatbot import db

BASE = os.path.dirname(__file__)
app = FastAPI(title="AI-Powered Chatbot", version="1.0.0")
engine = ChatEngine()
db.init_db()

# Use a test DB if env set (tests set CHATBOT_DB before import via monkeypatching db.DEFAULT_DB is not needed;
# db functions read DEFAULT_DB at call time through default arg evaluation in db.py functions using param)
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-powered-chatbot", "intents": len(engine.intents)}

@app.post("/chat")
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    result = engine.respond(session_id, req.message)
    db.log_interaction(session_id, req.message, result["intent"], result["confidence"], result["response"])
    return {"session_id": session_id, **result}

@app.get("/history/{session_id}")
def history(session_id: str):
    return {"session_id": session_id, "history": db.get_history(session_id)}

@app.get("/stats")
def stats():
    return db.get_stats()

@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))

if os.path.isdir(os.path.join(BASE, "static")):
    app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
