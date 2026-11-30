import os, sys, tempfile
# Use isolated DB for tests BEFORE importing app
_tmp = tempfile.mkdtemp()
os.environ["CHATBOT_DB"] = os.path.join(_tmp, "test.db")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# db.DEFAULT_DB is read at import time from env in db.py, so patch after import too
import chatbot.db as dbmod
dbmod.DEFAULT_DB = os.environ["CHATBOT_DB"]
dbmod.init_db()

from fastapi.testclient import TestClient
from app import app
from chatbot.engine import ChatEngine

client = TestClient(app)

def test_health():
    r = client.get("/health"); assert r.status_code == 200; assert r.json()["status"] == "ok"

def test_intent_greeting():
    e = ChatEngine(); tag, conf = e.predict("hello there"); assert tag == "greeting" and conf > 0.2

def test_intent_pricing_and_refund():
    e = ChatEngine()
    assert e.predict("what is the price")[0] == "pricing"
    assert e.predict("I want a refund")[0] == "refund"
    assert e.predict("how long does shipping take")[0] == "shipping"

def test_chat_endpoint_and_logging():
    r = client.post("/chat", json={"message": "hello", "session_id": "s-log"})
    assert r.status_code == 200; assert r.json()["intent"] == "greeting"
    h = client.get("/history/s-log"); assert h.status_code == 200; assert len(h.json()["history"]) >= 1

def test_context_name_remembered():
    client.post("/chat", json={"message": "hi, my name is Alex", "session_id": "s-name"})
    r = client.post("/chat", json={"message": "bye", "session_id": "s-name"})
    assert "Alex" in r.json()["response"]

def test_followup_shipping():
    client.post("/chat", json={"message": "shipping options", "session_id": "s-follow"})
    r = client.post("/chat", json={"message": "and how long?", "session_id": "s-follow"})
    assert r.status_code == 200
    assert "business days" in r.json()["response"]

def test_stats():
    client.post("/chat", json={"message": "what are your opening hours", "session_id": "s-stats"})
    r = client.get("/stats"); assert r.status_code == 200; assert r.json()["total_interactions"] >= 1; assert "intents" in r.json()

def test_root_ui():
    r = client.get("/"); assert r.status_code == 200; assert "chatbot" in r.text.lower()
