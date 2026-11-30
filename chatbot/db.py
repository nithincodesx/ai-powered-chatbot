"""SQLite logging for chatbot interactions."""
import os, sqlite3, threading
from datetime import datetime, timezone

DEFAULT_DB = os.environ.get("CHATBOT_DB", os.path.join(os.path.dirname(os.path.dirname(__file__)), "chatbot.db"))
_local = threading.local()

def _conn(db_path=None):
    path = db_path or DEFAULT_DB
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path=None):
    conn = _conn(db_path)
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS interactions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_message TEXT NOT NULL,
            matched_intent TEXT,
            confidence REAL DEFAULT 0,
            response TEXT,
            timestamp TEXT NOT NULL
        )""")
        conn.commit()
    finally:
        conn.close()

def log_interaction(session_id, user_message, matched_intent, confidence, response, db_path=None):
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    conn = _conn(db_path)
    try:
        cur = conn.execute("INSERT INTO interactions(session_id,user_message,matched_intent,confidence,response,timestamp) VALUES(?,?,?,?,?,?)",
                           (session_id, user_message, matched_intent, float(confidence), response, ts))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()

def get_history(session_id, limit=100, db_path=None):
    init_db(db_path)
    conn = _conn(db_path)
    try:
        rows = conn.execute("SELECT * FROM interactions WHERE session_id=? ORDER BY id ASC LIMIT ?", (session_id, limit)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

def get_stats(db_path=None):
    init_db(db_path)
    conn = _conn(db_path)
    try:
        total = conn.execute("SELECT COUNT(*) c FROM interactions").fetchone()["c"]
        sessions = conn.execute("SELECT COUNT(DISTINCT session_id) c FROM interactions").fetchone()["c"]
        avg = conn.execute("SELECT AVG(confidence) a FROM interactions").fetchone()["a"] or 0
        rows = conn.execute("SELECT matched_intent, COUNT(*) c FROM interactions GROUP BY matched_intent ORDER BY c DESC").fetchall()
        return {"total_interactions": total, "unique_sessions": sessions, "average_confidence": round(float(avg),4), "intents": {r["matched_intent"]: r["c"] for r in rows}}
    finally:
        conn.close()
