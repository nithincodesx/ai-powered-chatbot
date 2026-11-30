# AI-Powered Chatbot

Intelligent customer-support / FAQ chatbot using NLP, built with **FastAPI + SQLite**.
**No API key needed** — it runs fully offline. Intent matching is a TF-IDF engine
implemented from scratch with only the Python standard library (`re`, `math`,
`collections`), so there are no heavy downloads or transformer models at runtime.

## Features
- 14 intents (12+ required): greeting, pricing, refund, shipping, order tracking,
  account, hours, human agent, goodbye, product info, technical support, payment,
  thanks, fallback
- Session context: remembers your name ("my name is Alex"), last intent, and
  follow-ups — e.g. ask about shipping, then *"and how long?"*
- SQLite logging of every interaction (session, message, intent, confidence,
  response, timestamp) with `/history` and `/stats` endpoints
- Simple web chat UI, optional NLTK tokenization (stdlib fallback), optional
  transformers sentiment hook (gracefully degrades if not installed)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
uvicorn app:app --reload --port 8000
# Open http://localhost:8000
# Docker: docker build -t ai-chatbot . && docker run -p 8000:8000 ai-chatbot
```

## API Examples
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"hi, my name is Alex","session_id":"demo"}'
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"how long does shipping take","session_id":"demo"}'
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"and how long?","session_id":"demo"}'
curl http://localhost:8000/history/demo
curl http://localhost:8000/stats
```

| Endpoint | Description |
|---|---|
| `GET /` | Web chat UI |
| `POST /chat` | `{message, session_id?}` → `{session_id, response, intent, confidence}` |
| `GET /history/{session_id}` | Logged interactions for a session |
| `GET /stats` | Totals, unique sessions, avg confidence, per-intent counts |
| `GET /health` | Health check |

## Architecture
```
app.py               FastAPI app + routes
chatbot/engine.py    TF-IDF intent engine (stdlib), context, name extraction, follow-ups
chatbot/db.py        SQLite init / log / history / stats
data/intents.json    Patterns + responses per intent (edit to teach it new FAQs)
static/              index.html + app.js + style.css (chat UI)
tests/test_chatbot.py  pytest suite (TestClient)
chatbot.db           Created at runtime (gitignored)
```
How TF-IDF works: every pattern in `intents.json` is tokenized, TF-IDF vectors are
built at startup, the user message is vectorized the same way, and cosine similarity
picks the best intent. Below 0.15 confidence it returns a helpful fallback.

## Tests
```bash
pytest -q
```

## Screenshots
<!-- TODO: add screenshots -->
_Screenshots placeholder — run the app, open http://localhost:8000, and drop images here._

## Tech
Python, FastAPI, SQLite, NLTK (optional), Transformers (optional hook only)
