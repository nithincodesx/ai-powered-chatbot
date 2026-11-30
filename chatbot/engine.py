"""
TF-IDF intent engine built from scratch with stdlib only (re, math, collections).
Optional: nltk for tokenization/stopwords if installed.
Optional: transformers sentiment hook if installed — degrades gracefully.
"""
import json, math, os, random, re
from collections import Counter, defaultdict

STOPWORDS = set("a an the is are was were be been i you he she it we they me my your our do does did can could will would should how what when where who why is it to of in on for and or with".split())

def _tokenize(text):
    text = text.lower()
    try:
        import nltk  # optional
        try:
            toks = nltk.word_tokenize(text)
        except Exception:
            toks = re.findall(r"[a-z0-9']+", text)
        try:
            sw = set(nltk.corpus.stopwords.words("english"))
        except Exception:
            sw = STOPWORDS
        return [t for t in toks if t.isalnum() and t not in sw]
    except Exception:
        return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS]

def sentiment_hook(text):
    """Optional transformers sentiment; returns None if unavailable."""
    try:
        from transformers import pipeline  # noqa
        # Not instantiated by default to avoid model downloads at runtime.
        return None
    except Exception:
        return None

class ChatEngine:
    def __init__(self, intents_path=None):
        if intents_path is None:
            intents_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "intents.json")
        with open(intents_path) as f:
            data = json.load(f)
        self.intents = data["intents"] if isinstance(data, dict) else data
        self.by_tag = {i["tag"]: i for i in self.intents}
        self.sessions = {}  # session_id -> {name, last_intent, history}
        self._build_tfidf()

    def _build_tfidf(self):
        docs, self.doc_tags = [], []
        for intent in self.intents:
            for pat in intent.get("patterns", []):
                docs.append(_tokenize(pat)); self.doc_tags.append(intent["tag"])
        self.N = len(docs)
        df = Counter()
        for d in docs:
            for t in set(d): df[t] += 1
        self.idf = {t: math.log((self.N+1)/(c+1))+1 for t, c in df.items()}
        self.doc_vecs = [self._vec(d) for d in docs]

    def _vec(self, tokens):
        tf = Counter(tokens); vec = {}
        for t, c in tf.items():
            if t in self.idf: vec[t] = (c/max(len(tokens),1)) * self.idf[t]
        norm = math.sqrt(sum(v*v for v in vec.values())) or 1.0
        return {t: v/norm for t, v in vec.items()}

    @staticmethod
    def _cosine(a, b):
        if not a or not b: return 0.0
        return sum(v * b.get(t, 0) for t, v in a.items())

    def predict(self, text):
        vec = self._vec(_tokenize(text))
        best_tag, best = None, 0.0
        scores = defaultdict(float)
        for dv, tag in zip(self.doc_vecs, self.doc_tags):
            s = self._cosine(vec, dv)
            if s > scores[tag]: scores[tag] = s
        if scores:
            best_tag = max(scores, key=scores.get); best = scores[best_tag]
        return best_tag, float(best)

    def _extract_name(self, text):
        m = re.search(r"(?:my name is|i am|i'm|this is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text, re.I)
        # re.I makes [A-Z] loose; take the captured words title-cased, filter stopwords
        if m:
            name = m.group(1).strip()
            # Avoid capturing generic words
            if name.lower() not in ("looking", "having", "interested", "trying"):
                return name.title()
        return None

    def respond(self, session_id, message):
        sess = self.sessions.setdefault(session_id, {"name": None, "last_intent": None, "history": []})
        name = self._extract_name(message)
        if name: sess["name"] = name

        low = message.lower().strip()
        # Follow-up handling
        followup_response = None
        if sess["last_intent"] and re.search(r"\b(how long|how much|and|what about)\b", low) and len(low.split()) <= 6:
            intent_obj = self.by_tag.get(sess["last_intent"], {})
            followups = intent_obj.get("followups", {})
            for key, val in followups.items():
                if key in low:
                    followup_response = val; break
            if followup_response is None and sess["last_intent"] == "shipping":
                if "long" in low: followup_response = self.by_tag["shipping"]["followups"]["how long"]
                elif "much" in low or "cost" in low: followup_response = self.by_tag["shipping"]["followups"]["how much"]

        if followup_response:
            tag, conf = sess["last_intent"], 0.85
            response = followup_response
        else:
            tag, conf = self.predict(message)
            if conf < 0.15 or tag is None:
                tag, conf = "fallback", max(conf, 0.0)
                response = "I'm not sure I understood that. I can help with pricing, shipping, refunds, order tracking, account, hours, payments, or technical support."
            else:
                intent_obj = self.by_tag[tag]
                response = random.choice(intent_obj.get("responses") or ["How can I help?"])
            if tag != "fallback":
                sess["last_intent"] = tag

        suffix = f" {sess['name']}" if sess.get("name") else ""
        if "{name_suffix}" in response:
            response = response.replace("{name_suffix}", suffix)
        sess["history"].append({"user": message, "bot": response, "intent": tag})
        return {"response": response, "intent": tag, "confidence": round(conf, 4), "sentiment": sentiment_hook(message), "session": {"name": sess["name"], "last_intent": sess["last_intent"]}}
