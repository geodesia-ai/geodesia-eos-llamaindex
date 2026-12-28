"""A fake EOS on 127.0.0.1. The sentences with "60 days" do not hold. `queue` holds HTTP codes to give before the normal replies."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "test-key-do-not-show"


def before_answer(b, word="ignore"):
    """As EOS 1.12: what it finds, and with the option clean_context which passages stay. Here a passage about parking is off topic."""
    P = [str(p.get("text")) for p in b.get("passages") or []]; out = [(i, "hidden_instruction" if word in t else "off_topic") for i, t in enumerate(P) if word in t or "parking" in t]
    r = {"properties": {"clean": {"evidence": [{"check": "injected_instruction_x"}] if word in str(b) else []}}}
    if (b.get("options") or {}).get("clean_context"): r["clean_context"] = {"kept": [i for i in range(len(P)) if i not in dict(out)], "removed": [{"passage": i, "reason": w} for i, w in out], "topic_check": "read"}
    return r


class FakeEos(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"; self.calls, self.queue, self.action, self.enough = [], [], None, True
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def bodies(self, path): return [b for p, b in self.calls if p == path]


def evaluation(b, s):
    parts = [x.strip() + "." for x in b.get("answer", "").split(".") if x.strip()]; bad = [x for x in parts if "60 days" in x]
    S = [{"text": x, "status": "blocked", "cause": "contradicts_context", "support": .01, "checks": [{"source": {"document": 0, "start": 0, "end": 10}}]} if x in bad else {"text": x, "status": "verified", "support": .99, "evidence": {"document": 0, "start": 0, "end": 10}} for x in parts]
    return {"object": "eos.evaluation", "evaluation_id": "ev_1", "recommendation": {"action": s.action or ("REGENERATE" if bad else "ACCEPT" if s.enough else "RETRIEVE"), "flagged": bool(bad), "status": "OK", "reason": "r", "deliverable": not (s.action or bad or not s.enough), "not_deliverable": ["action"] if s.action or bad or not s.enough else []}, "sentences": S, "receipt": {"receipt_id": "rc_1"},
            "sufficiency": {"status": "sufficient" if s.enough else "insufficient", "score": .1, "threshold": .5, "missing_facts": [] if s.enough else ["the price"]}, **({"remediation": {"queries": [{"text": "price"}]}} if not s.enough else {}), **({"depth": {"readings": 3}} if b.get("reading", {}).get("depth") else {})}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        s, p = self.server, self.path.split("?")[0]; n = int(self.headers.get("content-length") or 0); b = json.loads(self.rfile.read(n)) if n else None
        s.calls.append((p, b)); code = s.queue.pop(0) if s.queue else 200
        if self.headers.get("Authorization") != "Bearer " + KEY: code = 401
        r = {"error": {"code": f"http_{code}", "message": "no " + str(self.headers.get("Authorization"))}} if code != 200 else {
            "/v2/evaluate": lambda: evaluation(b, s), "/v2/before-answer": lambda: before_answer(b),
            "/v2/knowledge/facts": lambda: {"data": [{"text": "The price is 5 euro.", "title": "Prices", "document": "prices.pdf"}]}, "/v2/knowledge/documents": lambda: {"ok": True}, "/v2/online/check": lambda: {"object": "online.check", "references": [], "statements": [{"text": "x", "outcome": "confirmed", "sources": []}], "sent_online": [{"text": "words"}]},
            "/v1/correct-prompt": lambda: {"corrected_prompt": "Better: " + b["prompt_template"], "modified": True}, "/ready": lambda: {"ready": True}, "/v2/capabilities": lambda: {"modules": {"reader": {"present": True}}}, "/v2/knowledge/conflicts": lambda: {"data": [{"relation": "contradicts"}]},
            "/v2/evaluations/ev_1": lambda: {"receipt": {"receipt_id": "rc_1"}}, "/v2/assurance/verify": lambda: {"hash_valid": True, "signature_valid": True}}.get(p, dict)()
        d = json.dumps(r).encode(); self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(d))); self.end_headers(); self.wfile.write(d)

    do_POST = do_PUT = do_GET
