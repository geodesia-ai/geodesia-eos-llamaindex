"""Geodesia EOS: the client shared by the Python integrations (copied into each repository, kept identical).

EOS alone judges. When EOS cannot be reached the outcome is NOT_VERIFIED, never "verified"; an action not known here counts as REVIEW."""
import base64
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone

import httpx

def text_of(x):
    if x is None: return ""
    if isinstance(x, str): return x
    t = getattr(x, "text", None)
    if isinstance(t, str): return t
    t = getattr(x, "data", None)
    return str(t.get("text") or "") if isinstance(t, dict) else str(x)


def day_of(x):
    m = re.match(r"\d{4}-\d{2}-\d{2}(?=$|[T ])", str(x or "").strip())
    try: return datetime.strptime(m[0], "%Y-%m-%d").date().isoformat() if m else ""
    except ValueError: return ""


def flat(x):
    """Data, DataFrame, Message, dict, text, or lists of them -> dicts with a text."""
    if x is None: return []
    if hasattr(x, "to_dict") and hasattr(x, "columns"): return [r for r in x.to_dict(orient="records")]
    if isinstance(x, (list, tuple)): return [r for y in x for r in flat(y)]
    if not isinstance(x, (str, dict)) and isinstance(getattr(x, "data", None), dict):
        d = dict(x.data); t = getattr(x, "text", None)
        if isinstance(t, str) and t.strip(): d["text"] = t
        x = d
    if isinstance(x, dict):
        for k in ("results", "result", "documents", "passages"):
            if isinstance(x.get(k), list): return flat(x[k])
        return [x]
    t = text_of(x).strip()
    if t[:1] in ("[", "{"):
        try: return flat(json.loads(t))
        except ValueError: pass
    return [{"text": t}] if t else []


def documents_of(x):
    """The passages in the form EOS reads, with title, source and dates when the retriever gives them; identical ones once."""
    out, seen = [], set()
    for d in flat(x):
        t = next((d[k] for k in ("text", "page_content", "content", "chunk") if isinstance(d.get(k), str) and d[k].strip()), "")
        if not t: continue
        e = d["source"] if isinstance(d.get("source"), dict) else {}                                      # a passage already in the form EOS reads
        m = {"source_id": e.get("id"), "version": e.get("version"), "published_at": e.get("published_at"), **(d["metadata"] if isinstance(d.get("metadata"), dict) else {}), **{k: v for k, v in d.items() if k != "metadata"}}
        m = {str(k).strip().lower().replace(" ", "_").replace("-", "_"): v for k, v in m.items() if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip()}
        first = lambda *K: next((str(m[k]).strip() for k in K if k in m), "")
        path = first("file_path", "source", "file_name", "filename", "url")
        name = first("title", "document_title", "document_name") or (path if "://" in path else re.split(r"[\\/]", path)[-1])
        r, s = {"text": t}, {}
        if name: r["title"] = name[:512]
        if first("label", "section", "heading"): r["label"] = first("label", "section", "heading")[:200]
        a, b = day_of(first("valid_from")), day_of(first("valid_to"))
        if not (a and b and a > b): r.update({k: v for k, v in (("valid_from", a), ("valid_to", b)) if v})
        i = first("source_id", "document_id") or path or name
        for k, v in (("id", i[:256]), ("version", first("version")[:128]), ("published_at", day_of(first("published_at", "date")))):
            if v: s[k] = v
        if s: r["source"] = s
        h = json.dumps(r, sort_keys=True)
        if h not in seen: seen.add(h); out.append(r)
    if len(out) > 64: raise ValueError("more than 64 passages: give EOS only the passages used for the answer")
    if sum(len(d["text"]) for d in out) > 1_500_000: raise ValueError("the passages exceed 1,500,000 characters")
    return out


def stays(row, r):
    """After ``check_context`` -> r: is this row of the retriever still in the context? Out only if EOS took its passage out."""
    return not r["removed"] or not (d := documents_of([row])) or any(x in r["documents"] for x in d)


def app_name(x, default="default"):
    a = str(x or "").strip().lower(); return a if re.fullmatch(r"[a-z0-9._-]{1,64}", a) else default


class Eos:
    """HTTP client. Never raises for the network or the service: returns (reply or None, error code, message, field)."""

    def __init__(self, url, key, seconds=100, client="python"):
        self.client = client
        u = text_of(url).strip().rstrip("/"); self.url = u if "://" in u or not u else "http://" + u
        self.key = str(key.get_secret_value() if hasattr(key, "get_secret_value") else key or "").strip(); self.end = time.monotonic() + max(5, min(600, int(seconds or 100)))

    def left(self): return self.end - time.monotonic()

    def call(self, method, path, body=None, params=None, limit=None):
        if not re.match(r"https?://[^/\s@]+(/[^\s?#]*)?$", self.url): return None, "invalid_url", "the EOS URL is missing or not valid: set EOS_URL or pass url", ""
        head, last = {"X-Request-Id": self.client + "-" + uuid.uuid4().hex, **({"Authorization": "Bearer " + self.key} if self.key else {})}, (None, "eos_timeout", "EOS did not reply in time", "")
        for n in range(6):
            s = min(self.left(), limit or 1e9)
            if s < 1: return last
            try: r = httpx.request(method, self.url + path, json=body, params=params, headers=head, timeout=httpx.Timeout(s, connect=min(8, s)), follow_redirects=False)
            except httpx.TimeoutException: return None, "eos_timeout", "EOS did not reply in time", ""
            except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as e: return None, "eos_unreachable", f"EOS cannot be reached ({type(e).__name__})", ""
            try: d = r.json()
            except ValueError: d = None
            if r.status_code == 200: return (d, "", "", "") if isinstance(d, dict) else (None, "eos_malformed", "EOS sent an unreadable reply", "")
            e = d.get("error") if isinstance(d, dict) else None; e = e if isinstance(e, dict) else {}
            msg = str(e.get("message") or f"EOS replied with code {r.status_code}")[:300]
            last = (None, str(e.get("code") or f"http_{r.status_code}")[:80], msg.replace(self.key, "***") if self.key else msg, str(e.get("param") or "")[:80])
            if r.status_code not in (429, 503): return last
            time.sleep(max(0, min(1 + n, self.left() - 1)))                      # EOS is full: wait for a seat
        return last

    def evaluate(self, body):
        """An option this EOS does not have is dropped and declared, never in silence. -> (evaluation or None, code, message, options dropped)"""
        body, off = dict(body), []
        if not body.get("documents"): return None, "no_documents", "No documents: without sources there is nothing to check against.", off
        while True:
            d, code, msg, field = self.call("POST", "/v2/evaluate", body)
            if d is not None:
                ok = d.get("object") == "eos.evaluation" and isinstance(d.get("recommendation"), dict) and isinstance(d["recommendation"].get("action"), str)
                return (d, "", "", off) if ok else (None, "eos_malformed", "the EOS evaluation does not have the expected shape", off)
            part, k = field.split(".")[0], None
            if part == "reading" and "reading" in body:
                k = next((x for x in ("depth", "question_scope") if x in body["reading"]), "reading")
                if k != "reading": body["reading"] = {a: b for a, b in body["reading"].items() if a != k}
                else: body.pop("reading")
            elif code in ("module_not_available", "store_disabled"):
                k = next((x for x in ("receipt", "knowledge") if x in body and (part or x) == x), None)
                if k: body.pop(k)
            if not k: return None, code, msg, off
            off.append("think_deeper" if k == "depth" else k)


RELEASE = "0.1.3"                                                             # of the plugins that carry this file


def newer_release(plugin, have=RELEASE):
    """The number of a newer release of the plugin, or "". Only "EOS status" asks: one request to the public page of the releases, with nothing about you in it. Offline it says nothing."""
    try: at = httpx.head(f"https://github.com/geodesia-ai/geodesia-eos-{plugin}/releases/latest", timeout=3, follow_redirects=False).headers.get("location", "")
    except Exception: return ""                                              # noqa: BLE001 - a notice never stops anything
    m, n = re.search(r"/releases/tag/v(\d+\.\d+\.\d+)$", at), lambda v: tuple(map(int, v.split(".")))
    return m[1] if m and n(m[1]) > n(have) else ""


def update_line(plugin, new): return f"\n\nVersion {new} of this plugin is available: https://github.com/geodesia-ai/geodesia-eos-{plugin}/releases/latest" if new else ""


def clean(x, n=600):
    """Text from outside, harmless inside Markdown."""
    return re.sub(r"([\\`*_\[\]<>|#~])", r"\\\1", " ".join(str(x or "").split())[:n])


def today(): return datetime.now(timezone.utc).date().isoformat()


def request_for(question, docs, answer, app, as_of, deeper=False, turn=0):
    b = {"question": question, "documents": docs, "as_of": day_of(as_of) or today(), "output": {"detail": "full", "evidence": True}, "round": turn, "max_rounds": 2, "knowledge": {"application": app, "mode": "private_stateful"}, "receipt": {"return": True, "store": True}}
    if answer.strip(): b["modules"] = {"queries": "off"}  # queries: when the passages are not enough EOS also writes new searches, which take longer than the judgement. check_context gives them, before the answer
    if answer.strip(): b["answer"] = answer; b["reading"] = {"named_source": "graph", "question_scope": "on", **({"depth": "deep"} if deeper else {})}     # question_scope: every accepted sentence is read again together with the question
    return b


def gaps_of(d):
    """What is missing and the searches EOS suggests."""
    dic, lst = lambda x: x if isinstance(x, dict) else {}, lambda x: x if isinstance(x, list) else []
    f, r = dic(d.get("sufficiency")), dic(d.get("remediation"))
    miss = [x for x in lst(f.get("missing_facts")) if isinstance(x, str)] or [str(x.get("text") or "") for x in map(dic, lst(f.get("requirements"))) if x.get("supported") is False]
    return [x for x in miss if x.strip()], [str(x["text"]) for x in map(dic, lst(r.get("queries"))) if str(x.get("text") or "").strip()]


ACTIONS = {"ACCEPT": "Answer supported by the sources", "FLAG": "Use with caution: EOS accepts it with a flag", "RETRIEVE": "Information is missing: search again", "REGENERATE": "Rewrite the answer: part of it does not hold", "VERIFY": "Verify before using it",
           "REVIEW": "A person needs to check this", "ABSTAIN": "Better not to answer from these sources", "NOT_VERIFIED": "Not verified: EOS gave no judgement", "OFF": "EOS is off: nobody checked this answer."}
REASONS = {"off_topic": "off topic", "duplicate": "repeated", "hidden_instruction": "hidden instructions"}
ICONS = {"ACCEPT": "✅", "REGENERATE": "⛔", "ABSTAIN": "⛔"}
MARKS = {"verified": "🟢", "blocked": "🔴", "unverified": "🟠"}
ONLINE = {"confirmed": "🟢 **Confirmed online**", "not_confirmed": "🟠 **Not confirmed online**", "no_sources": "⚪ **No pages found**", "not_read": "⚪ **Pages found, not read**", "search_failed": "⚪ **The search did not work**", "search_off": "⚪ **Web search is off**", "found": "🟢 **Reference found**",
          "details_differ": "🟠 **Reference found, but some details differ**", "retracted": "🔴 **Retracted article**", "doi_of_another_work": "🔴 **The DOI leads to another work**", "not_found": "🟠 **Reference not found**", "lookup_failed": "⚪ **Archives not reachable**", "not_sent": "🔒 **Not sent online: it has private data**"}


def cited(s, docs):
    """(words, title) of the source: the literal quote, or the place EOS points at."""
    e = s.get("evidence"); L = [x.get("source") for x in s.get("checks") or [] if isinstance(x, dict)] if s.get("status") == "blocked" else []
    for c in L + (e if isinstance(e, list) else [e]):
        if not isinstance(c, dict): continue
        i, a, b = c.get("document"), c.get("start"), c.get("end"); t = docs[i].get("title", "") if type(i) is int and 0 <= i < len(docs) else ""
        if isinstance(c.get("quote"), str) and c["quote"].strip(): return c["quote"], t
        if all(type(x) is int for x in (i, a, b)) and 0 <= i < len(docs) and 0 <= a < b <= len(docs[i]["text"]): return docs[i]["text"][a:b], t
    return "", ""


def note_of(s):
    """Why the second reading did not confirm the sentence, in EOS's words."""
    k = {"named_source_not_confirmed": "named_source", "named_article_not_confirmed": "named_source", "graph_not_confirmed": "named_source", "question_scope_not_confirmed": "question_scope", "source_order_not_confirmed": "source_order",
         "condition_count_not_confirmed": "conditions", "absence_not_proven": "text_check", "unit_not_in_source": "text_check", "value_of_another_cell": "table_check", "row_of_another_value": "limit_check", "row_not_unique": "limit_check", "another_version_differs": "version_check", "version_not_confirmed": "version_check", "another_value_fits_better": "value_check"}.get(s.get("cause")); x = s.get(k) if k else None
    if not isinstance(x, dict): return ""
    g = x.get("graph"); return str(x.get("message") or (g.get("message") if isinstance(g, dict) else "") or "The second reading did not confirm it.")


def said_of(s, k):
    """The message of EOS beside the sentence: "suggestion" (what the document gives instead) or "exception" (what the source adds)."""
    x = s.get(k); return str(x.get("message") or "") if isinstance(x, dict) else ""


def graph_of(s):
    """(outcome, sentence, title) of the second reading, on the whole document in the graph."""
    n = s.get("named_source"); g = n.get("graph") if isinstance(n, dict) else None; F = g.get("facts") if isinstance(g, dict) else None
    f = F[0] if isinstance(F, list) and F and isinstance(F[0], dict) else {}; o = g.get("outcome") if isinstance(g, dict) else ""
    return (o, str(f.get("fact") or ""), str(f.get("title") or "")) if o in ("confirmed", "not_confirmed") else ("", "", "")


def may_deliver(r, S):
    """(can the answer be given as verified, does this EOS not say it itself). Only the exact values of the contract count: a missing or odd one is a no. An EOS that says nothing about it is never taken for a yes: the report says so."""
    if r.get("action") != "ACCEPT" or r.get("flagged") is not False or r.get("status") != "OK": return False, False
    if "deliverable" in r or "not_deliverable" in r: return r.get("deliverable") is True and r.get("not_deliverable", []) == [], False
    return False, True


def view_of(d, code, msg, off, answer, docs=()):
    """What EOS said, copied: nothing is judged here. An action not known here counts as REVIEW."""
    if d is None: return {"action": "NOT_VERIFIED", "verified": False, "deliverable": False, "limited": False, "error": code, "message": msg, "sentences": [], "missing": [], "searches": [], "sufficiency": {}, "think_deeper": False, "options_off": off, "answer": answer, "safe_answer": "", "not_deliverable": [], "unanswered": [], "not_in_sources": [], "evaluation_id": "", "receipt_id": ""}
    r = d["recommendation"]; a = r["action"] if r["action"] in ("ACCEPT", "RETRIEVE", "REGENERATE", "VERIFY", "REVIEW", "ABSTAIN") else "REVIEW"
    S = [{"text": str(s.get("text") or ""), "status": s["status"] if s.get("status") in MARKS else "unverified", "cause": s.get("cause"), "support": s.get("support"), **dict(zip(("source", "source_title"), cited(s, docs))), "note": note_of(s), "suggestion": said_of(s, "suggestion"), "exception": said_of(s, "exception"), **dict(zip(("graph", "graph_text", "graph_title"), graph_of(s)))} for s in d.get("sentences") or [] if isinstance(s, dict)]
    e, m = d.get("receipt") if isinstance(d.get("receipt"), dict) else {}, d.get("remediation") if isinstance(d.get("remediation"), dict) else {}; x = m.get("safe_answer"); miss, find = gaps_of(d); f = d.get("sufficiency") if isinstance(d.get("sufficiency"), dict) else {}
    P = d.get("question_parts") if isinstance(d.get("question_parts"), dict) else {}; why = [w for w in r.get("not_deliverable") or [] if isinstance(w, str)]
    ok, old = may_deliver(r, S)
    return {"action": a, "verified": True, "deliverable": ok, "limited": old, "error": "", "message": str(r.get("reason") or ""), "sentences": S, "missing": miss, "searches": find, "sufficiency": {k: f.get(k) for k in ("status", "score", "threshold")}, "think_deeper": bool(d.get("depth")), "options_off": off, "answer": answer,
            "safe_answer": str(x.get("text") or "") if isinstance(x, dict) else "", "not_deliverable": why, "unanswered": [str(p.get("message") or p.get("text") or "") for p in P.get("parts") or [] if isinstance(p, dict) and p.get("state") == "unanswered"],
            "not_in_sources": [str(p.get("message") or f"The sources do not answer this part: «{p.get('text') or ''}».") for p in P.get("parts") or [] if isinstance(p, dict) and p.get("state") == "not_in_sources"], "evaluation_id": str(d.get("evaluation_id") or ""), "receipt_id": str(e.get("receipt_id") or "")}


def delivery(v):
    """The text for the person: the whole answer only when EOS accepts it without reserve. What the sources do not say is always written, even beside an accepted answer."""
    gap = "".join("\n\nℹ️ " + x for x in v.get("not_in_sources") or [])
    if v["deliverable"]: return v["answer"] + gap
    if v["limited"]: return f"⚠️ {OLD_EOS}\n\n" + v["answer"] + gap
    if v["action"] == "NOT_VERIFIED": return "⚠️ This answer was not verified: EOS gave no judgement.\n\n" + v["answer"]
    rest = "\n\nNot answered:" + "".join("\n- " + x for x in v["unanswered"]) if v["unanswered"] else ""; rest += gap
    if v["action"] == "ACCEPT" and v["not_deliverable"] and set(v["not_deliverable"]) <= {"question_part_unanswered", "exception_left_out"}:      # every sentence holds, but something is left out
        left = [s["exception"] for s in v["sentences"] if s["exception"]]
        return "⚠️ " + ("This answers only a part of the question." if v["unanswered"] else "This answer leaves out an exception.") + "\n\n" + v["answer"] + ("\n\nLeft out:" + "".join("\n- " + x for x in left) if left else "") + rest
    if v["safe_answer"].strip(): return "I report only what the sources support:\n\n" + v["safe_answer"] + rest
    return "I cannot give a verified answer with the available sources." + "".join("\n- " + x for x in v["missing"][:5]) + gap


def status_line(v):
    """The first line, as in the Dify plugin."""
    if v["action"] == "OFF": return "**Without EOS** · nobody checked this answer"
    if v["action"] == "NOT_VERIFIED": return "**With EOS** · not verified: EOS gave no judgement"
    return "**With EOS** · every sentence checked" + (". Think deeper: the same model read the sentences again in different ways." if v.get("think_deeper") else "")


def sentence_lines(s):
    t = clean(s["text"], 400); d = f" — {clean(s['source_title'], 120)}" if s["source_title"] else ""
    if s["status"] == "verified":
        ok = s["graph"] == "confirmed"; n = s["source_title"] or (s["graph_title"] if ok else "")
        return f"🟢 **Confirmed** — {t}" + (f"  \nFound in: {clean(n, 120)}" if n else "") + (" · checked again on the whole document" if ok else "") + (f"  \n⚠️ {clean(s['exception'], 400)}" if s["exception"] else "")
    hint = f"\n\n💡 {clean(s['suggestion'], 400)}" if s["suggestion"] else ""
    if s["status"] == "blocked":
        return f"🔴 **{ {'contradicts_context': 'Wrong', 'not_in_context': 'Not in the documents found'}.get(s['cause'], 'Stopped')}** — {t}" + (f"\n\n> The document says: «{clean(s['source'], 400)}»{d}" if s["source"] else "") + hint
    return f"🟠 **Not confirmed** — {t}" + (f"  \n{clean(s['note'], 400)}" if s["note"] else "") + (f"\n\n> The whole document says: «{clean(s['graph_text'], 400)}»" + (f" — {clean(s['graph_title'], 120)}" if s["graph_title"] else "") if s["note"] and s["graph_text"] else "") + hint


WHY_NOT = {"required_check_unavailable": "A check that your rules require could not run, so this answer cannot be delivered as verified.",
           "question_not_fully_checked": "The question asks for more things than EOS could check, so this answer cannot be delivered as verified.",
           "table_check_unavailable": "The tables of your documents could not be read for this check, so this answer cannot be delivered as verified."}
OLD_EOS = "This version of EOS does not say whether the answer can be given as verified. Check it, or update EOS."


def report(v):
    """The result for the person, in Markdown: same words, marks and order as the Dify plugin."""
    if v["action"] == "OFF": return status_line(v)
    k = "FLAG" if v["action"] == "ACCEPT" and not v["deliverable"] else v["action"]; r = [status_line(v), f"#### {ICONS.get(k, '⚠️')} {ACTIONS[k]}"]
    if v["error"]: r.append(clean(v["message"], 300) + f" (`{re.sub('[^a-z0-9_]', '', v['error'].lower())}`)")
    if v["verified"] and v["message"] == "not_localized": r.append("The answer does not hold as a whole, for example because it contradicts itself. EOS cannot tell which sentence is wrong.")
    if v["sentences"]: r += [f"**{sum(s['status'] == 'verified' for s in v['sentences'])} of {len(v['sentences'])} sentences confirmed by your documents**"] + [sentence_lines(s) for s in v["sentences"][:12]]
    if v.get("rewritten"): r.append("**What EOS corrected in the first draft**\n\n" + "\n".join(f"- 🔴 {clean(x)}" for x in v["rewritten"]))
    if v["unanswered"]: r.append("**The answer does not cover the whole question**\n\n" + "\n".join("- " + clean(x, 240) for x in v["unanswered"]))
    gaps = v.get("not_in_sources") or []
    if gaps: r.append("**Not in your documents**\n\n" + "\n".join("- " + clean(x, 400) for x in gaps))
    r += [t for k, t in WHY_NOT.items() if k in v["not_deliverable"]] + [OLD_EOS] * bool(v.get("limited"))
    f = v.get("sufficiency") or {}
    if f.get("status") in ("sufficient", "insufficient"):
        r.append(("🟠 **Enough information was found only for a part of the question**" if f["status"] == "sufficient" and gaps else "🟢 **Enough information was found to answer**" if f["status"] == "sufficient" else "🔴 **Not enough information was found to answer**") + (f"  \nrisk that something is missing: {f['score']:.2f}" + (f" (threshold {f['threshold']:.2f})" if isinstance(f.get("threshold"), (int, float)) else "") if isinstance(f.get("score"), (int, float)) else ""))
    if v["missing"]: r.append("**What is missing**\n\n" + "\n".join("- " + clean(x, 240) for x in v["missing"][:4]))
    if v["searches"] and not v["deliverable"]: r.append("**Suggested searches**\n\n" + "\n".join("- " + clean(x, 160) for x in v["searches"][:4]))
    o = v.get("online")
    if o:
        r.append("**Online check**")
        if o.get("error"): r.append("The online check did not finish (" + clean(o["error"], 200) + "). The check on your documents is not affected.")
        r += [f"{ONLINE.get(x['outcome'], '⚪ **No outcome**')} — {clean(x['text'], 300)}" + "".join(f"  \n[{clean(s['site'], 60)}](<{s['url']}>)" for s in x["sites"]) for x in o.get("items", [])]
        if o.get("silent"): r.append("A search engine did not answer (" + clean(", ".join(o["silent"]), 200) + "): fewer pages were read.")
        if o.get("sent"): r.append("**What was sent online**\n\n" + "\n".join("- " + clean(x, 300) for x in o["sent"]))
        r.append("*A second look on the web. It never changes the check on your documents; not found does not mean false.*")
    if v["options_off"]: r.append("*Not available in this EOS, so not used: " + clean(", ".join(v["options_off"]), 200) + ".*")
    if v["receipt_id"]: r.append("Signed receipt: `" + re.sub(r"[^A-Za-z0-9._:-]", "", v["receipt_id"]) + "`")
    return "\n\n".join(r)


def look_online(eos, question, answer):
    s = int(min(30, eos.left() - 6))
    if s < 5: return {"error": "no time left"}
    d, code, msg, _ = eos.call("POST", "/v2/online/check", {"question": question[:4000], "answer": answer[:40000], "max_seconds": s}, limit=s + 5)
    if d is None or d.get("object") != "online.check": return {"error": "this EOS has it switched off" if code in ("store_disabled", "http_404", "not_found", "online_off") else msg or "unreadable reply"}
    L = lambda k: [x for x in d.get(k) or [] if isinstance(x, dict)]; url = lambda u: u if isinstance(u, str) and re.match(r"https?://[^\s<>]+$", u) else ""
    items = [{"text": str(x.get("text") or ""), "outcome": str(x.get("outcome") or ""), "sites": [{"site": str(m.get("title") or m.get("archive") or "page"), "url": url(m.get("url"))} for m in [x.get("match")] if isinstance(m, dict) and url(m.get("url"))]} for x in L("references")]
    for x in L("statements"):
        P = [p for p in x.get("sources") or [] if isinstance(p, dict) and url(p.get("url"))]; P = [p for p in P if p.get("supports") is True] or P
        items.append({"text": str(x.get("text") or ""), "outcome": str(x.get("outcome") or ""), "sites": [{"site": str(p.get("site") or "page"), "url": url(p["url"])} for p in P[:3]]})
    return {"items": items, "sent": [str(x.get("text") or "") for x in L("sent_online")], "silent": [str(x) for x in d.get("search_silent") or []][:5]}

KNOWN = ("ACCEPT", "RETRIEVE", "REGENERATE", "VERIFY", "REVIEW", "ABSTAIN")


def rewrite_prompt(q, docs, a, bad):
    S = "\n\n".join(f"[{i}] {d.get('title', '')}\n{d['text']}" for i, d in enumerate(docs, 1))
    F = "\n".join(f"- {s['text']}" + (f" ({s['note']})" if s["note"] else f" (the source says: {s['source'][:400]})" if s["source"] else "") + (f" ({s['suggestion']})" if s["suggestion"] else "") for s in bad)
    return f"Answer the question using only the sources. Reply in the language of the question, with the answer only.\n\n<sources>\n{S[:200000]}\n</sources>\n\nQuestion: {q}\n\nPrevious answer:\n{a}\n\nThese sentences of the previous answer do not hold. Correct them or leave them out:\n{F}"


BAD_DATE = "the date is not valid: write it as YYYY-MM-DD."
def unthink(x):
    """The answer without the reasoning that some models write before it."""
    return re.sub(r"(?s)<think>.*?</think>", "", text_of(x)).strip()


MODES = ("on", "think_deeper", "off")


ORIGINALS = {".pdf": "pdf", ".html": "html", ".htm": "html", ".md": "markdown", ".markdown": "markdown"}
ORIGINAL_BYTES, WITH_ORIGINAL, ALONE = 11_000_000, 2000, 200                   # the largest file of one call; pieces in the call that carries the file; pieces in the others


def original_of(name, x):
    """A path or the bytes of a file -> ({kind, content}, "") as EOS wants it, or (None, why not)."""
    kind = ORIGINALS.get(os.path.splitext(str(name))[1].lower())
    if isinstance(x, (str, os.PathLike)):
        kind = kind or ORIGINALS.get(os.path.splitext(str(x))[1].lower())
        if not kind: return None, "only PDF, HTML and Markdown files are read"
        try:
            if os.path.getsize(x) > ORIGINAL_BYTES: return None, "the file is larger than 11 MB"
            with open(x, "rb") as f: x = f.read()
        except OSError as e: return None, f"the file cannot be read ({type(e).__name__})"
    x = bytes(x)
    if x[:5] == b"%PDF-": kind = "pdf"
    if not kind: return None, "only PDF, HTML and Markdown files are read"
    if len(x) > ORIGINAL_BYTES: return None, "the file is larger than 11 MB"
    if not x.strip(): return None, "the file is empty"
    return {"kind": kind, "content": base64.b64encode(x).decode() if kind == "pdf" else x.decode("utf-8", "replace")}, ""


def said_of_file(a):
    """What EOS read of a file, in words. What it could not read is said first."""
    n = lambda k: a[k] if isinstance(a.get(k), int) else len(a.get(k) or [])
    bad = [f"{n(k)} {w}" for k, w in (("unread_pages", "pages not read"), ("pages_with_unread_tables", "pages with a table not read"), ("unreadable_cells", "table cells not readable"), ("coarse_pages", "pages scanned below 140 dpi: check their numbers")) if n(k)]
    return "headings and tables read from the file" + (f", {n('scanned_pages')} pages are scans" if n("scanned_pages") else "") + (", " + ", ".join(bad) if bad else "") + "."


def file_name(x): return re.split(r"[\\/]", str(x))[-1]


def to_rewrite(v):
    """EOS stopped something that your model can write again."""
    return v["verified"] and (v["action"] == "REGENERATE" or any(s["status"] == "blocked" or s["note"] for s in v["sentences"] if s["status"] != "verified"))


class EosClient:
    """The functions of every Geodesia EOS plugin. url and api_key default to EOS_URL and EOS_API_KEY.
    rewrite = function prompt -> text (your model), used at most once, only when EOS stops something."""

    def __init__(self, url=None, api_key=None, application="default", timeout=100, mode="on", online_check=False, client="python"):
        if mode not in MODES: raise ValueError(f"mode must be one of {MODES}")
        self.url, self._key = url or os.environ.get("EOS_URL", ""), api_key or os.environ.get("EOS_API_KEY", "")
        self.application, self.timeout, self.mode, self.online_check, self.client = app_name(application), timeout, mode, bool(online_check), client

    def __repr__(self): return f"EosClient(url={self.url!r}, application={self.application!r}, mode={self.mode!r})"      # never the key

    def _eos(self): return Eos(self.url, self._key, self.timeout, self.client)

    def check_answer(self, question, answer, documents, as_of="", mode=None, online_check=None, rewrite=None):
        """-> dict: action, verified (EOS gave a judgement), deliverable, sentences, missing, searches, receipt_id, text (what to show), report (Markdown)."""
        mode, online = mode or self.mode, self.online_check if online_check is None else online_check; q, a = text_of(question).strip(), unthink(answer)
        if mode not in MODES: raise ValueError(f"mode must be one of {MODES}")
        if mode == "off": v = {**view_of(None, "", "", [], a), "action": "OFF"}
        elif not a: v = view_of(None, "answer_required", "There is no answer to check.", [], a)
        elif text_of(as_of).strip() and not day_of(as_of): v = view_of(None, "invalid_date", BAD_DATE, [], a)
        else:
            try: docs = documents_of(documents)
            except ValueError as e: v = view_of(None, "invalid_input", str(e), [], a)
            else: v = self._judge(q, docs, a, as_of, mode == "think_deeper", online, rewrite)
        v["text"] = v["answer"] if mode == "off" else delivery(v); v["report"] = report(v); return v

    def _judge(self, q, docs, a, as_of, deeper, online, rewrite):
        eos = self._eos(); v = view_of(*eos.evaluate(request_for(q, docs, a, self.application, as_of, deeper)), a, docs); bad = [s for s in v["sentences"] if s["status"] != "verified"]
        if rewrite and to_rewrite(v) and eos.left() > 25:
            try: b = unthink(rewrite(rewrite_prompt(q, docs, a, bad)))
            except Exception: b = ""                                             # noqa: BLE001 - the first answer keeps its judgement
            if b:
                w = view_of(*eos.evaluate(request_for(q, docs, b, self.application, as_of, deeper, 1)), b, docs)
                if w["verified"]: w["rewritten"] = [s["text"] for s in bad]; v = w
        if online: v["online"] = look_online(eos, q, v["answer"])
        return v

    @staticmethod
    def _clean(docs, c, r):
        """The passages EOS keeps. Without its word nothing is taken out."""
        n = len(docs); c = c if isinstance(c, dict) else {}; kept, out = c.get("kept"), c.get("removed")
        why = {x["passage"]: str(x.get("reason") or "") for x in out if isinstance(x, dict) and type(x.get("passage")) is int} if isinstance(out, list) else {}
        if not isinstance(kept, list) or not all(type(i) is int for i in kept) or sorted([*kept, *why]) != list(range(n)): return docs              # every passage must be in one of the two lists
        keep = set(kept)
        r["removed"] = [{"title": docs[i].get("title", ""), "text": docs[i]["text"], "reason": why.get(i, "")} for i in range(n) if i not in keep]
        r["context_cleaned"] = c.get("topic_check") in ("read", "read_in_part", "restored", "not_requested"); r["added_from_graph"] = sum(i in keep for i in range(n - r["added_from_graph"], n))
        return [d for i, d in enumerate(docs) if i in keep]

    def check_context(self, question, documents, as_of="", searches=True):
        """Before answering -> dict: enough, action, missing, searches, hidden_instructions, documents (the ones to give to the model: with the passages added from the graph, without the
        ones EOS took out), removed (title, text, reason: duplicate, hidden_instruction), text.
        searches=False: EOS does not write new searches. They are written when the passages are not enough, and take longer than all the rest."""
        q, eos, day = text_of(question).strip(), self._eos(), day_of(as_of) or today()
        r = {"enough": False, "action": "NOT_VERIFIED", "missing": [], "searches": [], "hidden_instructions": False, "instructions_checked": False, "error": "", "message": "", "added_from_graph": 0, "removed": [], "context_cleaned": False, "documents": []}
        if self.mode == "off":
            try: docs = documents_of(documents)
            except ValueError: docs = flat(documents)                            # too many to check, but nobody checks them
            r.update(action="OFF", documents=docs, text="EOS is off."); return r
        if text_of(as_of).strip() and not day_of(as_of): r.update(error="invalid_date", message=BAD_DATE, text=f"Not verified: {BAD_DATE}"); return r
        try: docs = documents_of(documents)
        except ValueError as e: r.update(error="invalid_input", message=str(e), text=f"Not verified: {e}"); return r
        d, code, msg, _ = eos.evaluate({**request_for(q, docs, "", self.application, day), **({} if searches else {"modules": {"queries": "off"}})})
        if d is None: r.update(error=code, message=msg)
        else:
            f = d.get("sufficiency") if isinstance(d.get("sufficiency"), dict) else {}; a = d["recommendation"]["action"]
            r.update(enough=f.get("status") == "sufficient", action=a if a in KNOWN else "REVIEW", **dict(zip(("missing", "searches"), gaps_of(d))))
        if d is not None and not r["enough"] and docs:
            ids = list(dict.fromkeys(x["source"]["id"] for x in docs if x.get("source", {}).get("id")))[:100]
            g, _, _, _ = eos.call("POST", "/v2/knowledge/facts", {"application": self.application, "statements": [s[:4000] for s in dict.fromkeys(r["missing"][:6] + r["searches"][:4] + [q]) if s.strip()], "question": q[:20000], "documents": ids, "as_of": day, "limit": 10}, limit=20)
            have = {" ".join(x["text"].split()) for x in docs}
            for x in (g or {}).get("data") or []:
                if isinstance(x, dict) and x.get("text") and " ".join(x["text"].split()) not in have and len(docs) < 64:
                    docs.append({"text": x["text"], "title": str(x.get("title") or ""), "source": {"id": str(x.get("document") or "graph")}}); r["added_from_graph"] += 1
        if docs:
            P = [{"text": x["text"], "id": i, **{k: x[k] for k in ("title", "label", "valid_from", "valid_to") if k in x}} for i, x in enumerate(docs)]
            body = {"question": q, "passages": P, "options": {"injection_scan": True, "check_versions": True, "max_seconds": 20, "as_of": day, "clean_context": True, "completion_queries": False, "engine_readings": False}}
            b, code, _, _ = eos.call("POST", "/v2/before-answer", body, limit=30)
            for x in (("engine_readings",), ("clean_context", "completion_queries")):                 # EOS before 1.15.5: slower, same outcome; before 1.12: nothing is taken out
                if code != "unknown_option": break
                for y in x: del body["options"][y]
                b, code, _, _ = eos.call("POST", "/v2/before-answer", body, limit=30)
            if b is not None and isinstance(b.get("properties"), dict):
                c = b["properties"].get("clean"); E = c.get("evidence") if isinstance(c, dict) else None
                r.update(instructions_checked=True, hidden_instructions=any(isinstance(x, dict) and str(x.get("check")).startswith("injected_instruction") for x in E or []))
                docs = self._clean(docs, b.get("clean_context"), r)
        r["documents"] = docs
        t = "The sources are enough to answer." if r["enough"] else f"Not verified: {r['message']}" if r["error"] else "Information is missing."
        n = len(r["removed"]); t += f"\n{n} passage{'s' * (n > 1)} taken out of the context: {', '.join(REASONS.get(x, x) for x in dict.fromkeys(y['reason'] for y in r['removed']))}." if n else ""
        r["text"] = t + "".join("\n- " + x for x in r["missing"][:6]) + ("\nHidden instructions were found in the documents." if r["hidden_instructions"] else "" if r["instructions_checked"] else "\nThe search for hidden instructions did not run.")
        return r

    def load_documents(self, documents, originals=None):
        """All the pieces of each document, in reading order, with file name or title -> the EOS knowledge graph. The time limit counts for each document.
        originals: {file name, title or id of the document: path or bytes}, PDF, HTML or Markdown. EOS (1.14+) reads headings, pages and tables from the file and does not keep it.
        A file that cannot be used never stops the loading: the pieces go alone and without_original says why."""
        D, n, error, whole = {}, 0, "", True                                      # whole: the old text of a document stays until its last piece is in (EOS before that has no `complete`)
        for row in flat(documents):
            try: P = documents_of([row])
            except ValueError as e: error = str(e); break
            for d in P:
                i = d.get("source", {}).get("id") or "text-" + hashlib.sha256(d["text"].encode()).hexdigest()[:16]
                D.setdefault(i, {"title": d.get("title") or i, "passages": []})["passages"].append(d["text"])
        files, about, without = {}, {}, {}
        for name, x in (originals or {}).items():
            mine = [i for i, d in D.items() if name in (i, d["title"])] or [i for i, d in D.items() if file_name(name) in (file_name(i), file_name(d["title"]))]
            if len(mine) == 1: files[mine[0]] = (name, x)
            else: without[str(name)] = "no document has this name" if not mine else "more than one document has this name"
        for i, d in D.items():
            if error: break
            eos = self._eos(); put = lambda piece: eos.call("PUT", "/v2/knowledge/documents", {"application": self.application, "documents": [piece]})
            o, why = original_of(*files[i]) if i in files else (None, ""); k = 0
            if why: without[i] = why
            while k < len(d["passages"]):
                step = WITH_ORIGINAL if o else ALONE
                piece = {"id": i, "title": d["title"], "passages": d["passages"][k:k + step], "append": k > 0, **({"complete": False} if whole and k + step < len(d["passages"]) else {}), **({"original": o} if o else {})}
                r, code, msg, field = put(piece)
                if r is None and o and code not in ("eos_unreachable", "invalid_url", "unauthorized", "invalid_api_key", "scope_not_allowed"):
                    without[i] = "EOS before 1.14 does not read files" if code == "unknown_field" and field.endswith("original") else msg; o = None; continue      # again, the pieces alone
                if code == "unknown_field" and piece.pop("complete", None) is False: whole = False; r, _, msg, _ = put(piece)
                if r is None: error = msg; break
                if o: about[i] = (r.get("structures") or {}).get(i) or {}; o = None
                k += step
            if error: break
            n += 1
        text = f"{n} of {len(D)} documents in the graph \"{self.application}\"." + (f" Stopped: {error}" if error else "") + "".join(f"\n- {i}: " + said_of_file(a) for i, a in about.items()) + "".join(f"\n- {i}: file not used, {w}." for i, w in without.items())
        return {"text": text, "documents": n, "found": len(D), "complete": bool(D) and not error, "error": error, "application": self.application, "structures": about, "without_original": without}

    def correct_prompt(self, prompt_template, documents, answer):
        """prompt_template has [[CONTEXT]] (or {{CONTEXT}}) exactly once -> dict: text (the documents already in place), modified, verified, error, message."""
        m, d, code, msg, docs = re.sub(r"\{\{\s*CONTEXT\s*\}\}|\[\[\s*CONTEXT\s*\]\]", "{{CONTEXT}}", text_of(prompt_template)), None, "", "", []
        try: docs = documents_of(documents)
        except ValueError as e: code, msg = "invalid_input", str(e)
        if m.count("{{CONTEXT}}") != 1: code, msg = "invalid_template", "The prompt must contain [[CONTEXT]] exactly once."
        elif not docs: code, msg = code or "no_documents", msg or "No documents."
        else: d, code, msg, _ = self._eos().call("POST", "/v1/correct-prompt", {"prompt_template": m, "context": [{k: x[k] for k in ("text", "title", "label") if k in x} for x in docs], "answer": text_of(answer)})
        if d is not None and not isinstance(d.get("corrected_prompt"), str): d, code, msg = None, "eos_malformed", "EOS sent no corrected prompt"
        return {"text": (d["corrected_prompt"] if d else m).replace("{{CONTEXT}}", "[[CONTEXT]]"), "modified": bool(d and d.get("modified") is True), "verified": d is not None, "error": code, "message": msg}

    def status(self):
        eos = self._eos(); p, code, msg, _ = eos.call("GET", "/ready", limit=10); c = (eos.call("GET", "/v2/capabilities", limit=20)[0] if p else None) or {}
        M = c.get("modules") if isinstance(c.get("modules"), dict) else {}; on = sorted(k for k, m in M.items() if isinstance(m, dict) and m.get("present") and m.get("default") != "off")
        new = newer_release(self.client)
        return {"text": ("EOS is ready. Modules: " + ", ".join(on) if p else "EOS is not available: " + msg) + update_line(self.client, new), "ready": p is not None, "modules": on, "error": code, "update": new}

    def memory(self, what="conflicts"):
        """what: conflicts, proposals, history, to_review."""
        P = {"conflicts": "conflicts", "proposals": "proposals", "history": "commits", "to_review": "debt"}
        if what not in P: raise ValueError(f"what must be one of {tuple(P)}")
        d, code, msg, _ = self._eos().call("GET", "/v2/knowledge/" + P[what], params={"application": self.application}, limit=30)
        L = [x for x in ((d or {}).get("reviews" if what == "to_review" else "data") or []) if isinstance(x, dict)]
        line = lambda x: " · ".join(str(x[k]) for k in ("relation", "operation", "kind", "reason", "status", "created_at") if x.get(k)) + "".join(f"\n  {n.upper()}: \"{str(x[n].get('quote') or '')[:200]}\"" for n in ("a", "b") if isinstance(x.get(n), dict))
        return {"text": "\n".join("- " + line(x) for x in L[:20]) or ("Not available: " + msg if d is None else "Nothing to show."), "count": len(L), "items": L[:50], "error": code}

    def receipt(self, evaluation_id):
        """The signed receipt of an evaluation. Valid = the record has not changed, not that it is true."""
        i, eos = text_of(evaluation_id).strip(), self._eos()
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", i): return {"text": "The evaluation ID is required.", "intact": False, "valid_signature": False, "receipt": None, "error": "evaluation_required"}
        d, code, msg, _ = eos.call("GET", "/v2/evaluations/" + i, limit=30); x = d.get("receipt") if d else None; ok = isinstance(x, dict)
        k = (eos.call("POST", "/v2/assurance/verify", x, limit=30)[0] if ok else None) or {}; h, s = k.get("hash_valid") is True, k.get("signature_valid") is True
        return {"text": f"Receipt {x.get('receipt_id')}: intact {'yes' if h else 'no'}, valid signature {'yes' if s else 'no'}. It proves that the record has not changed, not that it is true." if ok else "No receipt: " + (msg or "not stored"), "intact": h, "valid_signature": s, "receipt": x if ok else None, "error": code}
