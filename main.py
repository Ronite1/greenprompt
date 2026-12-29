import os
import re
import time
import sqlite3
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from litellm import completion
from features import extra_features, pick_level

load_dotenv()
app = FastAPI(title="GreenPrompt")

# --- Database setup ---
db = sqlite3.connect("greenprompt.db", check_same_thread=False)
db.execute("""
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT,
    prompt TEXT,
    answer TEXT,
    route TEXT,
    difficulty TEXT,
    model TEXT,
    thinking TEXT,
    escalated INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    energy_wh REAL,
    co2_g REAL,
    seconds REAL
)
""")
db.commit()

MODELS = {
    "small": "openai/gpt-oss-20b",
    "big": "openai/gpt-oss-120b",
}

# Groq prices in US dollars per 1 million tokens (pricing page, Dec 2026)
PRICES = {
    "openai/gpt-oss-20b":  {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
}

# Active parameters in billions (mixture-of-experts: only these work per token)
ACTIVE_PARAMS = {
    "openai/gpt-oss-20b": 3.6,
    "openai/gpt-oss-120b": 5.1,
}

# --- Carbon estimation settings (EcoLogits-style method) ---
KWH_PER_TOKEN_PER_BILLION = 1.17e-6   # energy per output token per billion active params
KWH_PER_REQUEST = 4.05e-5             # small fixed energy for every request
PUE = 1.2                              # data centre overhead (cooling etc.)
GRID_G_PER_KWH = 475                   # grams of CO2 per kWh (world average, change if needed)

# --- Smart Green Routing rules ---
HARD_WORDS = ["prove", "analyze", "analyse", "debug", "compare", "derive", "evaluate",
              "optimize", "optimise", "in depth", "detailed", "critically", "justify"]
WRITING_WORDS = ["essay", "article", "report", "story", "letter", "write", "draft"]
LOGIC_WORDS = ["solve", "calculate", "calculation", "compute", "prove", "debug", "derive",
               "how many", "how much", "percentage", "equation", "algorithm", "puzzle",
               "error", "find the", "step by step", "probability"]
SHORT_WORDS = ["briefly", "in one line", "one line", "short", "quick", "quickly",
               "one word", "in a sentence"]
CODE_SIGNS = ["def ", "class ", "import ", "select ", "{", "}", "();", "print(", "for (", "while ("]
MATH_PATTERN = r"\d+\s*[\+\-\*/%\^=]\s*\d+|\d+\s*%"
LONG_WRITING_PATTERN = r"\b\d{3,}\s*-?\s*words?\b"   # e.g. "500-word", "1000 words"

# --- Guideline rules (same as build_dataset.py) ---
STRONG_HARD_PHRASES = [
    "compare and contrast", "in depth", "in-depth", "in great detail", "implications",
    "for and against", "both sides", "ethical", "morally", "critically",
    "comprehensive", "analyse the", "analyze the",
]
MEDIUM_PHRASES = [
    "why", "explain", "describe", "tips", "ways to", "how to", "how does", "how do",
    "significance", "difference between", "steps", "advice", "guide", "pros and cons",
    "ideas for",
]
SHORT_EXCEPTIONS = [
    "short", "brief", "simple terms", "few sentences", "in a few", "50 words",
    "100 words", "one line", "5th grade", "as if i was 5", "eli5",
]
WRITING_TASKS = ["essay", "story", "letter", "poem", "paragraph", "email",
                 "article", "report", "speech", "summary"]
ML_CONFIDENT = 60          # % confidence the ML needs to jump TWO levels (easy -> hard)
CAUTIOUS_THRESHOLD = 0.5   # ML says "easy" only if it is at least 50% sure (v3 model)

# Which model and thinking level for each (difficulty, kind)
ROUTE_TABLE = {
    ("easy",   "theoretical"): ("small", "low"),
    ("medium", "theoretical"): ("small", "low"),
    ("hard",   "theoretical"): ("big",   "medium"),
    ("easy",   "logical"):     ("small", "low"),
    ("medium", "logical"):     ("small", "medium"),
    ("hard",   "logical"):     ("big",   "high"),
}
LEVELS = {"easy": 0, "medium": 1, "hard": 2}

# If a medium question fails the quality check, use these on the big model
ESCALATION_THINKING = {"theoretical": "low", "logical": "high"}

# Phrases that suggest a weak or failed answer
WEAK_ANSWER_PHRASES = ["i don't know", "i do not know", "i'm not sure", "i am not sure",
                       "i cannot", "i can't help", "unable to answer", "not enough information"]

# --- Load the ML classifier once, at startup (v3 first, then v2, else rules only) ---
ML_MODEL = None
EMBEDDER = None
MODEL_FILE = next((f for f in ["router_model_v3.joblib", "router_model.joblib"] if os.path.exists(f)), None)
if MODEL_FILE:
    try:
        import joblib
        from sentence_transformers import SentenceTransformer
        ML_MODEL = joblib.load(MODEL_FILE)
        EMBEDDER = SentenceTransformer(ML_MODEL["embed_model"])
        print(f"✅ ML router loaded ({MODEL_FILE})")
    except Exception as e:
        print(f"⚠️ Could not load ML router, using rules only: {e}")
else:
    print("⚠️ No router model found, using rules only")

def find_words(text, words):
    """Return the words/phrases that appear as whole words in the text."""
    return [w for w in words if re.search(r"\b" + re.escape(w) + r"\b", text)]

def route_prompt(prompt):
    """RULES router: keyword-based difficulty and kind."""
    text = prompt.lower()
    score = 0
    reasons = []

    words = len(prompt.split())
    if words > 60:
        score += 2
        reasons.append(f"long question ({words} words)")

    hard_found = find_words(text, HARD_WORDS)
    if hard_found:
        score += min(len(hard_found) * 2, 4)
        reasons.append("hard words: " + ", ".join(hard_found))

    writing_found = find_words(text, WRITING_WORDS)
    if writing_found:
        score += min(len(writing_found), 2)
        reasons.append("writing task: " + ", ".join(writing_found))

    if re.search(LONG_WRITING_PATTERN, text):
        score += 2
        reasons.append("long writing requested")

    has_code = any(sign in text for sign in CODE_SIGNS)
    if has_code:
        score += 3
        reasons.append("contains code")

    has_math = re.search(MATH_PATTERN, text) is not None
    if has_math:
        score += 1
        reasons.append("contains maths")

    logic_found = find_words(text, LOGIC_WORDS)
    if logic_found:
        score += min(len(logic_found), 2)
        reasons.append("logic words: " + ", ".join(logic_found))

    if prompt.count("?") >= 3:
        score += 1
        reasons.append("many questions")

    short_found = find_words(text, SHORT_WORDS)
    if short_found:
        score -= 2
        reasons.append("short answer requested: " + ", ".join(short_found))

    score = max(score, 0)

    if score <= 1:
        difficulty = "easy"
    elif score <= 3:
        difficulty = "medium"
    else:
        difficulty = "hard"

    is_logical = has_code or has_math or bool(logic_found)
    kind = "logical" if is_logical else "theoretical"
    size, thinking = ROUTE_TABLE[(difficulty, kind)]

    if not reasons:
        reasons.append("no keywords found")

    return {
        "route": f"{difficulty} + {kind}",
        "difficulty": difficulty,
        "kind": kind,
        "size": size,
        "thinking": thinking,
        "score": score,
        "short_requested": bool(short_found),
        "reason": "; ".join(reasons),
    }

def ml_predict(prompt):
    """ML router: meaning-based difficulty and kind, with confidence."""
    X = EMBEDDER.encode([prompt])
    uses_features = ML_MODEL.get("uses_features", False)
    if uses_features:
        X = np.hstack([X, np.array([extra_features(prompt)])])

    d_probs = ML_MODEL["difficulty"].predict_proba(X)[0]
    k_probs = ML_MODEL["kind"].predict_proba(X)[0]
    d_classes = list(ML_MODEL["difficulty"].classes_)
    k_classes = ML_MODEL["kind"].classes_

    if uses_features:
        difficulty = pick_level(d_classes, d_probs, CAUTIOUS_THRESHOLD)   # cautious decision
    else:
        difficulty = d_classes[d_probs.argmax()]                          # most likely
    d_conf = float(d_probs[d_classes.index(difficulty)])

    return {
        "difficulty": difficulty,
        "difficulty_confidence": round(d_conf * 100, 1),
        "kind": k_classes[k_probs.argmax()],
        "kind_confidence": round(float(k_probs.max()) * 100, 1),
    }

def asks_short(text):
    return any(s in text for s in SHORT_EXCEPTIONS)

def wants_hard(text):
    """Guideline tie-breaker: explicit hard words win, unless the user asks for short."""
    if asks_short(text):
        return False
    if any(h in text for h in STRONG_HARD_PHRASES):
        return True
    return "essay" in text and "write" in text and not text.startswith("how")

def wants_medium(text):
    """Guideline: why / explain / tips / ways to ... need at least a paragraph."""
    if asks_short(text):
        return False
    return bool(find_words(text, MEDIUM_PHRASES))

def hybrid_route(prompt):
    """HYBRID router: ask rules and ML, then resolve conflicts."""
    rules = route_prompt(prompt)

    if ML_MODEL is None:
        rules["decided_by"] = "rules only (ML not loaded)"
        rules["rules_opinion"] = rules["route"]
        rules["ml_opinion"] = None
        return rules

    ml = ml_predict(prompt)
    text = " ".join(prompt.lower().split())
    notes = []

    # Rule 1: kind -> logical wins
    kind = "logical" if (rules["kind"] == "logical" or ml["kind"] == "logical") else "theoretical"
    if rules["kind"] != ml["kind"]:
        notes.append("kind: logical wins")

    # Rule 2: difficulty -> higher wins, but ML may only jump TWO levels if confident
    ml_lvl, rules_lvl = LEVELS[ml["difficulty"]], LEVELS[rules["difficulty"]]
    if ml_lvl > rules_lvl:
        if ml_lvl - rules_lvl == 1 or ml["difficulty_confidence"] >= ML_CONFIDENT:
            difficulty = ml["difficulty"]
            notes.append("difficulty: ML higher, ML wins")
        else:
            difficulty = "medium"
            notes.append("difficulty: ML unsure, moved up one level only")
    elif rules_lvl > ml_lvl:
        difficulty = rules["difficulty"]
        notes.append("difficulty: rules higher, rules win")
    else:
        difficulty = rules["difficulty"]

    # Rule 3a: guideline -> why/explain/tips/... need at least medium (theoretical only)
    if kind == "theoretical" and difficulty == "easy" and wants_medium(text):
        difficulty = "medium"
        notes.append("guideline: explanation words, raised to medium")

    # Rule 3b: guideline -> explicit hard words win (theoretical only)
    if kind == "theoretical" and difficulty != "hard" and wants_hard(text):
        difficulty = "hard"
        notes.append("guideline: explicit hard words, forced hard")

    # Rule 4: short request -> easy for questions, medium for writing tasks
    if rules["short_requested"]:
        if find_words(text, WRITING_TASKS):
            if difficulty != "medium":
                difficulty = "medium"
                notes.append("short writing task, set to medium")
        elif difficulty != "easy":
            difficulty = "easy"
            notes.append("short answer requested, forced easy")

    if not notes:
        notes.append("rules and ML agree")

    size, thinking = ROUTE_TABLE[(difficulty, kind)]
    return {
        "route": f"{difficulty} + {kind}",
        "difficulty": difficulty,
        "kind": kind,
        "size": size,
        "thinking": thinking,
        "score": rules["score"],
        "rules_opinion": rules["route"],
        "ml_opinion": f"{ml['difficulty']} ({ml['difficulty_confidence']}%) + {ml['kind']} ({ml['kind_confidence']}%)",
        "decided_by": "; ".join(notes),
        "reason": rules["reason"],
    }

def calculate_cost(model, input_tokens, output_tokens):
    p = PRICES[model]
    return (input_tokens / 1_000_000) * p["input"] + (output_tokens / 1_000_000) * p["output"]

def estimate_energy_co2(model, output_tokens):
    kwh = (output_tokens * KWH_PER_TOKEN_PER_BILLION * ACTIVE_PARAMS[model] + KWH_PER_REQUEST) * PUE
    energy_wh = kwh * 1000
    co2_g = kwh * GRID_G_PER_KWH
    return energy_wh, co2_g

def call_model(model, messages, thinking):
    """Call one model once and return the answer plus its tokens, cost, energy and CO2."""
    start = time.time()
    response = completion(model="groq/" + model, messages=messages, reasoning_effort=thinking)
    seconds = time.time() - start
    inp = response.usage.prompt_tokens
    out = response.usage.completion_tokens
    cost = calculate_cost(model, inp, out)
    energy, co2 = estimate_energy_co2(model, out)
    return {
        "model": model,
        "thinking": thinking,
        "answer": response.choices[0].message.content or "",
        "finish_reason": response.choices[0].finish_reason,
        "input_tokens": inp,
        "output_tokens": out,
        "cost_usd": cost,
        "energy_wh": energy,
        "co2_g": co2,
        "seconds": seconds,
    }

def quality_check(prompt, result):
    """Return (passed, method, reason, judge_call). judge_call is None if the judge wasn't used."""
    answer = result["answer"].strip()
    lower = answer.lower()

    if not answer:
        return False, "rules", "empty answer", None
    if result["finish_reason"] == "length":
        return False, "rules", "answer was cut off", None
    weak = [p for p in WEAK_ANSWER_PHRASES if p in lower]
    if weak:
        return False, "rules", "weak answer phrase: " + weak[0], None

    judge_messages = [{
        "role": "user",
        "content": (
            "You are a strict grader. Does the ANSWER fully and correctly answer the QUESTION?\n"
            f"QUESTION: {prompt}\n"
            f"ANSWER: {answer}\n"
            "Reply with only one word: PASS or FAIL."
        )
    }]
    judge = call_model(MODELS["small"], judge_messages, "low")
    verdict = judge["answer"].strip().upper()
    if "FAIL" in verdict:
        return False, "judge", "judge said FAIL", judge
    return True, "judge", "judge said PASS" if "PASS" in verdict else "judge unclear, kept small answer", judge

BASELINE_MODEL = MODELS["big"]   # we compare every answer against the largest model

def calculate_savings(input_tokens, output_tokens, cost_usd, energy_wh, co2_g):
    big_cost = calculate_cost(BASELINE_MODEL, input_tokens, output_tokens)
    big_energy, big_co2 = estimate_energy_co2(BASELINE_MODEL, output_tokens)
    saved_cost = big_cost - cost_usd
    saved_co2 = big_co2 - co2_g
    return {
        "compared_with": BASELINE_MODEL,
        "cost_saved_usd": round(saved_cost, 8),
        "energy_saved_wh": round(big_energy - energy_wh, 4),
        "co2_saved_g": round(saved_co2, 4),
        "cost_saved_percent": round(saved_cost / big_cost * 100, 1) if big_cost else 0,
        "co2_saved_percent": round(saved_co2 / big_co2 * 100, 1) if big_co2 else 0,
    }

class Question(BaseModel):
    prompt: str
    size: str = "auto"              # "auto" lets GreenPrompt decide; "small" or "big" forces a model
    force_escalation: bool = False  # testing only: pretend the quality check failed

@app.post("/ask")
def ask(q: Question):
    if q.size in ("small", "big"):
        routing = {"route": f"manual {q.size}", "difficulty": "manual", "kind": "manual",
                   "size": q.size, "thinking": "medium", "score": None,
                   "rules_opinion": None, "ml_opinion": None,
                   "decided_by": "chosen by user", "reason": "chosen by user"}
    else:
        routing = hybrid_route(q.prompt)

    messages = [{"role": "user", "content": q.prompt}]
    calls = []

    # 1. First answer, from the routed model
    first = call_model(MODELS[routing["size"]], messages, routing["thinking"])
    calls.append(first)
    final = first
    escalated = 0
    quality = {"checked": False, "passed": None, "method": None, "reason": "only medium questions are checked"}

    # 2. Quality check and escalation, for medium questions only
    if routing["difficulty"] == "medium":
        if q.force_escalation:
            passed, method, reason, judge = False, "forced", "forced for testing", None
        else:
            passed, method, reason, judge = quality_check(q.prompt, first)
        if judge:
            calls.append(judge)
        quality = {"checked": True, "passed": passed, "method": method, "reason": reason}

        if not passed:
            big_thinking = ESCALATION_THINKING[routing["kind"]]
            second = call_model(MODELS["big"], messages, big_thinking)
            calls.append(second)
            final = second
            escalated = 1

    # 3. Add up everything we spent
    total_in = sum(c["input_tokens"] for c in calls)
    total_out = sum(c["output_tokens"] for c in calls)
    total_cost = sum(c["cost_usd"] for c in calls)
    total_energy = sum(c["energy_wh"] for c in calls)
    total_co2 = sum(c["co2_g"] for c in calls)
    total_seconds = round(sum(c["seconds"] for c in calls), 2)

    db.execute(
        "INSERT INTO queries (time, prompt, answer, route, difficulty, model, thinking, escalated, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds) VALUES (datetime('now','localtime'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (q.prompt, final["answer"], routing["route"], routing["difficulty"], final["model"], final["thinking"],
         escalated, total_in, total_out, total_cost, total_energy, total_co2, total_seconds)
    )
    db.commit()

    return {
        "answer": final["answer"],
        "routing": routing,
        "quality_check": quality,
        "escalated": bool(escalated),
        "eco_receipt": {
            "final_model": final["model"],
            "final_thinking": final["thinking"],
            "calls": [
                {"model": c["model"], "thinking": c["thinking"], "input_tokens": c["input_tokens"],
                 "output_tokens": c["output_tokens"], "cost_usd": round(c["cost_usd"], 8),
                 "co2_g": round(c["co2_g"], 4)}
                for c in calls
            ],
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cost_usd": round(total_cost, 8),
            "total_energy_wh": round(total_energy, 4),
            "total_co2_g": round(total_co2, 4),
            "seconds": total_seconds,
            "savings": calculate_savings(final["input_tokens"], final["output_tokens"],
                                         total_cost, total_energy, total_co2)
        }
    }

@app.get("/history")
def history():
    rows = db.execute("SELECT id, time, prompt, route, model, thinking, escalated, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds FROM queries ORDER BY id DESC LIMIT 20").fetchall()
    return [
        {"id": r[0], "time": r[1], "prompt": r[2], "route": r[3], "model": r[4], "thinking": r[5],
         "escalated": bool(r[6]), "input_tokens": r[7], "output_tokens": r[8], "cost_usd": r[9],
         "energy_wh": r[10], "co2_g": r[11], "seconds": r[12]}
        for r in rows
    ]

@app.get("/stats")
def stats():
    rows = db.execute("SELECT model, route, difficulty, escalated, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds FROM queries").fetchall()

    total_cost = total_energy = total_co2 = total_seconds = 0
    saved_cost = saved_energy = saved_co2 = 0
    per_model = {}
    per_route = {}
    medium_count = escalated_count = 0

    for model, route, difficulty, esc, inp, out, cost, energy, co2, secs in rows:
        total_cost += cost
        total_energy += energy
        total_co2 += co2
        total_seconds += secs
        s = calculate_savings(inp, out, cost, energy, co2)
        saved_cost += s["cost_saved_usd"]
        saved_energy += s["energy_saved_wh"]
        saved_co2 += s["co2_saved_g"]
        per_model[model] = per_model.get(model, 0) + 1
        per_route[route] = per_route.get(route, 0) + 1
        if difficulty == "medium":
            medium_count += 1
            escalated_count += esc

    count = len(rows)
    return {
        "total_queries": count,
        "total_cost_usd": round(total_cost, 8),
        "total_energy_wh": round(total_energy, 4),
        "total_co2_g": round(total_co2, 4),
        "saved_cost_usd": round(saved_cost, 8),
        "saved_energy_wh": round(saved_energy, 4),
        "saved_co2_g": round(saved_co2, 4),
        "avg_seconds": round(total_seconds / count, 2) if count else 0,
        "queries_per_model": per_model,
        "queries_per_route": per_route,
        "medium_queries": medium_count,
        "escalations": escalated_count,
        "escalation_rate_percent": round(escalated_count / medium_count * 100, 1) if medium_count else 0,
    }

@app.get("/dashboard")
def dashboard():
    return FileResponse("dashboard.html")