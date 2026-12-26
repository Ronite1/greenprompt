import time
import sqlite3
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from litellm import completion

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
    model TEXT,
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

def calculate_cost(model, input_tokens, output_tokens):
    p = PRICES[model]
    return (input_tokens / 1_000_000) * p["input"] + (output_tokens / 1_000_000) * p["output"]

def estimate_energy_co2(model, output_tokens):
    kwh = (output_tokens * KWH_PER_TOKEN_PER_BILLION * ACTIVE_PARAMS[model] + KWH_PER_REQUEST) * PUE
    energy_wh = kwh * 1000
    co2_g = kwh * GRID_G_PER_KWH
    return energy_wh, co2_g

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
    size: str = "small"

@app.post("/ask")
def ask(q: Question):
    MODEL = MODELS.get(q.size, MODELS["small"])
    start = time.time()
    response = completion(
        model="groq/" + MODEL,
        messages=[{"role": "user", "content": q.prompt}]
    )
    seconds = round(time.time() - start, 2)

    answer = response.choices[0].message.content
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    cost_usd = calculate_cost(MODEL, input_tokens, output_tokens)
    energy_wh, co2_g = estimate_energy_co2(MODEL, output_tokens)

    db.execute(
        "INSERT INTO queries (time, prompt, answer, model, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds) VALUES (datetime('now','localtime'), ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (q.prompt, answer, MODEL, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds)
    )
    db.commit()

    return {
        "answer": answer,
        "eco_receipt": {
            "model": MODEL,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost_usd, 8),
            "energy_wh": round(energy_wh, 4),
            "co2_g": round(co2_g, 4),
            "seconds": seconds,
            "savings": calculate_savings(input_tokens, output_tokens, cost_usd, energy_wh, co2_g)
        }
    }

@app.get("/history")
def history():
    rows = db.execute("SELECT id, time, prompt, model, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds FROM queries ORDER BY id DESC LIMIT 20").fetchall()
    return [
        {"id": r[0], "time": r[1], "prompt": r[2], "model": r[3],
         "input_tokens": r[4], "output_tokens": r[5], "cost_usd": r[6],
         "energy_wh": r[7], "co2_g": r[8], "seconds": r[9]}
        for r in rows
    ]

@app.get("/stats")
def stats():
    rows = db.execute("SELECT model, input_tokens, output_tokens, cost_usd, energy_wh, co2_g, seconds FROM queries").fetchall()

    total_cost = total_energy = total_co2 = total_seconds = 0
    saved_cost = saved_energy = saved_co2 = 0
    per_model = {}

    for model, inp, out, cost, energy, co2, secs in rows:
        total_cost += cost
        total_energy += energy
        total_co2 += co2
        total_seconds += secs
        s = calculate_savings(inp, out, cost, energy, co2)
        saved_cost += s["cost_saved_usd"]
        saved_energy += s["energy_saved_wh"]
        saved_co2 += s["co2_saved_g"]
        per_model[model] = per_model.get(model, 0) + 1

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
    }

@app.get("/dashboard")
def dashboard():
    return FileResponse("dashboard.html")