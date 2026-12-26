import time
import sqlite3
from fastapi import FastAPI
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

def calculate_cost(model, input_tokens, output_tokens):
    p = PRICES[model]
    return (input_tokens / 1_000_000) * p["input"] + (output_tokens / 1_000_000) * p["output"]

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

    db.execute(
        "INSERT INTO queries (time, prompt, answer, model, input_tokens, output_tokens, cost_usd, seconds) VALUES (datetime('now','localtime'), ?, ?, ?, ?, ?, ?, ?)",
        (q.prompt, answer, MODEL, input_tokens, output_tokens, cost_usd, seconds)
    )
    db.commit()

    return {
        "answer": answer,
        "model": MODEL,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost_usd, 8),
        "seconds": seconds
    }

@app.get("/history")
def history():
    rows = db.execute("SELECT id, time, prompt, model, input_tokens, output_tokens, cost_usd, seconds FROM queries ORDER BY id DESC LIMIT 20").fetchall()
    return [
        {"id": r[0], "time": r[1], "prompt": r[2], "model": r[3],
         "input_tokens": r[4], "output_tokens": r[5], "cost_usd": r[6], "seconds": r[7]}
        for r in rows
    ]