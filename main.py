import time
import sqlite3
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from litellm import completion

load_dotenv()
app = FastAPI(title="GreenPrompt")

# --- Database setup: creates greenprompt.db the first time ---
db = sqlite3.connect("greenprompt.db", check_same_thread=False)
db.execute("""
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT,
    prompt TEXT,
    answer TEXT,
    model TEXT,
    tokens INTEGER,
    seconds REAL
)
""")
db.commit()

MODELS = {
    "small": "openai/gpt-oss-20b",
    "big": "openai/gpt-oss-120b",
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
    tokens = response.usage.total_tokens

    # --- Save this question in the notebook ---
    db.execute(
        "INSERT INTO queries (time, prompt, answer, model, tokens, seconds) VALUES (datetime('now','localtime'), ?, ?, ?, ?, ?)",
        (q.prompt, answer, MODEL, tokens, seconds)
    )
    db.commit()

    return {"answer": answer, "model": MODEL, "tokens": tokens, "seconds": seconds}

@app.get("/history")
def history():
    rows = db.execute("SELECT id, time, prompt, model, tokens, seconds FROM queries ORDER BY id DESC LIMIT 20").fetchall()
    return [
        {"id": r[0], "time": r[1], "prompt": r[2], "model": r[3], "tokens": r[4], "seconds": r[5]}
        for r in rows
    ]