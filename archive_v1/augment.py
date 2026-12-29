import re
import csv
import json
import time
import litellm
from dotenv import load_dotenv
from litellm import completion

load_dotenv()

BIG_MODEL = "groq/openai/gpt-oss-120b"
PAUSE_SECONDS = 20
RETRY_WAIT = 30
MAX_RETRIES = 5

# (difficulty, kind, how many, description)
GROUPS = [
    ("hard", "theoretical", 30,
     "CLEARLY HARD theory questions: they explicitly ask for long essays (500+ words), in-depth critical "
     "evaluation from several perspectives, or a detailed comparison of complex theories. No calculation."),
    ("hard", "logical", 20,
     "CLEARLY HARD technical questions: full mathematical proofs, debugging or optimising a non-trivial "
     "pasted code snippet, or designing an algorithm with time/space complexity analysis."),
    ("easy", "logical", 15,
     "very simple one-step maths questions written CASUALLY like real users type: lowercase, slang, "
     "short, sometimes typos (e.g. 'whats 15 percent of 240', 'how much is 12 times 8 lol')."),
    ("medium", "theoretical", 15,
     "requests for a paragraph-long explanation written CASUALLY like real users type: lowercase, "
     "short, slang, 'pls', sometimes typos (e.g. 'explain wwi causes pls', 'how do vaccines work tho')."),
    ("easy", "theoretical", 10,
     "TRAP questions that contain maths or tech words but are really just facts, trivia or jokes, "
     "with no calculation (e.g. 'tell me a joke about calculators', 'who invented the calculator')."),
    ("medium", "theoretical", 10,
     "TRAP questions that ask for short creative writing (story, poem, letter) ABOUT a maths, science "
     "or coding topic, with no calculation (e.g. 'write a short story about a mathematician')."),
    ("medium", "logical", 10,
     "TRAP word problems that need multi-step working out but contain NO maths symbols and do NOT use "
     "words like 'calculate', 'solve' or 'compute' (e.g. a train covers a distance in some hours, find its speed)."),
]

def generate(difficulty, kind, count, description):
    prompt = (
        f"Write {count} different questions that a user might ask an AI assistant.\n"
        f"They must all be: {description}\n"
        "Cover many different topics and vary the wording.\n"
        "Return ONLY a JSON list of strings, like: [\"question 1\", \"question 2\"]"
    )
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = completion(model=BIG_MODEL,
                                  messages=[{"role": "user", "content": prompt}],
                                  reasoning_effort="medium")
            break
        except litellm.RateLimitError:
            print(f"  ⏳ Rate limit hit, waiting {RETRY_WAIT}s (attempt {attempt}/{MAX_RETRIES})...")
            time.sleep(RETRY_WAIT)
    else:
        return []
    text = response.choices[0].message.content
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        return [q.strip() for q in json.loads(match.group(0)) if isinstance(q, str) and q.strip()]
    except json.JSONDecodeError:
        return []

# Existing data and test questions, so we don't add duplicates or test questions
with open("training_data.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
seen = {r["prompt"].lower().strip() for r in rows}

from test_router import TESTS
test_questions = {q.lower().strip() for q, _, _ in TESTS}

added_total = 0
for difficulty, kind, count, description in GROUPS:
    print(f"Generating {count} x {difficulty} + {kind} ...")
    questions = generate(difficulty, kind, count, description)
    added = 0
    for q in questions:
        key = q.lower().strip()
        if key in seen or key in test_questions:
            continue
        seen.add(key)
        rows.append({"prompt": q, "difficulty": difficulty, "kind": kind})
        added += 1
    print(f"  added {added}")
    added_total += added
    time.sleep(PAUSE_SECONDS)

with open("training_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nAdded {added_total} new questions. Total rows now: {len(rows)}")
counts = {}
for row in rows:
    key = f"{row['difficulty']} + {row['kind']}"
    counts[key] = counts.get(key, 0) + 1
print("Questions per route now:")
for k, v in sorted(counts.items()):
    print(f"  {k:<22} {v}")