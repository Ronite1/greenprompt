import re
import csv
import json
from dotenv import load_dotenv
from litellm import completion

load_dotenv()

BIG_MODEL = "groq/openai/gpt-oss-120b"
PER_ROUTE = 50

# Clear description of each of the 6 routes, so the model knows what to write
ROUTES = {
    ("easy", "theoretical"):
        "simple factual or definition questions that can be answered in one or two sentences, "
        "with no calculation (e.g. capitals, definitions, who invented something, what an acronym means, simple jokes).",
    ("medium", "theoretical"):
        "questions that need a paragraph-level explanation or a short piece of writing, with no calculation "
        "(e.g. explain how something works, describe a process, summarise a topic, write a short letter, email or poem).",
    ("hard", "theoretical"):
        "questions that need deep, multi-sided analysis or long writing, with no calculation "
        "(e.g. critically evaluate a policy, compare complex theories in depth, long essays, analyse causes and consequences).",
    ("easy", "logical"):
        "very simple arithmetic or one-step reasoning questions "
        "(e.g. basic sums, simple percentages, unit conversions, counting, simple number facts).",
    ("medium", "logical"):
        "multi-step maths or reasoning questions, or simple programming tasks "
        "(e.g. word problems, basic probability, solving equations, compound interest, writing a short function, simple SQL).",
    ("hard", "logical"):
        "difficult reasoning or technical questions "
        "(e.g. mathematical proofs, debugging or optimising non-trivial code, designing algorithms with complexity analysis, "
        "advanced derivations, tricky logic puzzles).",
}

def ask_for_questions(difficulty, kind, description):
    prompt = (
        f"Write {PER_ROUTE} different questions that a user might ask an AI assistant.\n"
        f"Category: {difficulty} + {kind}. These are {description}\n"
        "Rules:\n"
        "- Cover many different topics (science, history, coding, finance, daily life, etc.).\n"
        "- Vary the wording: some casual, some formal, some long, some short.\n"
        "- Do NOT start most questions with the same word.\n"
        "- Do not number them.\n"
        "Return ONLY a JSON list of strings, like: [\"question 1\", \"question 2\"]"
    )
    response = completion(
        model=BIG_MODEL,
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="medium"
    )
    text = response.choices[0].message.content
    match = re.search(r"\[.*\]", text, re.DOTALL)   # find the JSON list in the reply
    if not match:
        print(f"  ⚠️ Could not read a list for {difficulty} + {kind}")
        return []
    try:
        return [q.strip() for q in json.loads(match.group(0)) if isinstance(q, str) and q.strip()]
    except json.JSONDecodeError:
        print(f"  ⚠️ Reply for {difficulty} + {kind} was not valid JSON")
        return []

# Load the test questions so we never train on them
from test_router import TESTS
test_questions = {q.lower().strip() for q, _, _ in TESTS}

rows = []
seen = set()
for (difficulty, kind), description in ROUTES.items():
    print(f"Generating {difficulty} + {kind} ...")
    questions = ask_for_questions(difficulty, kind, description)
    added = 0
    for q in questions:
        key = q.lower().strip()
        if key in seen or key in test_questions:
            continue   # skip duplicates and anything identical to a test question
        seen.add(key)
        rows.append({"prompt": q, "difficulty": difficulty, "kind": kind})
        added += 1
    print(f"  added {added} questions")

with open("training_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nDone! Saved {len(rows)} questions to training_data.csv")