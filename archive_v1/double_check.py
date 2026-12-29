import re
import csv
import json
import time
import litellm
from dotenv import load_dotenv
from litellm import completion

load_dotenv()

BIG_MODEL = "groq/openai/gpt-oss-120b"
BATCH_SIZE = 20
PAUSE_SECONDS = 20      # wait between batches to stay under Groq's free-tier limit
RETRY_WAIT = 30         # if we still hit the limit, wait this long and try again
MAX_RETRIES = 5

RULEBOOK = """
Label each question with a DIFFICULTY and a KIND, using these rules.

KIND:
- logical: the answer is something you WORK OUT (calculation, multi-step reasoning, writing or fixing code, proofs).
- theoretical: the answer is something you KNOW AND EXPLAIN (facts, definitions, explanations, opinions, writing text).

DIFFICULTY for theoretical questions:
- easy: a fact or definition answerable in 1-2 sentences, no working out.
- medium: needs a paragraph of explanation, or a short piece of writing (letter, email, poem, summary).
- hard: needs deep analysis from several angles, critical evaluation, or long writing (essays, 500+ words).

DIFFICULTY for logical questions:
- easy: one-step maths or reasoning (a single calculation or conversion).
- medium: multi-step maths or reasoning, or a short/simple program.
- hard: proofs, non-trivial debugging or optimisation, algorithm design, advanced maths.
"""

def label_batch(questions):
    numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    prompt = (
        RULEBOOK
        + "\nQUESTIONS:\n" + numbered
        + "\n\nReturn ONLY a JSON list with one object per question, in the same order, like:\n"
        '[{"id": 1, "difficulty": "easy", "kind": "theoretical"}, ...]'
    )

    # Try a few times; if Groq says "slow down", wait and retry
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = completion(
                model=BIG_MODEL,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort="medium"
            )
            break
        except litellm.RateLimitError:
            print(f"  ⏳ Rate limit hit, waiting {RETRY_WAIT}s (attempt {attempt}/{MAX_RETRIES})...")
            time.sleep(RETRY_WAIT)
    else:
        return None   # gave up after MAX_RETRIES

    text = response.choices[0].message.content
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        items = json.loads(match.group(0))
        return {int(it["id"]): (it["difficulty"].lower().strip(), it["kind"].lower().strip()) for it in items}
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None

with open("training_data.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

disagreements = []
agree = checked = failed = 0

for start in range(0, len(rows), BATCH_SIZE):
    batch = rows[start:start + BATCH_SIZE]
    print(f"Checking questions {start + 1}-{start + len(batch)} ...")
    labels = label_batch([r["prompt"] for r in batch])
    if labels is None:
        print("  ⚠️ Could not read this batch, skipping it")
        failed += len(batch)
    else:
        for i, r in enumerate(batch):
            ai = labels.get(i + 1)
            if ai is None:
                failed += 1
                continue
            checked += 1
            ours = (r["difficulty"], r["kind"])
            if ai == ours:
                agree += 1
            else:
                disagreements.append({
                    "prompt": r["prompt"],
                    "our_label": f"{ours[0]} + {ours[1]}",
                    "ai_label": f"{ai[0]} + {ai[1]}",
                    "decision": "",   # you fill this in Step 2: "ours" or "ai"
                })
    time.sleep(PAUSE_SECONDS)   # pause so we don't hit the speed limit

with open("disagreements.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["prompt", "our_label", "ai_label", "decision"])
    writer.writeheader()
    writer.writerows(disagreements)

print("\n" + "=" * 50)
print(f"Questions checked : {checked}")
print(f"Agreed            : {agree} ({agree / checked * 100:.0f}%)" if checked else "Agreed: 0")
print(f"Disagreed         : {len(disagreements)}")
print(f"Could not check   : {failed}")
print("Disagreements saved to disagreements.csv")