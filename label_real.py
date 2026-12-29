import os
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
PAUSE_SECONDS = 25
RETRY_WAIT = 30
MAX_RETRIES = 5

GUIDELINE = """
You are labelling user prompts for an AI router. Follow these rules exactly.

STEP 1 - KIND
Does a correct answer need you to CALCULATE a number, WRITE OR FIX CODE, or do a FORMAL PROOF?
- Yes -> "logical"
- No  -> "theoretical"
Tips, guides, advice, explanations, lists, opinions and creative writing are THEORETICAL.
"How many / how much" is logical ONLY if it must be computed; if it is a known fact it is theoretical.

STEP 2a - DIFFICULTY for THEORETICAL (judge by the length of the ideal answer)
- easy:   fully answered in 2 sentences or fewer, OR a plain list of names/words with no explanations.
          (what is, who is, when did, where, which, define, name, capital of, what does X stand for)
- medium: needs one paragraph, a list where each item needs a short explanation, or short writing
          (explain, describe, summarise, how does, why does, tips, steps, ways to, ideas for, difference between,
           letter, email, message, short poem, short story, short essay, review, bio)
- hard:   needs several paragraphs, an essay (not "short"), or explicitly asks to compare, evaluate or argue
          (critically, evaluate, assess, analyse, compare and contrast, argue, debate, in depth, detailed,
           comprehensive, 500+ words, both sides, implications, impact of X on Y, philosophical, ethical)

STEP 2b - DIFFICULTY for LOGICAL (judge by the number of steps)
- easy:   one single operation (one sum, one percentage, one unit conversion).
- medium: 2-4 steps, or a standard short program under ~15 lines
          (word problems, averages, tax/discount, interest, linear equations, area, simple probability,
           write a function to reverse/sort/count/find max, simple SQL SELECT, simple regex)
- hard:   5+ steps, a proof, a clever insight (competition maths), debugging given code, or designing an
          efficient algorithm (prove, show that, derive, find all, optimise, time complexity, dynamic programming)

STEP 3 - TIE-BREAKERS
1. Explicit length words win: "in one line"/"briefly" -> easy; "short essay" -> medium; "detailed"/"in depth"/"page long" -> hard.
2. Ignore numbers that are not needed for the answer.
3. A plain list is easy; a list where each item needs a reason is medium.
4. If still unsure between two levels, choose medium.

SKIP RULE
Use "skip" for both fields if the text is not a usable request: a greeting only, an incomplete message,
gibberish, role-play continuation, or not in English.
"""

def label_batch(prompts):
    numbered = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(prompts))
    prompt = (
        GUIDELINE
        + "\nPROMPTS:\n" + numbered
        + "\n\nReturn ONLY a JSON list with one object per prompt, in the same order, like:\n"
        '[{"id": 1, "difficulty": "easy", "kind": "theoretical"}, ...]'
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
        return None
    text = response.choices[0].message.content
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        items = json.loads(match.group(0))
        return {int(it["id"]): (str(it["difficulty"]).lower().strip(), str(it["kind"]).lower().strip())
                for it in items}
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None

# ---- read all prompts that need a label ----
with open("real_unlabelled.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# ---- skip prompts that are already labelled (so a re-run only does the missing ones) ----
done = []
if os.path.exists("real_ai_labelled.csv"):
    with open("real_ai_labelled.csv", encoding="utf-8") as f:
        done = list(csv.DictReader(f))
done_prompts = {r["prompt"] for r in done}
rows = [r for r in rows if r["prompt"] not in done_prompts]
print(f"Already labelled: {len(done)}   Left to label: {len(rows)}")

VALID_D = {"easy", "medium", "hard"}
VALID_K = {"theoretical", "logical"}
out, skipped, failed = done, 0, 0

for start in range(0, len(rows), BATCH_SIZE):
    batch = rows[start:start + BATCH_SIZE]
    print(f"Labelling {start + 1}-{start + len(batch)} of {len(rows)} ...")
    labels = label_batch([r["prompt"] for r in batch])
    if labels is None:
        print("  ⚠️ Could not read this batch, skipping it")
        failed += len(batch)
    else:
        for i, r in enumerate(batch):
            d, k = labels.get(i + 1, ("skip", "skip"))
            if d in VALID_D and k in VALID_K:
                out.append({"prompt": r["prompt"], "difficulty": d, "kind": k, "source": r["source"]})
            else:
                skipped += 1
    time.sleep(PAUSE_SECONDS)

with open("real_ai_labelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind", "source"])
    w.writeheader()
    w.writerows(out)

print(f"\nLabelled: {len(out)}   Skipped (not usable): {skipped}   Failed batches: {failed}")
counts = {}
for r in out:
    key = f"{r['difficulty']} + {r['kind']}"
    counts[key] = counts.get(key, 0) + 1
print("Per route:")
for k, v in sorted(counts.items()):
    print(f"  {k:<22} {v}")