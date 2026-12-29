import csv
import random
from datasets import load_dataset

random.seed(2027)   # different seed from earlier scripts

def norm(t):
    return " ".join(t.lower().split())

# ---------- everything we must NOT reuse ----------
used = set()
for name in ["train.csv", "test.csv", "real_labelled.csv", "real_unlabelled.csv", "real_ai_labelled.csv"]:
    try:
        with open(name, encoding="utf-8") as f:
            used |= {norm(r["prompt"]) for r in csv.DictReader(f)}
    except FileNotFoundError:
        pass
with open("fresh_test.py", encoding="utf-8") as f:
    fair_text = norm(f.read())

def is_new(p):
    n = norm(p)
    return n not in used and n[:60] not in fair_text and 15 <= len(p) <= 800 and "[asy]" not in p

def try_load(candidates):
    for name, config, split in candidates:
        try:
            return load_dataset(name, config, split=split)
        except Exception as e:
            print(f"  (could not load {name}: {str(e)[:60]})")
    return None

picked = []
def take(pool, n, source):
    pool = [p for p in pool if is_new(p)]
    random.shuffle(pool)
    got = pool[:n]
    for p in got:
        picked.append({"prompt": p.strip(), "source": source})
        used.add(norm(p))
    print(f"{source:<22} {len(got)}/{n}")

HARD_HINTS = ["compare", "contrast", "evaluate", "analy", "in detail", "in depth",
              "essay", "pros and cons", "implications", "impact of", "discuss", "argue", "ethic"]
SKIP_HINTS = ["code", "python", "function", "script", "sql", "$", "calculate", "solve"]

# ---------- Dolly ----------
print("Loading datasets ...")
ds = try_load([("databricks/databricks-dolly-15k", None, "train")])
if ds:
    pool = [r["instruction"] for r in ds
            if not r["context"] and r["category"] in ("open_qa", "general_qa", "brainstorming", "creative_writing")]
    take(pool, 10, "Dolly")

# ---------- OpenAssistant (validation split = new prompts) ----------
ds = try_load([("OpenAssistant/oasst1", None, "validation")])
if ds:
    firsts = [m["text"] for m in ds if m["role"] == "prompter" and m["parent_id"] is None and m["lang"] == "en"]
    hard = [p for p in firsts if any(h in p.lower() for h in HARD_HINTS)
            and not any(s in p.lower() for s in SKIP_HINTS)]
    take(hard, 6, "OpenAssistant-hard")
    take(firsts, 10, "OpenAssistant")

# ---------- SVAMP ----------
ds = try_load([("ChilleD/SVAMP", None, "test"), ("ChilleD/SVAMP", None, "train")])
if ds:
    pool = [r.get("question_concat") or (r.get("Body", "") + " " + r.get("Question", "")) for r in ds]
    take(pool, 5, "SVAMP")

# ---------- GSM8K (test split) ----------
ds = try_load([("openai/gsm8k", "main", "test"), ("gsm8k", "main", "test")])
if ds:
    take([r["question"] for r in ds], 6, "GSM8K")

# ---------- MATH ----------
math_rows = []
for subject in ["algebra", "prealgebra", "number_theory", "counting_and_probability", "geometry"]:
    ds = try_load([("EleutherAI/hendrycks_math", subject, "test")])
    if ds:
        math_rows += [(r["problem"], r["level"]) for r in ds]
if math_rows:
    take([p for p, lvl in math_rows if lvl in ("Level 1", "Level 2")], 4, "MATH Level 1-2")
    take([p for p, lvl in math_rows if lvl == "Level 5"], 4, "MATH Level 5")

# ---------- MBPP ----------
ds = try_load([("google-research-datasets/mbpp", "full", "test"), ("mbpp", "full", "test")])
if ds:
    take([r["text"] for r in ds], 5, "MBPP")

# ---------- save ----------
random.shuffle(picked)
with open("final_test_unlabelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "prompt", "source"])
    w.writeheader()
    for i, r in enumerate(picked, 1):
        w.writerow({"id": i, "prompt": r["prompt"], "source": r["source"]})

print(f"\n✅ Saved {len(picked)} new prompts to final_test_unlabelled.csv")