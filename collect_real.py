import csv
import random
from datasets import load_dataset

random.seed(2026)

# Never use any of the 56 fair-test prompts
with open("fresh_test.py", encoding="utf-8") as f:
    FAIR_TEST_TEXT = f.read()

seen = set()
def ok(text, max_len=500):
    t = text.strip()
    key = " ".join(t.lower().split())
    if len(t) < 10 or len(t) > max_len or key in seen or t in FAIR_TEST_TEXT:
        return False
    seen.add(key)
    return True

labelled = []     # (prompt, difficulty, kind, source)
unlabelled = []   # (prompt, source)

def take(rows, n):
    random.shuffle(rows)
    return rows[:n]

# 1. SVAMP -> easy + logical
try:
    print("SVAMP ...")
    rows = []
    for split in ("train", "test"):
        for r in load_dataset("ChilleD/SVAMP", split=split):
            q = f"{r['Body'].strip()} {r['Question'].strip()}"
            if ok(q):
                rows.append((q, "easy", "logical", "SVAMP"))
    labelled += take(rows, 80)
except Exception as e:
    print(f"  ⚠️ SVAMP failed: {e}")

# 2. GSM8K -> medium + logical
try:
    print("GSM8K ...")
    rows = [(r["question"].strip(), "medium", "logical", "GSM8K")
            for r in load_dataset("openai/gsm8k", "main", split="train") if ok(r["question"])]
    labelled += take(rows, 90)
except Exception as e:
    print(f"  ⚠️ GSM8K failed: {e}")

# 3. MATH: levels 1-2 -> medium + logical, level 5 -> hard + logical
try:
    print("MATH ...")
    easyish, hard = [], []
    for subject in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus"):
        for r in load_dataset("EleutherAI/hendrycks_math", subject, split="train"):
            if r["level"] in ("Level 1", "Level 2") and ok(r["problem"]):
                easyish.append((r["problem"].strip(), "medium", "logical", f"MATH {r['level']}"))
            elif r["level"] == "Level 5" and ok(r["problem"]):
                hard.append((r["problem"].strip(), "hard", "logical", "MATH Level 5"))
    labelled += take(easyish, 60) + take(hard, 70)
except Exception as e:
    print(f"  ⚠️ MATH failed: {e}")

# 4. MBPP -> medium + logical
try:
    print("MBPP ...")
    rows = [(r["text"].strip(), "medium", "logical", "MBPP")
            for r in load_dataset("google-research-datasets/mbpp", split="train") if ok(r["text"])]
    labelled += take(rows, 70)
except Exception as e:
    print(f"  ⚠️ MBPP failed: {e}")

# 5. Dolly -> needs labelling
try:
    print("Dolly-15k ...")
    rows = [(r["instruction"].strip(), "Dolly")
            for r in load_dataset("databricks/databricks-dolly-15k", split="train")
            if not r["context"].strip()
            and r["category"] in ("open_qa", "general_qa", "brainstorming", "creative_writing")
            and ok(r["instruction"])]
    unlabelled += take(rows, 200)
except Exception as e:
    print(f"  ⚠️ Dolly failed: {e}")

# 6. OpenAssistant -> needs labelling
try:
    print("OpenAssistant ...")
    rows = [(r["text"].strip(), "OpenAssistant")
            for r in load_dataset("OpenAssistant/oasst1", split="train")
            if r["role"] == "prompter" and r["parent_id"] is None and r["lang"] == "en"
            and ok(r["text"])]
    unlabelled += take(rows, 200)
except Exception as e:
    print(f"  ⚠️ OpenAssistant failed: {e}")

with open("real_labelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt", "difficulty", "kind", "source"])
    w.writerows(labelled)

with open("real_unlabelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt", "source"])
    w.writerows(unlabelled)

print(f"\nSaved {len(labelled)} labelled prompts to real_labelled.csv")
print(f"Saved {len(unlabelled)} unlabelled prompts to real_unlabelled.csv")
counts = {}
for _, d, k, _ in labelled:
    counts[f"{d} + {k}"] = counts.get(f"{d} + {k}", 0) + 1
print("Labelled per route:", counts)