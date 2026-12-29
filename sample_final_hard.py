import csv
import random
from datasets import load_dataset

random.seed(2028)

def norm(t):
    return " ".join(t.lower().split())

# ---------- everything we must NOT reuse (now includes the first 50) ----------
used = set()
for name in ["train.csv", "test.csv", "real_labelled.csv", "real_unlabelled.csv",
             "real_ai_labelled.csv", "final_test_unlabelled.csv"]:
    try:
        with open(name, encoding="utf-8") as f:
            used |= {norm(r["prompt"]) for r in csv.DictReader(f)}
    except FileNotFoundError:
        pass
with open("fresh_test.py", encoding="utf-8") as f:
    fair_text = norm(f.read())

def is_new(p):
    n = norm(p)
    return n not in used and n[:60] not in fair_text and 15 <= len(p) <= 900 and "[asy]" not in p

picked = []
def take(pool, n, source):
    pool = [p for p in pool if is_new(p)]
    random.shuffle(pool)
    got = pool[:n]
    for p in got:
        picked.append({"prompt": p.strip(), "source": source})
        used.add(norm(p))
    print(f"{source:<22} {len(got)}/{n}")

# ---------- hard + theoretical candidates ----------
STRICT_HARD = ["write an essay", "essay on", "essay about", "compare and contrast", "in depth",
               "in-depth", "in detail", "implications", "ethical", "critically", "evaluate",
               "analyse", "analyze"]
NOT_THEORETICAL = ["code", "python", "function", "script", "sql", "$", "calculate", "solve",
                   "equation", "program"]
SHORTISH = ["short", "brief", "in one", "few sentences", "simple terms"]

print("Loading OpenAssistant ...")
firsts = []
for split in ["train", "validation"]:
    ds = load_dataset("OpenAssistant/oasst1", split=split)
    firsts += [m["text"] for m in ds
               if m["role"] == "prompter" and m["parent_id"] is None and m["lang"] == "en"]
ht_pool = [p for p in firsts
           if any(h in p.lower() for h in STRICT_HARD)
           and not any(s in p.lower() for s in NOT_THEORETICAL)
           and not any(s in p.lower() for s in SHORTISH)]
take(ht_pool, 10, "OpenAssistant-HT")

# ---------- hard + logical candidates ----------
print("Loading MATH Level 5 ...")
hl_pool = []
for subject in ["algebra", "number_theory", "counting_and_probability",
                "intermediate_algebra", "precalculus"]:
    try:
        ds = load_dataset("EleutherAI/hendrycks_math", subject, split="test")
        hl_pool += [r["problem"] for r in ds if r["level"] == "Level 5"]
    except Exception as e:
        print(f"  (could not load {subject}: {str(e)[:60]})")
take(hl_pool, 8, "MATH Level 5")

# ---------- append to the final test file (ids continue from 51) ----------
with open("final_test_unlabelled.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
start = len(rows) + 1
random.shuffle(picked)
for i, r in enumerate(picked):
    rows.append({"id": start + i, "prompt": r["prompt"], "source": r["source"]})

with open("final_test_unlabelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "prompt", "source"])
    w.writeheader()
    w.writerows(rows)

print(f"\n✅ Added {len(picked)} hard candidates (ids {start}-{start + len(picked) - 1}). Total now: {len(rows)}")