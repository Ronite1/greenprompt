import random
from datasets import load_dataset

random.seed(7)
picked = []   # (prompt, source)

# 1. SVAMP: simple maths word problems -> easy + logical candidates
try:
    print("Downloading SVAMP ...")
    svamp = load_dataset("ChilleD/SVAMP", split="train")
    for r in random.sample(list(svamp), 6):
        q = f"{r['Body'].strip()} {r['Question'].strip()}"
        picked.append((q, "SVAMP (simple maths)"))
except Exception as e:
    print(f"  ⚠️ SVAMP failed: {e}")

# 2. MATH competition problems, hardest level -> hard + logical candidates
try:
    print("Downloading MATH (Level 5) ...")
    math_ds = load_dataset("EleutherAI/hendrycks_math", "number_theory", split="test")
    hard = [r for r in math_ds if r["level"] == "Level 5" and len(r["problem"]) < 400]
    for r in random.sample(hard, 5):
        picked.append((r["problem"].strip(), "MATH Level 5"))
except Exception as e:
    print(f"  ⚠️ MATH failed: {e}")

# 3. Dolly-15k: real questions with analysis words -> hard + theoretical candidates
try:
    print("Filtering Dolly-15k for analysis questions ...")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    words = ("essay", "analy", "compare", "evaluate", "discuss", "pros and cons",
             "in detail", "impact of", "implications", "critically")
    deep = [r for r in dolly
            if not r["context"].strip()
            and any(w in r["instruction"].lower() for w in words)
            and 40 < len(r["instruction"]) < 300]
    for r in random.sample(deep, 8):
        picked.append((r["instruction"].strip(), f"Dolly ({r['category']})"))
except Exception as e:
    print(f"  ⚠️ Dolly failed: {e}")

random.shuffle(picked)
start = 33   # continue numbering after our first 32
with open("public_test_gaps.txt", "w", encoding="utf-8") as f:
    for i, (p, s) in enumerate(picked, start):
        line = f"{i}. {p}   [{s}]"
        f.write(line + "\n")
        print(line)
print(f"\nSaved {len(picked)} candidate prompts to public_test_gaps.txt")