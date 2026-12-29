import csv
import random
from datasets import load_dataset

random.seed(42)   # same random picks every time you run it

# Don't pick anything already in our training data
with open("training_data.csv", encoding="utf-8") as f:
    training = {r["prompt"].lower().strip() for r in csv.DictReader(f)}

picked = []   # (prompt, source)

# 1. Dolly-15k: real human questions with no extra context, in useful categories
print("Downloading Dolly-15k ...")
dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
dolly_ok = [r for r in dolly
            if not r["context"].strip()
            and r["category"] in ("open_qa", "general_qa", "creative_writing", "brainstorming")
            and 15 < len(r["instruction"]) < 300]
for r in random.sample(dolly_ok, 20):
    picked.append((r["instruction"].strip(), f"Dolly ({r['category']})"))

# 2. GSM8K: maths word problems
print("Downloading GSM8K ...")
gsm = load_dataset("openai/gsm8k", "main", split="test")
gsm_ok = [r for r in gsm if len(r["question"]) < 400]
for r in random.sample(gsm_ok, 6):
    picked.append((r["question"].strip(), "GSM8K (maths)"))

# 3. MBPP: short Python programming tasks
print("Downloading MBPP ...")
mbpp = load_dataset("google-research-datasets/mbpp", split="test")
for r in random.sample(list(mbpp), 6):
    picked.append((r["text"].strip(), "MBPP (python)"))

# Remove anything already in training data, then shuffle so sources are mixed
picked = [(p, s) for p, s in picked if p.lower().strip() not in training]
random.shuffle(picked)

# Save a numbered list for you to label
with open("public_test_unlabelled.txt", "w", encoding="utf-8") as f:
    for i, (p, s) in enumerate(picked, 1):
        line = f"{i}. {p}   [{s}]"
        f.write(line + "\n")
        print(line)

print(f"\nSaved {len(picked)} prompts to public_test_unlabelled.txt")