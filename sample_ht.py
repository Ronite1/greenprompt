import csv
import random
from datasets import load_dataset

random.seed(11)

# Skip anything we already used (training data + earlier test candidates)
used = set()
with open("training_data.csv", encoding="utf-8") as f:
    used |= {r["prompt"].lower().strip() for r in csv.DictReader(f)}
for name in ("public_test_unlabelled.txt", "public_test_gaps.txt"):
    try:
        with open(name, encoding="utf-8") as f:
            for line in f:
                text = line.split(". ", 1)[-1].rsplit("   [", 1)[0]
                used.add(text.lower().strip())
    except FileNotFoundError:
        pass

DEEP_WORDS = ("essay", "critically", "compare and contrast", "analyze", "analyse", "evaluate",
              "in depth", "in-depth", "implications", "pros and cons", "philosophical", "ethical")

def is_deep(text):
    t = text.lower()
    return any(w in t for w in DEEP_WORDS) and 80 < len(text) < 400

candidates = []

# 1. OpenAssistant: real first messages from users, in English
try:
    print("Downloading OpenAssistant (oasst1) ...")
    oasst = load_dataset("OpenAssistant/oasst1", split="train")
    first_msgs = [r["text"].strip() for r in oasst
                  if r["role"] == "prompter" and r["parent_id"] is None and r["lang"] == "en"]
    deep = [t for t in first_msgs if is_deep(t) and t.lower() not in used]
    candidates += [(t, "OpenAssistant") for t in random.sample(deep, min(6, len(deep)))]
except Exception as e:
    print(f"  ⚠️ OpenAssistant failed: {e}")

# 2. Dolly-15k: a fresh sample of deep questions
try:
    print("Filtering Dolly-15k ...")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    deep = [r["instruction"].strip() for r in dolly
            if not r["context"].strip() and is_deep(r["instruction"])
            and r["instruction"].lower().strip() not in used]
    candidates += [(t, "Dolly") for t in random.sample(deep, min(4, len(deep)))]
except Exception as e:
    print(f"  ⚠️ Dolly failed: {e}")

random.shuffle(candidates)
with open("public_test_ht.txt", "w", encoding="utf-8") as f:
    for i, (p, s) in enumerate(candidates, 52):
        line = f"{i}. {p}   [{s}]"
        f.write(line + "\n")
        print(line)
print(f"\nSaved {len(candidates)} candidates to public_test_ht.txt")