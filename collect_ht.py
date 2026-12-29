import csv
from datasets import load_dataset

MAX_NEW = 300

HARD_HINTS = [
    "compare", "contrast", "evaluate", "assess", "analy", "critically", "critique",
    "in detail", "detailed", "in depth", "in-depth", "comprehensive", "thorough",
    "essay", "pros and cons", "advantages and disadvantages", "implications",
    "impact of", "effects of", "discuss", "debate", "argue", "argument", "both sides",
    "philosoph", "ethic", "moral", "history of", "significance", "future of",
]
SKIP_HINTS = [
    "code", "python", "javascript", "java ", "c++", "sql", "script", "function",
    "program", "html", "css", "regex", "```", "$", "\\frac", "equation", "calculate",
    "solve", "prove",
]

# ---- prompts we must NOT add again ----
existing = set()
for name in ["real_unlabelled.csv", "real_labelled.csv", "real_ai_labelled.csv"]:
    try:
        with open(name, encoding="utf-8") as f:
            existing |= {r["prompt"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        pass
with open("fresh_test.py", encoding="utf-8") as f:
    fair_text = f.read()

# ---- load OpenAssistant, English first messages only ----
print("Loading OpenAssistant ...")
ds = load_dataset("OpenAssistant/oasst1", split="train")

new = []
for m in ds:
    if m["role"] != "prompter" or m["parent_id"] is not None or m["lang"] != "en":
        continue
    p = m["text"].strip()
    low = p.lower()
    if not (40 <= len(p) <= 1200):
        continue
    if p in existing or p[:60] in fair_text:
        continue
    if not any(h in low for h in HARD_HINTS):
        continue
    if any(s in low for s in SKIP_HINTS):
        continue
    new.append({"prompt": p, "source": "OpenAssistant-HT"})
    existing.add(p)
    if len(new) >= MAX_NEW:
        break

# ---- add them to the to-label file ----
with open("real_unlabelled.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
with open("real_unlabelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["prompt", "source"])
    w.writeheader()
    w.writerows(rows + new)

print(f"Added {len(new)} hard-theoretical candidates to real_unlabelled.csv")
print("Examples:")
for r in new[:5]:
    print("  -", r["prompt"][:100].replace("\n", " "))