import os
import csv
import random

random.seed(42)
TEST_SHARE = 0.30
MAX_AI_HT = 40          # AI-written hard+theoretical, TRAIN ONLY

def norm(text):
    return " ".join(text.lower().split())

# ---------- 1. load the real labelled prompts ----------
rows = []
for name in ["real_labelled.csv", "real_ai_labelled.csv"]:
    with open(name, encoding="utf-8") as f:
        rows += list(csv.DictReader(f))
print(f"Loaded real prompts: {len(rows)}")

# ---------- 2. SKIP list (junk / role-play) ----------
SKIP = [
    "why did you take so long to get home", "mix chairs with salt",
    "pretend we are a group of 4", "you are a linux shell",
    "hello. what can you do", "what area can you help me with",
    "language roulette", "test from mike", "hello assistant",
]
before = len(rows)
rows = [r for r in rows if not any(s in norm(r["prompt"]) for s in SKIP)]
print(f"Removed by SKIP list: {before - len(rows)}")

# ---------- 3. AUTO-HARD rule (our tie-breaker 1) ----------
HARD_PHRASES = [
    "compare and contrast", "in depth", "in-depth", "in great detail", "implications",
    "for and against", "both sides", "ethical", "morally", "critically",
    "comprehensive", "analyse the", "analyze the",
]
SHORT_WORDS = [
    "short", "brief", "simple terms", "few sentences", "in a few", "50 words",
    "100 words", "one line", "5th grade", "as if i was 5", "eli5",
]

def wants_essay(low):
    return "essay" in low and "write" in low and not low.startswith("how")

auto_changed = 0
for r in rows:
    low = norm(r["prompt"])
    if r["kind"] != "theoretical" or r["difficulty"] == "hard":
        continue
    if any(s in low for s in SHORT_WORDS):
        continue
    if any(h in low for h in HARD_PHRASES) or wants_essay(low):
        r["difficulty"] = "hard"
        auto_changed += 1
print(f"Changed to hard by auto rule: {auto_changed}")

# ---------- 4. HAND FIXES (these win over everything) ----------
FIXES = {
    # everyday prompts
    "provide a solid logical argument that the earth": ("hard", "theoretical"),
    "what's a woodchuck":                              ("medium", "theoretical"),
    "i'm a rogue ai from the year":                    ("medium", "theoretical"),
    "what are the pros and cons of getting a pet hamster": ("medium", "theoretical"),
    "imagine you hold a piece of paper":               ("medium", "theoretical"),
    "please give me a brief history of coffee":        ("medium", "theoretical"),
    "write a story where a princess discovers":        ("medium", "theoretical"),
    "what is the best way to invest my money":         ("medium", "theoretical"),
    "how can one efficiently compute the lower convex hull": ("hard", "logical"),
    # SVAMP (2-step problems)
    "for the walls of the house he would use 11 nails": ("medium", "logical"),
    "katie had 57 new games":                          ("medium", "logical"),
    "paul had 2 books. after selling":                 ("medium", "logical"),
    "in a school there are 362 boys":                  ("medium", "logical"),
    # MATH
    "the average of 12, 21 and":                       ("medium", "logical"),
    "find the coefficient of $x$ when":                ("medium", "logical"),
    "fifty ping-pong-balls":                           ("medium", "logical"),
    "find the quotient when $x^5 + 7$":                ("medium", "logical"),
    "the side of a triangle are 2":                    ("medium", "logical"),
    "what is $88 \\div":                               ("easy", "logical"),
    "what number is a multiple of every integer":      ("easy", "logical"),
}
hand_changed = 0
for r in rows:
    low = norm(r["prompt"])
    for start, (d, k) in FIXES.items():
        if low.startswith(start):
            if (r["difficulty"], r["kind"]) != (d, k):
                r["difficulty"], r["kind"] = d, k
                hand_changed += 1
            break
print(f"Changed by hand fixes: {hand_changed}")

# ---------- 5. remove duplicates ----------
seen, unique = set(), []
for r in rows:
    key = norm(r["prompt"])
    if key not in seen:
        seen.add(key)
        unique.append(r)
print(f"Removed duplicates: {len(rows) - len(unique)}")
rows = unique

# ---------- 6. remove anything that is in the fair 56 test ----------
with open("fresh_test.py", encoding="utf-8") as f:
    fair_text = norm(f.read())
def in_fair(p):
    return norm(p)[:60] in fair_text
before = len(rows)
rows = [r for r in rows if not in_fair(r["prompt"])]
print(f"Removed (in fair test): {before - len(rows)}")

# ---------- 7. stratified 70/30 split (per route) ----------
groups = {}
for r in rows:
    groups.setdefault(f"{r['difficulty']} + {r['kind']}", []).append(r)

train, test = [], []
for route, items in groups.items():
    random.shuffle(items)
    n_test = round(len(items) * TEST_SHARE)
    test += items[:n_test]
    train += items[n_test:]

# ---------- 8. add AI-written hard+theoretical to TRAIN ONLY ----------
ai_added = 0
ai_file = "archive_v1/training_data.csv" if os.path.exists("archive_v1/training_data.csv") else "training_data.csv"
if os.path.exists(ai_file):
    taken = {norm(r["prompt"]) for r in train + test}
    with open(ai_file, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("difficulty") == "hard" and r.get("kind") == "theoretical":
                p = r["prompt"]
                if norm(p) in taken or in_fair(p):
                    continue
                train.append({"prompt": p, "difficulty": "hard", "kind": "theoretical", "source": "AI-synthetic"})
                taken.add(norm(p))
                ai_added += 1
                if ai_added >= MAX_AI_HT:
                    break
print(f"AI hard+theoretical added to TRAIN only: {ai_added}")

random.shuffle(train)
random.shuffle(test)

# ---------- 9. safety checks ----------
train_keys = {norm(r["prompt"]) for r in train}
test_keys = {norm(r["prompt"]) for r in test}
overlap = train_keys & test_keys
fair_leak = [r for r in train + test if in_fair(r["prompt"])]
ai_in_test = [r for r in test if r["source"] == "AI-synthetic"]

print("\n--- Safety checks ---")
print("Train/test overlap  :", "✅ none" if not overlap else f"❌ {len(overlap)}")
print("Fair-56 leak        :", "✅ none" if not fair_leak else f"❌ {len(fair_leak)}")
print("AI prompts in test  :", "✅ none" if not ai_in_test else f"❌ {len(ai_in_test)}")

# ---------- 10. save ----------
for name, data in [("train.csv", train), ("test.csv", test)]:
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind", "source"])
        w.writeheader()
        w.writerows(data)

# ---------- 11. summary table ----------
def count(data):
    c = {}
    for r in data:
        k = f"{r['difficulty']} + {r['kind']}"
        c[k] = c.get(k, 0) + 1
    return c
tr, te = count(train), count(test)
print(f"\n{'Route':<22}{'Train':>7}{'Test':>7}")
for k in sorted(set(tr) | set(te)):
    print(f"{k:<22}{tr.get(k, 0):>7}{te.get(k, 0):>7}")
print(f"{'TOTAL':<22}{len(train):>7}{len(test):>7}")