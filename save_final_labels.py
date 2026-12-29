import csv

# id: (difficulty, kind)   <- your final labels (step-count rule)
LABELS = {
    1: ("easy", "theoretical"),   2: ("medium", "theoretical"), 3: ("medium", "theoretical"),
    4: ("hard", "logical"),       5: ("medium", "theoretical"), 6: ("medium", "logical"),
    7: ("medium", "theoretical"), 8: ("easy", "theoretical"),   9: ("medium", "logical"),
    10: ("hard", "theoretical"),  11: ("easy", "logical"),      12: ("medium", "logical"),
    13: ("medium", "logical"),    14: ("easy", "logical"),      15: ("medium", "logical"),
    16: ("easy", "logical"),      17: ("medium", "theoretical"), 18: ("medium", "theoretical"),
    19: ("medium", "logical"),    20: ("medium", "logical"),    21: ("easy", "logical"),
    22: ("medium", "theoretical"), 23: ("medium", "logical"),   24: ("medium", "logical"),
    25: ("easy", "theoretical"),  26: ("medium", "logical"),    27: ("hard", "logical"),
    28: ("medium", "theoretical"), 29: ("hard", "theoretical"), 30: ("medium", "logical"),
    31: ("easy", "theoretical"),  32: ("medium", "logical"),    33: ("medium", "theoretical"),
    34: ("medium", "logical"),    35: ("medium", "logical"),    36: ("medium", "theoretical"),
    37: ("medium", "theoretical"), 38: ("medium", "logical"),   39: ("medium", "logical"),
    40: ("medium", "logical"),    41: ("medium", "theoretical"), 42: ("easy", "theoretical"),
    43: ("hard", "logical"),      44: ("medium", "theoretical"), 45: ("medium", "theoretical"),
    46: ("medium", "theoretical"), 47: ("hard", "theoretical"), 48: ("medium", "theoretical"),
    49: ("easy", "theoretical"),  50: ("easy", "theoretical"),  51: ("hard", "logical"),
    52: ("medium", "logical"),    53: ("hard", "logical"),      54: ("hard", "logical"),
    55: ("hard", "logical"),      56: ("hard", "logical"),      57: ("hard", "theoretical"),
    58: ("hard", "theoretical"),  59: ("medium", "logical"),    60: ("hard", "logical"),
    61: ("hard", "theoretical"),  62: ("hard", "logical"),
}

with open("final_test_unlabelled.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

missing = [r["id"] for r in rows if int(r["id"]) not in LABELS]
if missing:
    raise SystemExit(f"❌ No label for ids: {missing}")

out = []
for r in rows:
    d, k = LABELS[int(r["id"])]
    out.append({"prompt": r["prompt"], "difficulty": d, "kind": k, "source": r["source"]})

with open("final_test.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind", "source"])
    w.writeheader()
    w.writerows(out)

counts = {}
for r in out:
    key = f"{r['difficulty']} + {r['kind']}"
    counts[key] = counts.get(key, 0) + 1
print(f"✅ Saved {len(out)} labelled prompts to final_test.csv")
for k in sorted(counts):
    print(f"  {k:<22} {counts[k]}")