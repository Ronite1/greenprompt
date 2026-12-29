import csv

LEVELS = {"easy": 0, "medium": 1, "hard": 2}

def split(label):
    difficulty, kind = [x.strip() for x in label.split("+")]
    return difficulty, kind

# 1. Load the disagreements
with open("disagreements.csv", encoding="utf-8") as f:
    disagreements = {row["prompt"]: row for row in csv.DictReader(f)}

# 2. Load the training data
with open("training_data.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

changed_to_medium = kept_ours = 0
for row in rows:
    d = disagreements.get(row["prompt"])
    if not d:
        continue   # both labellers agreed, nothing to do

    our_diff, our_kind = split(d["our_label"])
    ai_diff, ai_kind = split(d["ai_label"])

    # Rule 3: kind -> always keep ours
    final_kind = our_kind

    # Rules 1 and 2: difficulty
    gap = abs(LEVELS.get(our_diff, 1) - LEVELS.get(ai_diff, 1))
    if gap == 1:
        final_diff = "medium"          # Rule 1: one level apart -> medium (cascade-safe)
    else:
        final_diff = our_diff          # Rule 2: two levels apart or same -> keep ours

    if final_diff != row["difficulty"]:
        changed_to_medium += 1
    else:
        kept_ours += 1

    row["difficulty"] = final_diff
    row["kind"] = final_kind

# 3. Save the resolved training data
with open("training_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Disagreements handled : {changed_to_medium + kept_ours}")
print(f"  changed to medium   : {changed_to_medium}")
print(f"  kept our label      : {kept_ours}")

counts = {}
for row in rows:
    key = f"{row['difficulty']} + {row['kind']}"
    counts[key] = counts.get(key, 0) + 1
print(f"\nTotal rows: {len(rows)}")
print("Questions per route now:")
for k, v in sorted(counts.items()):
    print(f"  {k:<22} {v}")