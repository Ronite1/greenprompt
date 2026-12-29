import csv

with open("real_labelled.csv", encoding="utf-8") as f:
    labelled = list(csv.DictReader(f))
with open("real_unlabelled.csv", encoding="utf-8") as f:
    unlabelled = list(csv.DictReader(f))

keep, move, dropped = [], [], 0
for r in labelled:
    if "[asy]" in r["prompt"]:
        dropped += 1
    elif r["source"] in ("SVAMP", "MATH Level 1", "MATH Level 2"):
        move.append({"prompt": r["prompt"], "source": r["source"]})
    else:
        keep.append(r)

with open("real_labelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind", "source"])
    w.writeheader()
    w.writerows(keep)

with open("real_unlabelled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["prompt", "source"])
    w.writeheader()
    w.writerows(unlabelled + move)

print(f"Kept with trusted labels : {len(keep)}")
print(f"Moved for re-labelling   : {len(move)}")
print(f"Removed (needs diagram)  : {dropped}")
print(f"Total now to label       : {len(unlabelled) + len(move)}")