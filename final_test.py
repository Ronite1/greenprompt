import csv
from main import hybrid_route

LEVEL = {"easy": 0, "medium": 1, "hard": 2}

with open("final_test.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

n = len(rows)
both = kind = within = low = high = 0
per_route = {}
for r in rows:
    h = hybrid_route(r["prompt"])
    td, tk, pd, pk = r["difficulty"], r["kind"], h["difficulty"], h["kind"]
    ok = td == pd and tk == pk
    both += ok
    kind += tk == pk
    within += tk == pk and abs(LEVEL[pd] - LEVEL[td]) <= 1
    low += LEVEL[pd] < LEVEL[td]
    high += LEVEL[pd] > LEVEL[td]
    key = f"{td} + {tk}"
    a, b = per_route.get(key, (0, 0))
    per_route[key] = (a + ok, b + 1)

print(f"\n=== FINAL TEST ({n} new prompts, human labels) ===")
print(f"Both right       : {both}/{n}  ({100*both/n:.0f}%)")
print(f"Kind right       : {kind}/{n}  ({100*kind/n:.0f}%)")
print(f"Within one level : {within}/{n}  ({100*within/n:.0f}%)")
print(f"Too easy (risky) : {low}  ({100*low/n:.0f}%)")
print(f"Too high (cost)  : {high}  ({100*high/n:.0f}%)")
print("\nPer route (both right):")
for k in sorted(per_route):
    a, b = per_route[k]
    print(f"  {k:<22} {a}/{b}")