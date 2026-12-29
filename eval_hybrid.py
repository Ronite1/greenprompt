import csv
from main import route_prompt, hybrid_route, ml_predict

LEVEL = {"easy": 0, "medium": 1, "hard": 2}

with open("test.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
print(f"Testing on {len(rows)} prompts from test.csv ...\n")

# ---- run all 3 routers on every test prompt ----
results = {"RULES": [], "ML": [], "HYBRID": []}
for r in rows:
    p = r["prompt"]
    rules = route_prompt(p)
    ml = ml_predict(p)
    hyb = hybrid_route(p)
    for name, d, k in [("RULES", rules["difficulty"], rules["kind"]),
                       ("ML", ml["difficulty"], ml["kind"]),
                       ("HYBRID", hyb["difficulty"], hyb["kind"])]:
        results[name].append((r["difficulty"], r["kind"], d, k))

# ---- scores ----
def summary(items):
    n = len(items)
    both = sum(td == pd and tk == pk for td, tk, pd, pk in items)
    kind = sum(tk == pk for td, tk, pd, pk in items)
    within1 = sum(abs(LEVEL[pd] - LEVEL[td]) <= 1 and tk == pk for td, tk, pd, pk in items)
    low = sum(LEVEL[pd] < LEVEL[td] for td, tk, pd, pk in items)
    high = sum(LEVEL[pd] > LEVEL[td] for td, tk, pd, pk in items)
    return n, both, kind, within1, low, high

def pct(a, n):
    return f"{100*a/n:.0f}%"

print(f"{'Router':<8}{'Both right':>12}{'Kind right':>12}{'Within 1':>10}{'Too easy':>10}{'Too high':>10}")
for name, items in results.items():
    n, both, kind, within1, low, high = summary(items)
    print(f"{name:<8}{pct(both, n):>12}{pct(kind, n):>12}{pct(within1, n):>10}"
          f"{f'{low} ({pct(low, n)})':>10}{f'{high} ({pct(high, n)})':>12}")

# ---- per route ----
print("\nPer route (both right):")
print(f"  {'Route':<22}{'n':>4}{'RULES':>8}{'ML':>8}{'HYBRID':>8}")
routes = sorted({f"{td} + {tk}" for td, tk, _, _ in results["RULES"]})
for route in routes:
    n = sum(1 for td, tk, _, _ in results["RULES"] if f"{td} + {tk}" == route)
    line = f"  {route:<22}{n:>4}"
    for name in ["RULES", "ML", "HYBRID"]:
        ok = sum(1 for td, tk, pd, pk in results[name]
                 if f"{td} + {tk}" == route and td == pd and tk == pk)
        line += f"{ok:>8}"
    print(line)