from test_router import TESTS
from main import route_prompt, hybrid_route

rules_ok = hybrid_ok = 0
risky_rules = risky_hybrid = 0   # "risky" = true answer is medium/hard but router said easy

print("\n" + "=" * 110)
print(f"{'QUESTION':<45} {'EXPECTED':<22} {'RULES':<22} {'HYBRID'}")
print("=" * 110)

for q, want_d, want_k in TESTS:
    want = f"{want_d} + {want_k}"
    r = route_prompt(q)
    h = hybrid_route(q)

    rules_ok += r["route"] == want
    hybrid_ok += h["route"] == want
    if want_d != "easy" and r["difficulty"] == "easy":
        risky_rules += 1
    if want_d != "easy" and h["difficulty"] == "easy":
        risky_hybrid += 1

    r_mark = "✅" if r["route"] == want else "❌"
    h_mark = "✅" if h["route"] == want else "❌"
    print(f"{q[:44]:<45} {want:<22} {r_mark} {r['route']:<20} {h_mark} {h['route']}")
    if h["route"] != want:
        print(f"{'':<45} ↳ ML said: {h['ml_opinion']} | {h['decided_by']}")

n = len(TESTS)
print("=" * 110)
print(f"RULES   both right: {rules_ok}/{n} ({rules_ok / n * 100:.0f}%)   risky 'wrongly easy': {risky_rules}")
print(f"HYBRID  both right: {hybrid_ok}/{n} ({hybrid_ok / n * 100:.0f}%)   risky 'wrongly easy': {risky_hybrid}")