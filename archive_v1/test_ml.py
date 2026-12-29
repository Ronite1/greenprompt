import joblib
from sentence_transformers import SentenceTransformer
from test_router import TESTS
from main import route_prompt

# Load the trained classifier
model = joblib.load("router_model.joblib")
embedder = SentenceTransformer(model["embed_model"])
difficulty_clf = model["difficulty"]
kind_clf = model["kind"]

questions = [q for q, _, _ in TESTS]
X = embedder.encode(questions)
pred_diff = difficulty_clf.predict(X)
pred_kind = kind_clf.predict(X)
diff_conf = difficulty_clf.predict_proba(X).max(axis=1)   # how sure it was

ml_d = ml_k = ml_both = 0
rule_both = 0
print("\n" + "=" * 100)
print(f"{'QUESTION':<45} {'EXPECTED':<22} {'RULES':<22} {'ML (sure %)'}")
print("=" * 100)
for i, (q, want_d, want_k) in enumerate(TESTS):
    want = f"{want_d} + {want_k}"
    rule = route_prompt(q)["route"]
    ml = f"{pred_diff[i]} + {pred_kind[i]}"

    ml_d += pred_diff[i] == want_d
    ml_k += pred_kind[i] == want_k
    ml_both += ml == want
    rule_both += rule == want

    r_mark = "✅" if rule == want else "❌"
    m_mark = "✅" if ml == want else "❌"
    print(f"{q[:44]:<45} {want:<22} {r_mark} {rule:<20} {m_mark} {ml} ({diff_conf[i] * 100:.0f}%)")

n = len(TESTS)
print("=" * 100)
print(f"RULES  both right : {rule_both}/{n} ({rule_both / n * 100:.0f}%)")
print(f"ML     both right : {ml_both}/{n} ({ml_both / n * 100:.0f}%)")
print(f"ML     difficulty : {ml_d}/{n} ({ml_d / n * 100:.0f}%)")
print(f"ML     kind       : {ml_k}/{n} ({ml_k / n * 100:.0f}%)")