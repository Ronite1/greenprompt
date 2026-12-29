import csv
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from features import extra_features, pick_level

EMBED_MODEL = "all-MiniLM-L6-v2"
LEVEL = {"easy": 0, "medium": 1, "hard": 2}
THRESHOLDS = [0.4, 0.5, 0.6, 0.7]

def load(name):
    with open(name, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def new_clf():
    return LogisticRegression(max_iter=3000, class_weight="balanced")

train, test = load("train.csv"), load("test.csv")
print(f"Train: {len(train)}   Test: {len(test)}")

# ---- embeddings + extra features ----
print("Embedding prompts ...")
emb = SentenceTransformer(EMBED_MODEL)
E_tr = emb.encode([r["prompt"] for r in train])
E_te = emb.encode([r["prompt"] for r in test])
F_tr = np.array([extra_features(r["prompt"]) for r in train])
F_te = np.array([extra_features(r["prompt"]) for r in test])
X_tr, X_te = np.hstack([E_tr, F_tr]), np.hstack([E_te, F_te])

yd_tr = [r["difficulty"] for r in train]
yk_tr = [r["kind"] for r in train]
yd_te = [r["difficulty"] for r in test]
yk_te = [r["kind"] for r in test]

def score(pred_d, pred_k):
    n = len(test)
    both = sum(pd == td and pk == tk for pd, td, pk, tk in zip(pred_d, yd_te, pred_k, yk_te))
    within = sum(abs(LEVEL[pd] - LEVEL[td]) <= 1 and pk == tk
                 for pd, td, pk, tk in zip(pred_d, yd_te, pred_k, yk_te))
    low = sum(LEVEL[pd] < LEVEL[td] for pd, td in zip(pred_d, yd_te))
    high = sum(LEVEL[pd] > LEVEL[td] for pd, td in zip(pred_d, yd_te))
    return f"{100*both/n:>5.0f}%{100*within/n:>10.0f}%{low:>10}{high:>10}"

# ---- Version A: v2 (embedding only, most-likely) ----
d_a = new_clf().fit(E_tr, yd_tr)
k_a = new_clf().fit(E_tr, yk_tr)
pred_a_d, pred_a_k = d_a.predict(E_te), k_a.predict(E_te)

# ---- Version B: + extra features (most-likely) ----
d_b = new_clf().fit(X_tr, yd_tr)
k_b = new_clf().fit(X_tr, yk_tr)
pred_b_d, pred_b_k = d_b.predict(X_te), k_b.predict(X_te)

# ---- Version C: + cautious threshold, chosen on TRAIN only (5-fold CV) ----
print("Choosing threshold with 5-fold cross-validation on train ...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_probs = cross_val_predict(new_clf(), X_tr, yd_tr, cv=cv, method="predict_proba")
classes = sorted(set(yd_tr))
best_t, best_val = None, -1
print(f"  {'threshold':<10}{'accuracy':>10}{'too easy':>10}{'value':>8}")
for t in THRESHOLDS:
    preds = [pick_level(classes, p, t) for p in cv_probs]
    acc = np.mean([p == y for p, y in zip(preds, yd_tr)])
    low = np.mean([LEVEL[p] < LEVEL[y] for p, y in zip(preds, yd_tr)])
    value = acc - 0.5 * low          # too-easy mistakes count as extra bad
    print(f"  {t:<10}{100*acc:>9.0f}%{100*low:>9.0f}%{value:>8.3f}")
    if value > best_val:
        best_t, best_val = t, value
print(f"  -> chosen threshold: {best_t}")

probs_te = d_b.predict_proba(X_te)
pred_c_d = [pick_level(d_b.classes_, p, best_t) for p in probs_te]

# ---- compare on test.csv ----
print("\n=== Results on test.csv (272) ===")
print(f"{'Version':<34}{'Both':>6}{'Within 1':>11}{'Too easy':>10}{'Too high':>10}")
print(f"{'A  v2 (embedding only)':<34}" + score(pred_a_d, pred_a_k))
print(f"{'B  + extra features':<34}" + score(pred_b_d, pred_b_k))
print(f"{'C  + features + cautious':<34}" + score(pred_c_d, pred_b_k))

# ---- save version C as a NEW file (v2 model is untouched) ----
joblib.dump({"embed_model": EMBED_MODEL, "difficulty": d_b, "kind": k_b,
             "uses_features": True, "threshold": best_t},
            "router_model_v3.joblib")
print("\n✅ Saved to router_model_v3.joblib  (main.py still uses the v2 model for now)")