import csv
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

EMBED_MODEL = "all-MiniLM-L6-v2"

# 1. Load the training data
with open("training_data.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

prompts = [r["prompt"] for r in rows]
difficulties = [r["difficulty"] for r in rows]
kinds = [r["kind"] for r in rows]
print(f"Loaded {len(prompts)} training questions")

# 2. Turn every question into 384 meaning-numbers (embeddings)
print("Loading embedding model (first time downloads ~90 MB)...")
embedder = SentenceTransformer(EMBED_MODEL)
print("Creating embeddings...")
X = embedder.encode(prompts, show_progress_bar=True)

# 3. Two simple classifiers: one for difficulty, one for kind
difficulty_clf = LogisticRegression(max_iter=2000, class_weight="balanced")
kind_clf = LogisticRegression(max_iter=2000, class_weight="balanced")

# 4. Fair check: 5-fold cross-validation (train on 4 parts, test on 1, rotate)
d_scores = cross_val_score(difficulty_clf, X, difficulties, cv=5)
k_scores = cross_val_score(kind_clf, X, kinds, cv=5)
print(f"\nCross-validation accuracy (difficulty): {d_scores.mean() * 100:.0f}%")
print(f"Cross-validation accuracy (kind):       {k_scores.mean() * 100:.0f}%")

# 5. Train on all the data and save
difficulty_clf.fit(X, difficulties)
kind_clf.fit(X, kinds)
joblib.dump({
    "embed_model": EMBED_MODEL,
    "difficulty": difficulty_clf,
    "kind": kind_clf,
}, "router_model.joblib")

print("\nSaved trained classifier to router_model.joblib")