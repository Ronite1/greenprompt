from main import route_prompt

# Each test: (question, correct difficulty, correct kind) — decided by a human, not by the rules
TESTS = [
    # easy + theoretical
    ("What is the capital of Japan?", "easy", "theoretical"),
    ("Who wrote Romeo and Juliet?", "easy", "theoretical"),
    ("Define photosynthesis in one line", "easy", "theoretical"),
    ("What does CPU stand for?", "easy", "theoretical"),
    ("Tell me a joke about calculators", "easy", "theoretical"),

    # medium + theoretical
    ("Write a letter to my landlord about a leaking roof", "medium", "theoretical"),
    ("Explain the causes of the First World War", "medium", "theoretical"),
    ("Describe the water cycle and its main stages", "medium", "theoretical"),
    ("Write a cover letter for a software internship", "medium", "theoretical"),
    ("Summarise the main ideas of the French Revolution", "medium", "theoretical"),

    # hard + theoretical
    ("Compare Keynesian and Austrian economics in depth and analyze their views on inflation", "hard", "theoretical"),
    ("Write a 1000-word essay on climate change policy in India", "hard", "theoretical"),
    ("Critically evaluate the impact of social media on democracy", "hard", "theoretical"),
    ("Compare the philosophies of Plato and Aristotle in detail", "hard", "theoretical"),
    ("Analyse the causes and consequences of the 2008 financial crisis", "hard", "theoretical"),

    # easy + logical
    ("What is 2+2?", "easy", "logical"),
    ("What is 15% of 240?", "easy", "logical"),
    ("What is 7 * 8?", "easy", "logical"),
    ("How many days are in a leap year?", "easy", "logical"),
    ("A train travels 300 km in 4 hours. What is its average speed?", "easy", "logical"),

    # medium + logical
    ("Calculate the compound interest on 5000 at 8% for 3 years", "medium", "logical"),
    ("Solve 3x + 7 = 22", "medium", "logical"),
    ("Find the probability of getting two heads when tossing two coins", "medium", "logical"),
    ("Write a Python function to reverse a string", "medium", "logical"),
    ("Convert 5 km to metres and explain the steps", "medium", "logical"),

    # hard + logical
    ("Debug this code step by step and explain why it fails: def avg(nums): return sum(nums)/len(nums) print(avg([]))", "hard", "logical"),
    ("Prove that the square root of 2 is irrational", "hard", "logical"),
    ("Optimize this SQL query: SELECT * FROM orders WHERE YEAR(date)=2024", "hard", "logical"),
    ("Derive the formula for the area of a circle using integration step by step", "hard", "logical"),
    ("Design an algorithm to detect a cycle in a linked list and analyze its time complexity", "hard", "logical"),
]

diff_ok = kind_ok = both_ok = 0
mistakes = []

for question, want_diff, want_kind in TESTS:
    r = route_prompt(question)
    d_ok = r["difficulty"] == want_diff
    k_ok = r["kind"] == want_kind
    diff_ok += d_ok
    kind_ok += k_ok
    both_ok += d_ok and k_ok
    if not (d_ok and k_ok):
        mistakes.append((question, f"{want_diff} + {want_kind}", r["route"], r["score"]))

n = len(TESTS)
print("=" * 70)
print(f"Questions tested : {n}")
print(f"Difficulty right : {diff_ok}/{n}  ({diff_ok / n * 100:.0f}%)")
print(f"Kind right       : {kind_ok}/{n}  ({kind_ok / n * 100:.0f}%)")
print(f"Both right       : {both_ok}/{n}  ({both_ok / n * 100:.0f}%)")
print("=" * 70)
print("MISTAKES:")
for q, want, got, score in mistakes:
    print(f"- {q[:60]}")
    print(f"    expected: {want:<22} got: {got}  (score {score})")