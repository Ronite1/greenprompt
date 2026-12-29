import re
import math

HARD_PHRASES = [
    "compare and contrast", "in depth", "in-depth", "in great detail", "implications",
    "for and against", "both sides", "ethical", "morally", "critically",
    "comprehensive", "analyse", "analyze", "evaluate", "prove", "derive",
]
SHORT_PHRASES = ["short", "brief", "one line", "in a sentence", "few sentences",
                 "simple terms", "quick"]
WRITING_TASKS = ["essay", "story", "letter", "poem", "paragraph", "email",
                 "article", "report", "speech", "summary"]
LOGIC_WORDS = ["calculate", "compute", "solve", "how many", "how much", "find",
               "probability", "percent", "average", "total", "remainder", "sum"]
CODE_SIGNS = ["def ", "class ", "import ", "select ", "{", "}", "();", "print(",
              "function", "python", "code", "sql", "regex"]

def extra_features(prompt):
    """10 simple numbers that describe the SIZE of a prompt (0 to 1 each)."""
    text = " ".join(prompt.lower().split())
    words = len(text.split())
    numbers = len(re.findall(r"\d+(?:\.\d+)?", text))
    return [
        min(math.log1p(words) / 5, 1.0),
        min(numbers, 10) / 10,
        1.0 if ("$" in prompt or "\\" in prompt) else 0.0,
        1.0 if any(s in text for s in CODE_SIGNS) else 0.0,
        min(prompt.count("?"), 5) / 5,
        1.0 if any(h in text for h in HARD_PHRASES) else 0.0,
        1.0 if any(s in text for s in SHORT_PHRASES) else 0.0,
        1.0 if any(w in text for w in WRITING_TASKS) else 0.0,
        min(sum(w in text for w in LOGIC_WORDS), 5) / 5,
        1.0 if re.search(r"\d+\s*[\+\-\*/%\^=]\s*\d+", text) else 0.0,
    ]

def pick_level(classes, probs, threshold):
    """Cautious decision: say 'easy' only if easy is at least `threshold` likely, etc."""
    p = dict(zip(classes, probs))
    if p["easy"] >= threshold:
        return "easy"
    if p["easy"] + p["medium"] >= threshold:
        return "medium"
    return "hard"