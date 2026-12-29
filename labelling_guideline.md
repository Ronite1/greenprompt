# GreenPrompt – Labelling Guideline (v2)

Every prompt gets two labels: **kind** (theoretical / logical) and **difficulty** (easy / medium / hard).
Together they give one of 6 routes.

## Step 1 – Kind
Does a correct answer need you to **calculate a number, write or fix code, or do a formal proof**?
- Yes → **logical**
- No → **theoretical**

Tips, guides, advice, explanations, lists, opinions and creative writing are **theoretical**.
"How many / how much" is logical **only if it must be computed**; a known fact is theoretical.

## Step 2a – Difficulty for THEORETICAL (length of the ideal answer)
| Level | Rule | Hint words |
|---|---|---|
| easy | answered in 2 sentences or fewer, or a plain list of names | what is, who is, when, where, define, name |
| medium | one paragraph, a list where each item needs a reason, or short writing | explain, describe, why, how does, tips, steps, ways to, difference between, letter, email, short story, short essay |
| hard | several paragraphs, an essay, or explicitly compare / evaluate / argue | essay, compare and contrast, critically, evaluate, analyse, in depth, detailed, comprehensive, implications, ethical, both sides |

## Step 2b – Difficulty for LOGICAL (number of steps)
| Level | Rule | Examples |
|---|---|---|
| easy | one single operation | one sum, one percentage, one conversion |
| medium | 2–4 steps, or a standard short program (< ~15 lines) | word problems, averages, discount, linear equations, simple probability, reverse/sort/count functions |
| hard | 5+ steps, a proof, a clever insight, debugging, or efficient algorithm design | competition maths, prove/derive, dynamic programming, optimisation |

## Step 3 – Tie-breakers
1. **Explicit length words win:** "briefly / in one line" → easy; "short essay" → medium; "detailed / in depth / essay" → hard.
2. Ignore numbers that are not needed for the answer.
3. A plain list is easy; a list where each item needs a reason is medium.
4. If still unsure between two levels → **medium**.

## Skip rule
Remove prompts that are not usable requests: greetings only, incomplete messages,
gibberish, role-play continuations, questions to the assistant about itself, or non-English.

## How the data was labelled
| Data | Labelled by |
|---|---|
| GSM8K, MBPP, MATH Level 5 | dataset source (trusted) |
| SVAMP, MATH Level 1–2, Dolly, OpenAssistant | big model (gpt-oss-120b) following this guideline |
| Corrections | auto-hard rule (tie-breaker 1) + ~20 hand fixes + skip list (`build_dataset.py`) |
| Fair 56 (dev) and final test (62) | human (A A RONITH), final label |

## Data splits
| Split | Size | Use |
|---|---|---|
| train.csv | 675 (incl. 40 AI-written hard+theoretical, train only) | training |
| test.csv | 272 | development – stratified 30% of real prompts |
| fresh_test.py | 56 | development – human labels |
| final_test.csv | 62 | held-out final test – scores only, never tuned on |

Automatic checks: no train/test overlap, no fair-test or final-test leak, no AI prompts in any test.