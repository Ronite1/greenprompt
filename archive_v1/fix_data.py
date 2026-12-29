import csv

# Questions whose label was wrong -> correct (difficulty, kind)
RELABEL = {
    # facts, not maths -> easy + theoretical
    "Can you tell me the boiling point of water in Celsius?": ("easy", "theoretical"),
    "Do you know the capital city of France?": ("easy", "theoretical"),
    "Tell me the number of planets in our solar system.": ("easy", "theoretical"),
    "Is the chemical symbol for gold Au?": ("easy", "theoretical"),
    "Do you know the year the Declaration of Independence was signed?": ("easy", "theoretical"),
    "Tell me the atomic number of carbon.": ("easy", "theoretical"),
    "Is the Earth the third planet from the Sun?": ("easy", "theoretical"),
    "How many sides does a hexagon have?": ("easy", "theoretical"),
    "What is the sum of the angles in a triangle?": ("easy", "theoretical"),

    # explanations, not calculations -> medium + theoretical
    "Explain why the sky appears blue during the day but turns reddish at sunset.": ("medium", "theoretical"),
    "Describe the main causes of the French Revolution in three concise bullet points.": ("medium", "theoretical"),
    "Provide a brief overview of how photosynthesis converts light energy into chemical energy.": ("medium", "theoretical"),
    "Explain the principle of superposition in quantum mechanics in layman's terms.": ("medium", "theoretical"),
    "Can you list three major differences between IPv4 and IPv6?": ("medium", "theoretical"),
    "What factors contributed to the fall of the Roman Empire?": ("medium", "theoretical"),
    "Explain how a refrigerator uses a refrigerant to remove heat from its interior.": ("medium", "theoretical"),
    "Explain the significance of the Magna Carta in the development of constitutional law.": ("medium", "theoretical"),
    "Describe how the process of osmosis works in plant cells.": ("medium", "theoretical"),
    "Why is diversification important in an investment portfolio?": ("medium", "theoretical"),
    "What is the difference between a primary key and a foreign key in relational databases?": ("medium", "theoretical"),
    "Why does water expand when it freezes, and how does this affect pipes in cold climates?": ("medium", "theoretical"),
    "Why does adding salt to ice melt it faster, and how is this used in winter road maintenance?": ("medium", "theoretical"),
}

# Questions to remove (too close to a test question)
REMOVE = {
    "How many days are there in a leap year?",
}

with open("training_data.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

relabelled = removed = 0
clean = []
for row in rows:
    q = row["prompt"].strip()
    if q in REMOVE:
        removed += 1
        continue
    if q in RELABEL:
        row["difficulty"], row["kind"] = RELABEL[q]
        relabelled += 1
    row["prompt"] = q.replace("Mona Mona Lisa", "Mona Lisa")
    clean.append(row)

with open("training_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["prompt", "difficulty", "kind"])
    writer.writeheader()
    writer.writerows(clean)

print(f"Relabelled: {relabelled} (expected {len(RELABEL)})")
print(f"Removed:    {removed} (expected {len(REMOVE)})")
print(f"Total rows now: {len(clean)}")

# Show how many questions are in each route now
counts = {}
for row in clean:
    key = f"{row['difficulty']} + {row['kind']}"
    counts[key] = counts.get(key, 0) + 1
print("\nQuestions per route:")
for k, v in sorted(counts.items()):
    print(f"  {k:<22} {v}")