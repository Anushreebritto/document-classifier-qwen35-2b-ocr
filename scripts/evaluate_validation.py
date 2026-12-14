
import json
import csv
import re
from pathlib import Path
from collections import Counter

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"
ADAPTER_PATH = "outputs/lora-ocr-100"
DATA_FILE = Path("data/validation.jsonl")
OUTPUT_DIR = Path("evaluation")
OUTPUT_DIR.mkdir(exist_ok=True)

LABELS = [
    "advertisement",
    "budget",
    "email",
    "form",
    "invoice",
    "letter",
    "memo",
    "presentation",
    "questionnaire",
    "resume",
    "scientific_publication",
    "scientific_report",
]

# Load validation records
with open(DATA_FILE, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

print("Validation samples:", len(records))

# Load base model and trained adapter
print("\nLoading Qwen3.5-2B with trained adapter...")
model, processor = load(
    MODEL_ID,
    adapter_path=ADAPTER_PATH
)
config = load_config(MODEL_ID)

print("Model and adapter loaded successfully.")

results = []

def extract_prediction(text):
    text = str(text).strip().lower()
    text = text.replace("`", "").strip()

    # Prefer an exact category response
    if text in LABELS:
        return text

    # Otherwise look for a category in the response
    matches = [
        label for label in LABELS
        if re.search(
            r"(?<![a-z0-9_])" + re.escape(label) + r"(?![a-z0-9_])",
            text
        )
    ]

    if len(matches) == 1:
        return matches[0]

    return "invalid"


# Run predictions
for index, sample in enumerate(records, start=1):

    image_path = Path("data") / sample["images"][0]

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    prompt = sample["messages"][0]["content"]
    actual = sample["messages"][1]["content"].strip().lower()

    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt,
        num_images=1
    )

    response = generate(
        model,
        processor,
        formatted_prompt,
        [str(image_path)],
        max_tokens=50,
        temperature=0.0
    )

    raw_output = (
        response.text
        if hasattr(response, "text")
        else str(response)
    )

    predicted = extract_prediction(raw_output)
    correct = predicted == actual

    results.append({
        "image": str(image_path),
        "actual": actual,
        "predicted": predicted,
        "correct": correct,
        "raw_output": raw_output
    })

    if index % 10 == 0 or index == len(records):
        print(
            f"Processed {index}/{len(records)} | "
            f"Correct so far: {sum(r['correct'] for r in results)}"
        )


# Calculate accuracy
total = len(results)
correct_count = sum(r["correct"] for r in results)
invalid_count = sum(r["predicted"] == "invalid" for r in results)
accuracy = correct_count / total * 100 if total else 0

# Confusion matrix
matrix = {
    actual: {pred: 0 for pred in LABELS}
    for actual in LABELS
}

for r in results:
    if r["actual"] in matrix and r["predicted"] in LABELS:
        matrix[r["actual"]][r["predicted"]] += 1

# Save predictions
with open(OUTPUT_DIR / "validation_predictions.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image", "actual", "predicted", "correct", "raw_output"]
    )
    writer.writeheader()
    writer.writerows(results)

# Save confusion matrix
with open(OUTPUT_DIR / "validation_confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["actual/predicted"] + LABELS)

    for actual in LABELS:
        writer.writerow(
            [actual] + [matrix[actual][pred] for pred in LABELS]
        )

# Classification report
report_lines = []

for label in LABELS:
    tp = matrix[label][label]
    support = sum(1 for r in results if r["actual"] == label)
    predicted_count = sum(
        1 for r in results if r["predicted"] == label
    )

    precision = tp / predicted_count if predicted_count else 0
    recall = tp / support if support else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    report_lines.append(
        f"{label:25} "
        f"{precision:.4f}  {recall:.4f}  {f1:.4f}  {support}"
    )

report = "\n".join(report_lines)

summary = f"""
VALIDATION EVALUATION
Model: {MODEL_ID}
Adapter: {ADAPTER_PATH}

Total samples: {total}
Correct predictions: {correct_count}
Incorrect predictions: {total - correct_count}
Invalid predictions: {invalid_count}
Document classification accuracy: {accuracy:.2f}%

CLASSIFICATION REPORT
Class                     Precision  Recall  F1-score  Support
{report}
"""

print(summary)

with open(OUTPUT_DIR / "validation_report.txt", "w", encoding="utf-8") as f:
    f.write(summary)

print("\nSaved evaluation files:")
print("evaluation/validation_predictions.csv")
print("evaluation/validation_confusion_matrix.csv")
print("evaluation/validation_report.txt")
