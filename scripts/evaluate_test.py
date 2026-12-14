
import json
import csv
import re
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"

ADAPTER_PATH = (
    "outputs/lora-ocr-100/0000900_weights.safetensors"
)

DATA_FILE = Path("data/test.jsonl")
OUTPUT_DIR = Path("evaluation/test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    "scientific_report"
]


def extract_prediction(text):
    text = str(text).strip().lower().replace("`", "")

    if text in LABELS:
        return text

    matches = [
        label for label in LABELS
        if re.search(
            r"(?<![a-z0-9_])" + re.escape(label) +
            r"(?![a-z0-9_])",
            text
        )
    ]

    return matches[0] if len(matches) == 1 else "invalid"


# Read test dataset
with open(DATA_FILE, "r", encoding="utf-8") as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print("Test samples:", len(records))
print("Loading selected checkpoint...")

# Load base model and selected adapter
model, processor = load(
    MODEL_ID,
    adapter_path=ADAPTER_PATH
)

config = load_config(MODEL_ID)

print("Model loaded successfully.")
print("Starting test evaluation...\n")

actual_labels = []
predicted_labels = []
prediction_rows = []

for index, sample in enumerate(records, start=1):

    image_path = Path("data") / sample["images"][0]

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

    actual_labels.append(actual)
    predicted_labels.append(predicted)

    prediction_rows.append({
        "image": str(image_path),
        "actual": actual,
        "predicted": predicted,
        "correct": predicted == actual,
        "raw_output": raw_output
    })

    if index % 10 == 0:
        correct_so_far = sum(
            a == p
            for a, p in zip(actual_labels, predicted_labels)
        )

        print(
            f"{index}/{len(records)} processed | "
            f"Accuracy: "
            f"{correct_so_far / index * 100:.2f}%"
        )


# Calculate final metrics
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=LABELS,
    target_names=LABELS,
    zero_division=0,
    digits=4
)

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=LABELS
)

correct = sum(
    a == p
    for a, p in zip(actual_labels, predicted_labels)
)

invalid = predicted_labels.count("invalid")


# Save individual predictions
with open(
    OUTPUT_DIR / "test_predictions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "actual",
            "predicted",
            "correct",
            "raw_output"
        ]
    )
    writer.writeheader()
    writer.writerows(prediction_rows)


# Save confusion matrix
with open(
    OUTPUT_DIR / "test_confusion_matrix.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow(["Actual / Predicted"] + LABELS)

    for label, row in zip(LABELS, matrix):
        writer.writerow([label] + row.tolist())


# Save evaluation report
report_text = f"""
FINAL TEST EVALUATION

Model: {MODEL_ID}
Adapter: {ADAPTER_PATH}

Total samples: {len(records)}
Correct predictions: {correct}
Incorrect predictions: {len(records) - correct}
Invalid predictions: {invalid}

Document Classification Accuracy: {accuracy * 100:.2f}%

CLASSIFICATION REPORT

{report}
"""

with open(
    OUTPUT_DIR / "test_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report_text)


print("\n========== FINAL TEST RESULTS ==========")
print(f"Total samples: {len(records)}")
print(f"Correct: {correct}")
print(f"Incorrect: {len(records) - correct}")
print(f"Invalid: {invalid}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print(report)

print("\nSaved evaluation files in:", OUTPUT_DIR)
