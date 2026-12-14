
import json
import csv
import gc
import re
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"

ADAPTER_DIR = Path("outputs/lora-ocr-100")
DATA_FILE = Path("data/validation.jsonl")
OUTPUT_DIR = Path("evaluation/checkpoint_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = [
    "advertisement", "budget", "email", "form",
    "invoice", "letter", "memo", "presentation",
    "questionnaire", "resume",
    "scientific_publication", "scientific_report"
]

CHECKPOINTS = [
    ADAPTER_DIR / f"{step:07d}_weights.safetensors"
    for step in range(100, 1000, 100)
]

CHECKPOINTS.append(ADAPTER_DIR / "weights.safetensors")


def extract_prediction(text):
    text = str(text).strip().lower().replace("`", "")

    if text in LABELS:
        return text

    matches = [
        label for label in LABELS
        if re.search(
            r"(?<![a-z0-9_])" + re.escape(label) + r"(?![a-z0-9_])",
            text
        )
    ]

    return matches[0] if len(matches) == 1 else "invalid"


def evaluate_checkpoint(checkpoint, records, config):
    print(f"\nLoading: {checkpoint.name}")

    model, processor = load(
        MODEL_ID,
        adapter_path=str(checkpoint)
    )

    correct = 0
    invalid = 0
    predictions = []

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
        is_correct = predicted == actual

        correct += int(is_correct)
        invalid += int(predicted == "invalid")

        predictions.append({
            "image": str(image_path),
            "actual": actual,
            "predicted": predicted,
            "correct": is_correct,
            "raw_output": raw_output
        })

        if index % 20 == 0:
            print(
                f"  {index}/{len(records)} processed | "
                f"Accuracy so far: {correct / index * 100:.2f}%"
            )

    accuracy = correct / len(records) * 100

    # Save individual checkpoint predictions
    filename = checkpoint.stem

    with open(
        OUTPUT_DIR / f"{filename}_predictions.csv",
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image", "actual", "predicted",
                "correct", "raw_output"
            ]
        )
        writer.writeheader()
        writer.writerows(predictions)

    # Release model before loading next checkpoint
    del model, processor
    gc.collect()
    mx.clear_cache()

    return {
        "checkpoint": checkpoint.name,
        "correct": correct,
        "incorrect": len(records) - correct,
        "invalid": invalid,
        "accuracy": round(accuracy, 2)
    }


# Load validation data
with open(DATA_FILE, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

# Check all checkpoint files
missing = [str(p) for p in CHECKPOINTS if not p.exists()]

if missing:
    raise FileNotFoundError(
        "Missing checkpoints:\n" + "\n".join(missing)
    )

print("Validation samples:", len(records))
print("Checkpoints to evaluate:", len(CHECKPOINTS))

config = load_config(MODEL_ID)

summary = []

for checkpoint in CHECKPOINTS:
    result = evaluate_checkpoint(
        checkpoint,
        records,
        config
    )
    summary.append(result)

    print(
        f"Completed {checkpoint.name}: "
        f"{result['accuracy']:.2f}%"
    )

# Save comparison results
summary.sort(key=lambda x: x["accuracy"], reverse=True)

summary_file = OUTPUT_DIR / "checkpoint_comparison.csv"

with open(summary_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "checkpoint", "correct",
            "incorrect", "invalid", "accuracy"
        ]
    )
    writer.writeheader()
    writer.writerows(summary)

print("\n========== CHECKPOINT COMPARISON ==========")

for result in summary:
    print(
        f"{result['checkpoint']:30} "
        f"{result['accuracy']:6.2f}% "
        f"({result['correct']}/{len(records)})"
    )

print("\nBest checkpoint:", summary[0]["checkpoint"])
print("Best validation accuracy:", summary[0]["accuracy"], "%")
print("\nSaved:", summary_file)
