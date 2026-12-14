
import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data")

for split in ["train", "validation", "test"]:
    file_path = DATA_DIR / f"{split}.jsonl"

    labels = Counter()
    errors = []

    with open(file_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    for i, record in enumerate(records):
        if not record.get("images") or len(record["messages"]) < 2:
            errors.append(f"Invalid record: {i}")
            continue

        image_path = DATA_DIR / record["images"][0]

        if not image_path.exists():
            errors.append(f"Missing image: {image_path}")

        label = record["messages"][-1]["content"].strip()
        labels[label] += 1

    print(f"\n{split.upper()}")
    print("Records:", len(records))
    print("Classes:", len(labels))
    print("Class distribution:", dict(labels))
    print("Errors:", len(errors))

    if errors:
        print(errors[:5])
        raise SystemExit("Dataset verification failed.")

print("\nAll dataset checks passed.")
