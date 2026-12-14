import json
import shutil
from pathlib import Path
from collections import Counter

SOURCE_ROOT = Path("/Users/anushreebritto/document-classifier")
SOURCE_DATA = SOURCE_ROOT / "data" / "ocr_100"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = OUTPUT_DIR / "images"

SPLITS = {
    "train": "train.jsonl",
    "val": "val.jsonl",
    "test": "test.jsonl",
}

CLASSES = [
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

MAX_OCR_CHARS = 700

for split, filename in SPLITS.items():
    source_file = SOURCE_DATA / filename
    output_file = OUTPUT_DIR / (
        "validation.jsonl" if split == "val" else filename
    )

    if not source_file.exists():
        raise FileNotFoundError(f"Missing source file: {source_file}")

    records = []
    class_counts = Counter()

    with source_file.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            item = json.loads(line)

            original_image = Path(item["image"])
            if not original_image.exists():
                raise FileNotFoundError(
                    f"Missing image at {split}, line {line_number}: "
                    f"{original_image}"
                )

            label = item["label"]
            if label not in CLASSES:
                raise ValueError(f"Unexpected label: {label}")

            # Copy the image into this independent project.
            try:
                relative_source = original_image.relative_to(
                    SOURCE_ROOT / "data" / "subset_100"
                )
            except ValueError:
                raise ValueError(
                    f"Image is outside the expected dataset: {original_image}"
                )

            destination = IMAGE_DIR / relative_source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original_image, destination)

            relative_image = destination.relative_to(OUTPUT_DIR).as_posix()

            ocr_text = str(item.get("extracted_text", ""))[:MAX_OCR_CHARS]

            user_prompt = (
                "Classify this document into exactly one of these 12 categories: "
                + ", ".join(CLASSES)
                + ".\nUse both the document image and its OCR-extracted text.\n"
                + "OCR-extracted text:\n"
                + ocr_text
                + "\nReturn only the exact category name."
            )

            records.append({
                "images": [relative_image],
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": label},
                ],
            })

            class_counts[label] += 1

    with output_file.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n{split.upper()}: {len(records)} records")
    print(f"Saved: {output_file}")
    print("Class counts:", dict(sorted(class_counts.items())))

print("\nDataset preparation completed.")
print("Images copied into:", IMAGE_DIR)
