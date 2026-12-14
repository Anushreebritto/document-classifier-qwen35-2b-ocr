
import json
from pathlib import Path

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"

# Read one dataset sample
with open("data/train.jsonl", "r", encoding="utf-8") as f:
    sample = json.loads(f.readline())

image_path = Path("data") / sample["images"][0]

prompt = sample["messages"][0]["content"]
expected_label = sample["messages"][1]["content"]

print("Expected label:", expected_label)
print("Image:", image_path)
print("Image exists:", image_path.exists())

if not image_path.exists():
    raise FileNotFoundError(image_path)

# Load model and configuration
model, processor = load(MODEL_ID)
config = load_config(MODEL_ID)

# Format prompt for Qwen3.5 vision input
formatted_prompt = apply_chat_template(
    processor,
    config,
    prompt,
    num_images=1
)

# Run image + OCR text inference
result = generate(
    model,
    processor,
    formatted_prompt,
    [str(image_path)],
    max_tokens=50,
    temperature=0.0
)

print("\nMODEL RESPONSE:")
print(result.text if hasattr(result, "text") else result)
