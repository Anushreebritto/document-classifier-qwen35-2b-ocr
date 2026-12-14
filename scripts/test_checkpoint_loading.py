
from mlx_vlm import load

MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"

CHECKPOINT = (
    "outputs/lora-ocr-100/0000100_weights.safetensors"
)

print("Loading checkpoint:", CHECKPOINT)

model, processor = load(
    MODEL_ID,
    adapter_path=CHECKPOINT
)

print("Checkpoint loaded successfully!")
