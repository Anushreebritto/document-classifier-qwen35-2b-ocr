
from mlx_vlm import load

MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"
ADAPTER_PATH = "outputs/lora-ocr-100"

print("Loading base model and trained LoRA adapter...")

model, processor = load(
    MODEL_ID,
    adapter_path=ADAPTER_PATH
)

print("\nSUCCESS: Base model and LoRA adapter loaded.")
print("Model:", type(model).__name__)
print("Processor:", type(processor).__name__)
