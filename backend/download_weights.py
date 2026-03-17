"""Download model weights from HuggingFace Hub."""

from huggingface_hub import hf_hub_download
from pathlib import Path

REPO_ID = "lamooon/muse-weights"
WEIGHTS_DIR = Path(__file__).parent / "ml_models" / "prod" / "weights"

WEIGHT_FILES = [
    "bass_v2.pth",
    "drums_v2.2.pt",
    "drums.safetensors",  # v1 fallback
]


def download_weights():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    for filename in WEIGHT_FILES:
        dest = WEIGHTS_DIR / filename
        if dest.exists():
            print(f"  Already exists: {filename}")
            continue

        print(f"  Downloading {filename}...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=str(WEIGHTS_DIR),
        )
        print(f"  Done: {filename}")


if __name__ == "__main__":
    print(f"Downloading weights from {REPO_ID}...")
    download_weights()
    print("All weights ready.")
