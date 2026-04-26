"""Download model weights from HuggingFace Hub.

Downloads custom-trained checkpoints from lamooon/prod, then pre-caches
pretrained encoders (MERT-95M) used by the vocal and drum models.
First run downloads ~1.5 GB total; subsequent runs are instant.
"""

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from pathlib import Path

REPO_ID = "lamooon/prod"
WEIGHTS_DIR = Path(__file__).parent / "ml_models" / "prod" / "weights"

# Required weights. Missing files here are treated as fatal.
WEIGHT_FILES = [
    "vocal.pt",
    "bass_onset.pt",
    "bass_pitch.pt",
    "drums.pt",
    "btc_model.pt",
]

# Optional weights. Missing files here are warned about and skipped so
# the downloader does not crash when a not-yet-uploaded experimental
# checkpoint is referenced.
OPTIONAL_WEIGHT_FILES = [
    "vocal_onset.pt",
]

# Pretrained encoders auto-downloaded by transformers on first model load.
# Pre-cache them here so startup isn't slow for the user.
PRETRAINED_ENCODERS = [
    "m-a-p/MERT-v1-95M",   # used by vocal + drum models (~380 MB)
    # MERT-330M no longer needed — bass v7 uses CQT (no pretrained encoder)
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

    for filename in OPTIONAL_WEIGHT_FILES:
        dest = WEIGHTS_DIR / filename
        if dest.exists():
            print(f"  Already exists (optional): {filename}")
            continue

        print(f"  Downloading optional {filename}...")
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                local_dir=str(WEIGHTS_DIR),
            )
            print(f"  Done: {filename}")
        except EntryNotFoundError:
            print(f"  Skipping (not on {REPO_ID}): {filename}")

    # Pre-cache pretrained encoders
    for encoder in PRETRAINED_ENCODERS:
        print(f"  Pre-caching {encoder}...")
        try:
            from transformers import AutoModel
            AutoModel.from_pretrained(encoder, trust_remote_code=True)
            print(f"  Done: {encoder}")
        except Exception as e:
            print(f"  Warning: failed to cache {encoder}: {e}")


if __name__ == "__main__":
    print(f"Downloading weights from {REPO_ID}...")
    download_weights()
    print("All weights ready.")
