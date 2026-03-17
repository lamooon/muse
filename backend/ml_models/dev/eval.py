import torch
import os
from safetensors.torch import load_file

# Define the file paths based on your screenshot
files = {
    "Bass": "bass_sota.pth",
    "Drums": "drums.safetensors",
    "Vocals": "vocals.pt"
}

print(f"{'='*60}")
print(f"{'MODEL':<10} | {'STATUS':<15} | {'METRICS FOUND'}")
print(f"{'='*60}")

for model_name, filename in files.items():
    if not os.path.exists(filename):
        print(f"{model_name:<10} | {'MISSING':<15} | File not found: {filename}")
        continue

    try:
        # ---------------------------------------------------------
        # 1. Handle .safetensors (Drums)
        # ---------------------------------------------------------
        if filename.endswith(".safetensors"):
            # Safetensors usually only stores weights, but your training script
            # saves a sidecar file named "_metadata.pth" for stats.
            metadata_path = filename.replace(".safetensors", "_metadata.pth")
            
            if os.path.exists(metadata_path):
                data = torch.load(metadata_path, map_location='cpu')
                metrics = []
                if "val_frame_f1" in data: metrics.append(f"Frame F1: {data['val_frame_f1']:.4f}")
                if "val_onset_f1" in data: metrics.append(f"Onset F1: {data['val_onset_f1']:.4f}")
                if "val_loss" in data:     metrics.append(f"Loss: {data['val_loss']:.4f}")
                
                print(f"{model_name:<10} | {'SUCCESS':<15} | {', '.join(metrics)}")
            else:
                print(f"{model_name:<10} | {'PARTIAL':<15} | Weights found, but metadata file ({metadata_path}) is missing.")

        # ---------------------------------------------------------
        # 2. Handle .pth / .pt (Bass and Vocals)
        # ---------------------------------------------------------
        else:
            # Load the file
            data = torch.load(filename, map_location='cpu')
            
            # Check Bass structure (based on bass_train_sota.py)
            if model_name == "Bass":
                if "metrics" in data:
                    m = data["metrics"]
                    metrics = []
                    if "onset_f1" in m: metrics.append(f"Onset F1: {m['onset_f1']:.4f}")
                    if "frame_f1" in m: metrics.append(f"Frame F1: {m['frame_f1']:.4f}")
                    print(f"{model_name:<10} | {'SUCCESS':<15} | {', '.join(metrics)}")
                else:
                    print(f"{model_name:<10} | {'NO STATS':<15} | Keys found: {list(data.keys())}")

            # Check Vocals structure (based on vocal_train_sota.py)
            elif model_name == "Vocals":
                # The vocal script saves 'best_rpa' and 'best_val_loss' at the top level
                metrics = []
                if "best_rpa" in data: metrics.append(f"RPA (Pitch Acc): {data['best_rpa']:.4f}")
                if "best_val_loss" in data: metrics.append(f"Val Loss: {data['best_val_loss']:.4f}")
                
                if metrics:
                    print(f"{model_name:<10} | {'SUCCESS':<15} | {', '.join(metrics)}")
                else:
                    print(f"{model_name:<10} | {'NO STATS':<15} | Keys found: {list(data.keys())}")

    except Exception as e:
        print(f"{model_name:<10} | {'ERROR':<15} | {str(e)[:50]}...")

print(f"{'='*60}")