import webdataset as wds
import torch
import numpy as np
from torch.utils.data import DataLoader

# Configuration matches curate_drum_v2.1.py
expected_audio_samples = 128000 # 8.0s * 16,000Hz
expected_frames = 800           # 8.0s * 100Hz
expected_classes = 9            # 9 drum classes

def verify_dataset(shard_url_pattern, num_samples=5):
    print(f"Loading WebDataset from: {shard_url_pattern}")
    
    # 1. Create a WebDataset instance
    dataset = wds.WebDataset(shard_url_pattern).decode()
    
    # 2. Extract out the raw numpy arrays that convert_npz_to_wds.py saved
    # We use `.rename()` or just tuple unpacking based on the extensions
    dataset = dataset.to_tuple("audio.npy", "onsets.npy", "frames.npy")
    
    # 3. Create a DataLoader (batch size 1 for testing)
    dataloader = DataLoader(dataset, batch_size=1, num_workers=0)
    
    print("\nVerifying samples...")
    print("-" * 50)
    
    valid_count = 0
    total_samples = 0
    
    for i, (audio, onsets, frames) in enumerate(dataloader):
        total_samples += 1
        
        # Squeeze out the batch dimension since we used batch_size=1
        audio = audio.squeeze(0).numpy()
        onsets = onsets.squeeze(0).numpy()
        frames = frames.squeeze(0).numpy()
        
        # Validation checks
        audio_ok = audio.shape == (expected_audio_samples,)
        onsets_ok = onsets.shape == (expected_frames, expected_classes)
        frames_ok = frames.shape == (expected_frames, expected_classes)
        
        # Print the first few samples specifically as requested
        if i < num_samples:
            print(f"Sample {i+1}:")
            print(f"  - Audio shape:  {audio.shape} | Expected: ({expected_audio_samples},) -> {'✅' if audio_ok else '❌'}")
            print(f"  - Onsets shape: {onsets.shape}    | Expected: ({expected_frames}, {expected_classes})   -> {'✅' if onsets_ok else '❌'}")
            print(f"  - Frames shape: {frames.shape}    | Expected: ({expected_frames}, {expected_classes})   -> {'✅' if frames_ok else '❌'}")
            print(f"  - Data types:   {audio.dtype}, {onsets.dtype}")
            # Ensure not all zeros (unless silence segment, but onset sum > 0.5 was enforced)
            onset_sum = onsets.sum()
            print(f"  - Onset Sum:    {onset_sum:.2f} (Should be > 0.5 based on curate_drum.py)")
            print("-" * 50)
            
        if audio_ok and onsets_ok and frames_ok and onset_sum > 0.5:
            valid_count += 1
            
        # Stop after testing 100 samples to keep it brief
        if i >= 99:
            break
            
    print(f"\nVerification Complete for first {total_samples} samples.")
    print(f"Valid Samples: {valid_count}/{total_samples}")
    
    if valid_count == total_samples:
        print("\n✅ SUCCESS: The WebDataset shards perfectly match the curate_drum_v2.1.py shapes!")
    else:
        print("\n❌ WARNING: Some samples did not match the expected shapes or criteria.")

if __name__ == "__main__":
    shard_pattern = "/Users/leehamin/dataset/wds_drum_shards/curated_v2.1/drum_part_{0001..0003}.tar"
    verify_dataset(shard_pattern, num_samples=3)
