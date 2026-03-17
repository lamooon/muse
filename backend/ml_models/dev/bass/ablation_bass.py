import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import librosa
import pretty_midi
import soundfile as sf
from tqdm import tqdm
from sklearn.metrics import f1_score
from transformers import Wav2Vec2Model

torch.set_num_threads(1)

# Use architectures from current codebase
from ml_models.inference import BassTranscriberSOTA

# -----------------------------------------------------------------------------
# HCQT Only Model Architecture (from bass_train_hcqt.py)
# -----------------------------------------------------------------------------
class BassTranscriberHCQTOnly(nn.Module):
    def __init__(self, n_harmonics=4, n_bins=72, n_midi_bins=40):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(n_harmonics, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        )
        self.lstm = nn.LSTM(
            input_size=32 * (n_bins // 4),
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )
        self.fc = nn.Linear(512, n_midi_bins)

    def forward(self, x):
        # x: [B, H, T, F]
        x = self.cnn(x)
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, -1)
        x, _ = self.lstm(x)
        return self.fc(x)

# -----------------------------------------------------------------------------
# Dataset Helper
# -----------------------------------------------------------------------------
class AblationDataset(Dataset):
    def __init__(self, data_dir, limit=10):
        import glob
        self.pairs = []
        files = sorted(glob.glob(os.path.join(data_dir, "*.flac")))[:limit]
        for af in files:
            mf = af.replace(".flac", ".mid")
            if os.path.exists(mf):
                self.pairs.append((af, mf))
        
    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        audio_path, midi_path = self.pairs[idx]
        wav, sr = sf.read(audio_path)
        if wav.ndim > 1: wav = wav.mean(axis=1)
        
        # SOTA expects 16kHz
        wav_16k = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        
        # HCQT expects 22050Hz
        wav_22k = librosa.resample(wav, orig_sr=sr, target_sr=22050)
        
        # Compute HCQT (simplified for ablation test)
        hcqt = []
        for h in [1, 2, 3, 4]:
            cqt = librosa.cqt(wav_22k, sr=22050, hop_length=512, fmin=librosa.note_to_hz("E1")*h, n_bins=72)
            hcqt.append(np.abs(cqt))
        hcqt = np.log(np.stack(hcqt) + 1e-9)
        
        # Labels
        pm = pretty_midi.PrettyMIDI(midi_path)
        fps = 22050 / 512
        n_frames = hcqt.shape[1]
        labels = np.zeros((n_frames, 40), dtype=np.float32)
        for inst in pm.instruments:
            for note in inst.notes:
                start = int(note.start * fps)
                end = int(note.end * fps)
                pitch = note.pitch - 28 # E1 is 28
                if 0 <= pitch < 40 and start < n_frames:
                    labels[start:min(end, n_frames), pitch] = 1.0
                    
        return {
            "wav": torch.from_numpy(wav_16k).float(),
            "hcqt": torch.from_numpy(hcqt).float(),
            "labels": torch.from_numpy(labels).float()
        }

# -----------------------------------------------------------------------------
# Main Ablation Runner
# -----------------------------------------------------------------------------
def run_ablation():
    print("Initializing ablation...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ablation on {device}...")

    # 1. Load SOTA Model
    print("Loading SOTA model architecture...")
    sota_model = BassTranscriberSOTA(use_harmonic_branch=True).to(device)
    print("Loading WavLM encoder (this may take time)...")
    sota_model.load_wavlm() 
    print("Loading SOTA weights...")
    weights = torch.load("weights/bass_sota.pth", map_location=device, weights_only=False)
    state_dict = weights["model"] if "model" in weights else weights
    sota_model.load_state_dict({k.replace("module.", ""): v for k, v in state_dict.items()}, strict=False)
    sota_model.eval()

    # 2. Load HCQT Only Model
    hcqt_model = BassTranscriberHCQTOnly().to(device)
    hcqt_weights = torch.load("comparison_models/bass/hcqt_bass_model.pth", map_location=device, weights_only=False)
    hcqt_model.load_state_dict(hcqt_weights)
    hcqt_model.eval()

    # 3. Load Data
    test_dir = "bass_dataset_ready/test"
    dataset = AblationDataset(test_dir, limit=1)

    results = {
        "Full SOTA": [],
        "Ablate HCQT": [],
        "HCQT Only": []
    }

    print("Starting evaluation loop (direct, no DataLoader)...")
    with torch.no_grad():
        for i in range(len(dataset)):
            print(f"Processing sample {i+1}...")
            batch = dataset[i]
            wav = batch["wav"].unsqueeze(0).to(device)
            hcqt = batch["hcqt"].unsqueeze(0).to(device)
            y = batch["labels"].unsqueeze(0).to(device)
            
            # Case 1: Full SOTA
            print("  Evaluating Full SOTA...")
            o_sota, f_sota = sota_model(wav, hcqt)
            f_sota = F.interpolate(f_sota.transpose(1, 2), size=y.shape[1], mode='linear').transpose(1, 2)
            results["Full SOTA"].append(f1_score(y.cpu().numpy().flatten(), (torch.sigmoid(f_sota) > 0.5).cpu().numpy().flatten(), zero_division=0))
            
            # Case 2: Ablate HCQT (zeros in spectral branch)
            print("  Evaluating Ablate HCQT...")
            hcqt_zeros = torch.zeros_like(hcqt)
            o_abl, f_abl = sota_model(wav, hcqt_zeros)
            f_abl = F.interpolate(f_abl.transpose(1, 2), size=y.shape[1], mode='linear').transpose(1, 2)
            results["Ablate HCQT"].append(f1_score(y.cpu().numpy().flatten(), (torch.sigmoid(f_abl) > 0.5).cpu().numpy().flatten(), zero_division=0))
            
            # Case 3: HCQT Only
            print("  Evaluating HCQT Only Baseline...")
            f_hcqt = hcqt_model(hcqt)
            f_hcqt = F.interpolate(f_hcqt.transpose(1, 2), size=y.shape[1], mode='linear').transpose(1, 2)
            results["HCQT Only"].append(f1_score(y.cpu().numpy().flatten(), (torch.sigmoid(f_hcqt) > 0.5).cpu().numpy().flatten(), zero_division=0))

    print("\n" + "="*40)
    print(f"{'Case':<15} | {'Mean Frame F1':<15}")
    print("-" * 40)
    for case, scores in results.items():
        print(f"{case:<15} | {np.mean(scores):.4f}")
    print("="*40)

if __name__ == "__main__":
    run_ablation()
