
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import f1_score
from transformers import AutoModel

# ============================================================
# CONFIG
# ============================================================
# MERT uses 24kHz
SAMPLE_RATE = 24000
# Target frame rate for labels (10ms)
TARGET_FRAME_RATE = 100
# Num classes
NUM_CLASSES = 9
# Max seconds (matches curation)
MAX_SECONDS = 3.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_SECONDS)
MAX_FRAMES = int(MAX_SECONDS * TARGET_FRAME_RATE)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# UTILS
# ============================================================
def compute_pos_weights(h5_path, smoothing=1.0):
    print("Computing class weights from dataset...")
    with h5py.File(h5_path, "r") as f:
        # Use first 10000 samples to estimate if too large
        N = f["onsets"].shape[0]
        limit = min(N, 10000)
        labels = f["onsets"][:limit]
    
    pos_counts = labels.sum(axis=(0, 1))
    neg_counts = (labels.shape[0] * labels.shape[1]) - pos_counts
    
    pos_weights = (neg_counts + smoothing) / (pos_counts + smoothing)
    pos_weights = pos_weights / pos_weights.mean()
    
    return torch.tensor(pos_weights, dtype=torch.float32)

def compute_onset_labels(frame_labels, threshold=0.5):
    # If using sustain labels, we need to extract onsets.
    # But our new pipeline provides ONSETS directly in 'onsets' dataset.
    # This function is kept if we need to derive onsets from frames, 
    # but for v2 we use the provided onsets directly.
    return (frame_labels > threshold).float()

# ============================================================
# DATASET
# ============================================================
class DrumDatasetV2(Dataset):
    """
    H5 layout from curate_drum_robust.py:
      audio  -> (N, 72000) for 3s @ 24k
      onsets -> (N, 300, 9) for 3s @ 100Hz
    """
    def __init__(self, h5_path):
        self.h5_path = h5_path
        with h5py.File(h5_path, "r") as f:
            self.length = f["audio"].shape[0]
            print(f"\nDataset loaded from {h5_path}")
            print(f"  Samples: {self.length}")
            print(f"  Audio Shape: {f['audio'].shape}")
            print(f"  Label Shape: {f['onsets'].shape}")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r") as f:
            audio = torch.from_numpy(f["audio"][idx]).float()
            # We use 'onsets' as the primary label for training
            labels = torch.from_numpy(f["onsets"][idx]).float()

        # Augment: Random Gain
        if np.random.rand() < 0.5:
             gain = np.random.uniform(0.8, 1.2)
             audio = audio * gain

        return audio, labels

# ============================================================
# MODEL: MERT-based
# ============================================================
class DrumMERTModel(nn.Module):
    def __init__(self, model_name="m-a-p/MERT-v1-95M", num_classes=9, freeze_layers=0):
        super().__init__()
        
        print(f"Loading MERT: {model_name} ...")
        self.mert = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        
        # MERT / HuBERT outputs
        # feature_dim is usually 768 for base
        self.hidden_size = self.mert.config.hidden_size
        
        # Freeze initial layers if requested
        if freeze_layers > 0:
            for param in self.mert.parameters():
                param.requires_grad = False
            print("Frozen MERT encoder completely (feature extraction mode).")
        
        # Downstream head
        # MERT output rate is 75Hz (layer specific) or 50Hz. 
        # We need to upsample to 100Hz.
        # Bi-GRU Context
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        
        # 256*2 = 512
        self.onset_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, audio):
        # audio: (B, T_samples)
        
        # MERT expects attention mask usually? 
        # For fixed length segments without padding, we can skip mask or provide ones.
        outputs = self.mert(audio, output_hidden_states=True)
        
        # Use last hidden state
        # (B, T_frames, 768)
        x = outputs.last_hidden_state
        
        # Upsample to target 100Hz
        # Current rate: ~75Hz for 24k audio input (320 stride) -> 24000/320 = 75
        # We want 100Hz.
        
        # Permute for interpolation
        x = x.permute(0, 2, 1) # (B, C, T)
        
        # Interpolate
        # We target MAX_FRAMES (300 for 3s)
        x = F.interpolate(x, size=MAX_FRAMES, mode='linear', align_corners=False)
        
        # Permute back
        x = x.permute(0, 2, 1) # (B, T, C)
        
        # Context
        x, _ = self.gru(x)
        
        # Head
        logits = self.onset_head(x)
        
        return logits, None # No separate frame head for now, just onset

# ============================================================
# TRAINING
# ============================================================
def train(args):
    dataset = DrumDatasetV2(args.h5)
    
    # Splits
    train_len = int(0.9 * len(dataset))
    val_len = len(dataset) - train_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    
    # Model
    model = DrumMERTModel(num_classes=NUM_CLASSES, freeze_layers=1 if args.freeze_encoder else 0).to(DEVICE)
    
    # Optimization
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=compute_pos_weights(args.h5).to(DEVICE))
    
    scaler = torch.amp.GradScaler('cuda') if DEVICE == 'cuda' else None
    
    best_f1 = 0.0
    
    print(f"Starting training on {DEVICE}...")
    
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0
        
        for audio, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
            audio, labels = audio.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=(scaler is not None)):
                logits, _ = model(audio)
                loss = criterion(logits, labels)
            
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
                
            total_loss += loss.item()
            
        # Validation
        val_f1 = validate(model, val_loader)
        print(f"Epoch {epoch}: Loss {total_loss/len(train_loader):.4f} | Val F1 {val_f1:.4f}")
        
        # Save
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), f"{args.checkpoint_dir}/best_drum_mert.pth")
            print("Saved Best.")

def validate(model, loader):
    model.eval()
    all_preds = []
    all_targs = []
    
    with torch.no_grad():
        for audio, labels in loader:
            audio = audio.to(DEVICE)
            logits, _ = model(audio)
            preds = (torch.sigmoid(logits) > 0.5).float().cpu()
            
            all_preds.append(preds.numpy().flatten())
            all_targs.append(labels.numpy().flatten())
            
    return f1_score(np.concatenate(all_targs), np.concatenate(all_preds), average='binary')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_v2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze_encoder", action="store_true")
    
    args = parser.parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    train(args)
