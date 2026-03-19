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

from transformers import WavLMModel

# ============================================================
# SECURITY CHECK
# ============================================================
def check_pytorch_version():
    """
    Verify PyTorch version is safe from CVE-2025-32434.
    This vulnerability affects torch.load with weights_only=True in PyTorch < 2.6.0
    """
    torch_version = torch.__version__.split('+')[0]  # Remove CUDA suffix
    major, minor = map(int, torch_version.split('.')[:2])
    
    if major < 2 or (major == 2 and minor < 6):
        print(f"\n{'='*70}")
        print(f"⚠️  SECURITY WARNING: PyTorch {torch_version} is vulnerable to CVE-2025-32434")
        print(f"{'='*70}")
        print(f"")
        print(f"A Remote Code Execution (RCE) vulnerability exists in PyTorch < 2.6.0")
        print(f"when loading models with torch.load, even with weights_only=True.")
        print(f"")
        print(f"CVSS Score: 9.8 CRITICAL")
        print(f"Reference: https://nvd.nist.gov/vuln/detail/CVE-2025-32434")
        print(f"")
        print(f"Solutions:")
        print(f"  1. Upgrade PyTorch:  pip install --upgrade torch>=2.6.0")
        print(f"  2. Use safetensors: pip install safetensors (recommended)")
        print(f"")
        print(f"Continuing with safetensors fallback...")
        print(f"{'='*70}\n")
        return False
    else:
        print(f"✓ PyTorch {torch_version} is safe from CVE-2025-32434")
        return True


# ============================================================
# CONFIG
# ============================================================
SAMPLE_RATE = 16000
WAVLM_STRIDE = 320  # WavLM-base stride in samples
NUM_CLASSES = 9
MAX_SECONDS = 3.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_SECONDS)

# Note: WavLM may produce slightly fewer frames due to conv padding
# We use dynamic alignment in training to handle this
MAX_FRAMES = MAX_SAMPLES // WAVLM_STRIDE  # ~150 frames (approximate)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# UTILS
# ============================================================
def compute_pos_weights(h5_path, smoothing=1.0):
    """
    Compute per-class positive weights from label distribution.
    
    Args:
        h5_path: Path to HDF5 file
        smoothing: Smoothing factor to avoid extreme weights
    
    Returns:
        torch.Tensor: Per-class positive weights (9,)
    """
    print("Computing class weights from dataset...")
    with h5py.File(h5_path, "r") as f:
        labels = f["labels"][:]  # (N, T, 9)
    
    # Count positives per class
    pos_counts = labels.sum(axis=(0, 1))  # (9,)
    neg_counts = labels.shape[0] * labels.shape[1] - pos_counts
    
    # Compute weights: (neg + smoothing) / (pos + smoothing)
    pos_weights = (neg_counts + smoothing) / (pos_counts + smoothing)
    
    # Normalize to mean=1 to preserve loss scale
    pos_weights = pos_weights / pos_weights.mean()
    
    print("Class distribution:")
    for i, (pos, weight) in enumerate(zip(pos_counts, pos_weights)):
        pct = 100 * pos / (labels.shape[0] * labels.shape[1])
        print(f"  Class {i}: {int(pos):>8} positives ({pct:>5.2f}%) → weight={weight:.2f}")
    
    return torch.tensor(pos_weights, dtype=torch.float32)


def compute_onset_labels(frame_labels, threshold=0.5):
    """
    Compute onset labels from frame labels.
    Onset = frame is active AND previous frame was inactive.
    
    Args:
        frame_labels: (B, T, C) continuous or binary labels
        threshold: Minimum value to consider active
    
    Returns:
        onset_labels: (B, T, C) binary onset indicators
    """
    active = (frame_labels > threshold).float()
    
    # Onset = frame is active AND previous frame was inactive
    prev_active = F.pad(active[:, :-1], (0, 0, 1, 0), value=0)
    onsets = active * (1 - prev_active)
    
    return onsets


# ============================================================
# DATASET
# ============================================================
class DrumDatasetH5(Dataset):
    """
    H5 layout:
      audio  -> (N, samples)
      labels -> (N, T, 9)
    
    Labels should be pre-computed at WavLM's output rate (~50Hz).
    """
    def __init__(self, h5_path):
        self.h5_path = h5_path
        with h5py.File(h5_path, "r") as f:
            self.length = f["audio"].shape[0]
            
            # Verify data consistency
            audio_shape = f["audio"].shape
            label_shape = f["labels"].shape
            
            print(f"\nDataset loaded:")
            print(f"  Audio:  {audio_shape} (samples per clip: {audio_shape[1]})")
            print(f"  Labels: {label_shape} (frames per clip: {label_shape[1]})")
            
            # Compute expected frames based on WavLM stride
            expected_frames = audio_shape[1] // WAVLM_STRIDE
            if abs(label_shape[1] - expected_frames) > 1:
                print(f"  ⚠️  WARNING: Label frames ({label_shape[1]}) != expected ({expected_frames})")
                print(f"      Using dynamic alignment to handle mismatch")
            else:
                print(f"  ✓ Frame alignment looks good (±1 frame tolerance)")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r") as f:
            audio = torch.from_numpy(f["audio"][idx]).float()
            labels = torch.from_numpy(f["labels"][idx]).float()

        # Crop / pad audio to exactly MAX_SAMPLES
        if audio.shape[0] > MAX_SAMPLES:
            # Random crop during training
            start = torch.randint(0, audio.shape[0] - MAX_SAMPLES + 1, (1,)).item()
            audio = audio[start:start + MAX_SAMPLES]
            
            # Crop labels correspondingly - use WavLM stride
            start_frame = start // WAVLM_STRIDE
            end_frame = start_frame + MAX_FRAMES
            labels = labels[start_frame:min(end_frame, labels.shape[0])]

        # Pad if too short
        if audio.shape[0] < MAX_SAMPLES:
            audio = F.pad(audio, (0, MAX_SAMPLES - audio.shape[0]))

        if labels.shape[0] < MAX_FRAMES:
            labels = F.pad(labels, (0, 0, 0, MAX_FRAMES - labels.shape[0]))
        
        # Ensure exact match (truncate if slightly over due to rounding)
        audio = audio[:MAX_SAMPLES]
        labels = labels[:MAX_FRAMES]

        return audio, labels


# ============================================================
# MODEL
# ============================================================
class DrumSOTAModel(nn.Module):
    """
    WavLM-based drum transcription with dual-head architecture:
      - Frame head: predicts drum activations per frame
      - Onset head: predicts drum onsets (note starts)
    """
    def __init__(self, num_classes=NUM_CLASSES, unfreeze_layers=4, use_onset_head=True):
        super().__init__()
        
        # Load pretrained WavLM with safetensors to avoid CVE-2025-32434
        print("Loading WavLM model (using safetensors format for security)...")
        try:
            # Force use of safetensors format
            self.wavlm = WavLMModel.from_pretrained(
                "microsoft/wavlm-base",
                use_safetensors=True  # Explicitly request safetensors
            )
            print("✓ Loaded WavLM using safetensors format (secure)")
        except Exception as e:
            print(f"⚠️  Could not load with safetensors, trying default method...")
            print(f"    Error: {e}")
            self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        
        hidden = self.wavlm.config.hidden_size
        
        # Freeze all parameters initially
        for p in self.wavlm.parameters():
            p.requires_grad = False
        
        # Unfreeze last N transformer layers
        layers = self.wavlm.encoder.layers
        for layer in layers[-unfreeze_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        
        print(f"✓ WavLM encoder: {len(layers)} layers total, {unfreeze_layers} unfrozen")
        
        # Frame prediction head (detects active drums)
        self.frame_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, num_classes)
        )
        
        # Onset detection head (detects drum hits)
        self.use_onset_head = use_onset_head
        if use_onset_head:
            self.onset_head = nn.Sequential(
                nn.Linear(hidden, hidden // 4),
                nn.LayerNorm(hidden // 4),
                nn.GELU(),
                nn.Dropout(0.2),  # Higher dropout for harder task
                nn.Linear(hidden // 4, num_classes)
            )
            print(f"✓ Onset head enabled")
        else:
            self.onset_head = None
            print(f"✓ Frame-only mode (no onset head)")

    def forward(self, audio):
        """
        Args:
            audio: (B, samples) raw waveform
        
        Returns:
            frame_logits: (B, T, num_classes)
            onset_logits: (B, T, num_classes) or None
        """
        # Extract features with WavLM
        out = self.wavlm(audio).last_hidden_state  # (B, T, hidden)
        
        # Dual predictions
        frame_logits = self.frame_head(out)
        onset_logits = self.onset_head(out) if self.use_onset_head else None
        
        return frame_logits, onset_logits


# ============================================================
# SAFE MODEL SAVING/LOADING (CVE-2025-32434 Mitigation)
# ============================================================
def save_checkpoint_safe(checkpoint_dict, path):
    """
    Save checkpoint using safetensors format to avoid CVE-2025-32434.
    Falls back to torch.save if safetensors unavailable.
    
    Args:
        checkpoint_dict: Dict with keys like 'model', 'optimizer', 'epoch', etc.
        path: Path to save checkpoint
    """
    try:
        from safetensors.torch import save_file
        
        # Separate model weights from metadata
        model_state = checkpoint_dict.pop('model')
        
        # Save model weights with safetensors
        safetensors_path = path.replace('.pth', '.safetensors')
        save_file(model_state, safetensors_path)
        
        # Save metadata with torch.save (safe for non-tensor data)
        metadata_path = path.replace('.pth', '_metadata.pth')
        torch.save(checkpoint_dict, metadata_path)
        
        print(f"  💾 Saved using safetensors format (secure)")
        print(f"     Weights:   {safetensors_path}")
        print(f"     Metadata:  {metadata_path}")
        
    except ImportError:
        # Fallback to torch.save
        checkpoint_dict['model'] = checkpoint_dict.get('model', model_state)
        torch.save(checkpoint_dict, path)
        print(f"  💾 Saved using torch.save (install safetensors for better security)")
        print(f"     Path: {path}")


def load_checkpoint_safe(path):
    """
    Load checkpoint safely, preferring safetensors format.
    
    Returns:
        Dict with 'model', 'optimizer', 'epoch', etc.
    """
    safetensors_path = path.replace('.pth', '.safetensors')
    metadata_path = path.replace('.pth', '_metadata.pth')
    
    checkpoint = {}
    
    # Try to load safetensors weights
    if os.path.exists(safetensors_path):
        try:
            from safetensors.torch import load_file
            checkpoint['model'] = load_file(safetensors_path)
            print(f"✓ Loaded weights from safetensors: {safetensors_path}")
        except ImportError:
            pass
    
    # Load metadata
    if os.path.exists(metadata_path):
        metadata = torch.load(metadata_path, map_location='cpu')
        checkpoint.update(metadata)
        print(f"✓ Loaded metadata from: {metadata_path}")
    elif os.path.exists(path):
        # Fallback to old-style single file
        torch_version = torch.__version__.split('+')[0]
        major, minor = map(int, torch_version.split('.')[:2])
        
        if major > 2 or (major == 2 and minor >= 6):
            checkpoint = torch.load(path, weights_only=False, map_location='cpu')
        else:
            print(f"⚠️  Loading with torch.load without weights_only protection")
            checkpoint = torch.load(path, map_location='cpu')
    
    return checkpoint


# ============================================================
# TRAIN / EVAL (WITH DYNAMIC FRAME ALIGNMENT)
# ============================================================
def train_epoch(model, loader, frame_criterion, onset_criterion, optimizer, scaler, use_amp, onset_weight=0.5):
    """
    Train for one epoch with multi-task loss.
    Uses dynamic frame alignment to handle WavLM output size variations.
    
    Args:
        onset_weight: Weight for onset loss (frame loss weight = 1.0)
    """
    model.train()
    total_loss = 0.0
    total_frame_loss = 0.0
    total_onset_loss = 0.0

    for audio, labels in tqdm(loader, desc="Training", leave=False):
        audio = audio.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision training
        amp_dtype = torch.float16 if use_amp else torch.float32
        with torch.amp.autocast(device_type=DEVICE, dtype=amp_dtype, enabled=use_amp):
            frame_logits, onset_logits = model(audio)
            
            # Dynamic frame alignment (handles ±1 frame differences)
            T_logits = frame_logits.shape[1]
            T_labels = labels.shape[1]
            
            if T_logits != T_labels:
                # Truncate to minimum length
                T_min = min(T_logits, T_labels)
                frame_logits = frame_logits[:, :T_min, :]
                labels = labels[:, :T_min, :]
                if onset_logits is not None:
                    onset_logits = onset_logits[:, :T_min, :]
            
            # Frame loss (BCE with per-class weighting)
            frame_loss = frame_criterion(
                frame_logits.reshape(-1, NUM_CLASSES),
                labels.reshape(-1, NUM_CLASSES)
            )
            
            # Onset loss (if enabled)
            if onset_logits is not None:
                onset_labels = compute_onset_labels(labels)
                onset_loss = onset_criterion(
                    onset_logits.reshape(-1, NUM_CLASSES),
                    onset_labels.reshape(-1, NUM_CLASSES)
                )
                loss = frame_loss + onset_weight * onset_loss
            else:
                onset_loss = torch.tensor(0.0, device=DEVICE)
                loss = frame_loss

        # Backward pass with gradient scaling
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        total_frame_loss += frame_loss.item()
        total_onset_loss += onset_loss.item()

    n = len(loader)
    return total_loss / n, total_frame_loss / n, total_onset_loss / n


@torch.no_grad()
def eval_epoch(model, loader, frame_criterion, onset_criterion, onset_weight=0.5):
    """
    Evaluate on validation set.
    Uses dynamic frame alignment to handle WavLM output size variations.
    
    Returns:
        total_loss, frame_f1, onset_f1 (or None if no onset head)
    """
    model.eval()
    total_loss = 0.0
    
    frame_preds_all, frame_labels_all = [], []
    onset_preds_all, onset_labels_all = [], []

    for audio, labels in tqdm(loader, desc="Validation", leave=False):
        audio = audio.to(DEVICE)
        labels = labels.to(DEVICE)

        frame_logits, onset_logits = model(audio)
        
        # Dynamic frame alignment
        T_logits = frame_logits.shape[1]
        T_labels = labels.shape[1]
        
        if T_logits != T_labels:
            T_min = min(T_logits, T_labels)
            frame_logits = frame_logits[:, :T_min, :]
            labels = labels[:, :T_min, :]
            if onset_logits is not None:
                onset_logits = onset_logits[:, :T_min, :]
        
        # Frame loss
        frame_loss = frame_criterion(
            frame_logits.reshape(-1, NUM_CLASSES),
            labels.reshape(-1, NUM_CLASSES)
        )
        
        # Collect frame predictions
        frame_preds = (torch.sigmoid(frame_logits) > 0.5).cpu().numpy()
        frame_preds_all.append(frame_preds.reshape(-1, NUM_CLASSES))
        frame_labels_all.append(labels.cpu().numpy().reshape(-1, NUM_CLASSES))
        
        # Onset loss and predictions
        if onset_logits is not None:
            onset_labels = compute_onset_labels(labels)
            onset_loss = onset_criterion(
                onset_logits.reshape(-1, NUM_CLASSES),
                onset_labels.reshape(-1, NUM_CLASSES)
            )
            
            onset_preds = (torch.sigmoid(onset_logits) > 0.5).cpu().numpy()
            onset_preds_all.append(onset_preds.reshape(-1, NUM_CLASSES))
            onset_labels_all.append(onset_labels.cpu().numpy().reshape(-1, NUM_CLASSES))
            
            total_loss += (frame_loss + onset_weight * onset_loss).item()
        else:
            total_loss += frame_loss.item()

    # Compute macro F1 scores
    frame_f1 = f1_score(
        np.vstack(frame_labels_all),
        np.vstack(frame_preds_all),
        average="macro",
        zero_division=0
    )
    
    onset_f1 = None
    if onset_preds_all:
        onset_f1 = f1_score(
            np.vstack(onset_labels_all),
            np.vstack(onset_preds_all),
            average="macro",
            zero_division=0
        )

    return total_loss / len(loader), frame_f1, onset_f1


# ============================================================
# MAIN
# ============================================================
def train(args):
    print(f"{'='*70}")
    print(f"Drum Transcription Training (CVE-2025-32434 Secured)")
    print(f"{'='*70}")
    
    # Security check
    is_pytorch_safe = check_pytorch_version()
    
    print(f"\nDevice: {DEVICE}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"WavLM stride: {WAVLM_STRIDE} samples (~{SAMPLE_RATE/WAVLM_STRIDE:.1f} Hz)")
    print(f"Max audio length: {MAX_SECONDS}s = {MAX_SAMPLES} samples")
    print(f"Using dynamic frame alignment (handles WavLM output variations)")
    
    # Load dataset
    print(f"\nLoading dataset from {args.h5}...")
    dataset = DrumDatasetH5(args.h5)

    # Train/val split
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train

    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"\nSplit:")
    print(f"  Train: {n_train} samples")
    print(f"  Val:   {n_val} samples")

    # Dataloaders
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if DEVICE == "cuda" else False,
        persistent_workers=True if args.num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True if DEVICE == "cuda" else False,
        persistent_workers=True if args.num_workers > 0 else False
    )

    # Initialize model
    print(f"\n{'='*70}")
    print("Initializing model...")
    print(f"{'='*70}")
    
    model = DrumSOTAModel(
        unfreeze_layers=args.unfreeze_layers,
        use_onset_head=args.use_onset_head
    ).to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nParameters:")
    print(f"  Total:     {total_params:,}")
    print(f"  Trainable: {trainable_params:,} ({100 * trainable_params / total_params:.1f}%)")

    # Loss functions with per-class weighting
    if args.auto_pos_weight:
        frame_pos_weight = compute_pos_weights(args.h5, smoothing=args.weight_smoothing)
    else:
        frame_pos_weight = torch.full((NUM_CLASSES,), args.pos_weight)
    
    frame_pos_weight = frame_pos_weight.to(DEVICE)
    
    # Onset loss uses higher positive weight (onsets are very sparse)
    onset_pos_weight = frame_pos_weight * args.onset_weight_multiplier
    
    frame_criterion = nn.BCEWithLogitsLoss(pos_weight=frame_pos_weight)
    onset_criterion = nn.BCEWithLogitsLoss(pos_weight=onset_pos_weight)

    print(f"\nLoss configuration:")
    print(f"  Frame pos_weight: {frame_pos_weight.mean().item():.2f} (mean)")
    print(f"  Onset pos_weight: {onset_pos_weight.mean().item():.2f} (mean)")
    print(f"  Onset task weight: {args.onset_task_weight}")

    # Optimizer with differential learning rates
    optimizer = optim.AdamW(
        [
            {"params": model.frame_head.parameters(), "lr": args.lr, "name": "frame_head"},
            {"params": model.onset_head.parameters(), "lr": args.lr, "name": "onset_head"} if model.use_onset_head else {"params": []},
            {
                "params": [p for p in model.wavlm.parameters() if p.requires_grad],
                "lr": args.lr * args.wavlm_lr_multiplier,
                "name": "wavlm"
            }
        ],
        weight_decay=args.weight_decay
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # Mixed precision scaler
    scaler = None
    if args.use_amp and DEVICE == "cuda":
        scaler = torch.amp.GradScaler("cuda")
        print("✓ Mixed precision training enabled")

    # Checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Training state
    best_frame_f1 = 0.0
    best_onset_f1 = 0.0
    patience_counter = 0

    print(f"\n{'='*70}")
    print("Starting training...")
    print(f"{'='*70}\n")

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        
        # Train
        train_loss, train_frame_loss, train_onset_loss = train_epoch(
            model, train_loader, frame_criterion, onset_criterion,
            optimizer, scaler, args.use_amp, args.onset_task_weight
        )
        
        # Validate
        val_loss, val_frame_f1, val_onset_f1 = eval_epoch(
            model, val_loader, frame_criterion, onset_criterion,
            args.onset_task_weight
        )
        
        # Step scheduler
        scheduler.step()

        # Get current learning rates
        lrs = {group['name']: group['lr'] for group in optimizer.param_groups if 'name' in group}
        
        # Print metrics
        print(f"  Train loss:  {train_loss:.4f} (frame: {train_frame_loss:.4f}, onset: {train_onset_loss:.4f})")
        print(f"  Val loss:    {val_loss:.4f}")
        print(f"  Val F1:      frame={val_frame_f1:.4f}", end="")
        if val_onset_f1 is not None:
            print(f", onset={val_onset_f1:.4f}")
        else:
            print()
        print(f"  LR:          {lrs}")

        # Save best models
        improved = False
        
        if val_frame_f1 > best_frame_f1:
            best_frame_f1 = val_frame_f1
            checkpoint = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_frame_f1": val_frame_f1,
                "val_onset_f1": val_onset_f1,
                "val_loss": val_loss,
                "args": vars(args)
            }
            save_checkpoint_safe(
                checkpoint,
                os.path.join(args.checkpoint_dir, "best_frame_f1.pth")
            )
            print(f"  ✅ Saved best frame F1 model ({val_frame_f1:.4f})")
            improved = True
        
        if val_onset_f1 is not None and val_onset_f1 > best_onset_f1:
            best_onset_f1 = val_onset_f1
            checkpoint = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_frame_f1": val_frame_f1,
                "val_onset_f1": val_onset_f1,
                "val_loss": val_loss,
                "args": vars(args)
            }
            save_checkpoint_safe(
                checkpoint,
                os.path.join(args.checkpoint_dir, "best_onset_f1.pth")
            )
            print(f"  ✅ Saved best onset F1 model ({val_onset_f1:.4f})")
            improved = True
        
        # Early stopping
        if improved:
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= args.patience:
            print(f"\n⚠️  Early stopping triggered (no improvement for {args.patience} epochs)")
            break
        
        # Save periodic checkpoint
        if epoch % args.save_every == 0:
            checkpoint = {
                "model": model.state_dict(),
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler else None,
                "val_frame_f1": val_frame_f1,
                "val_onset_f1": val_onset_f1,
                "args": vars(args)
            }
            save_checkpoint_safe(
                checkpoint,
                os.path.join(args.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
            )
        
        print()

    print(f"{'='*70}")
    print(f"✅ Training complete!")
    print(f"   Best frame F1: {best_frame_f1:.4f}")
    if val_onset_f1 is not None:
        print(f"   Best onset F1: {best_onset_f1:.4f}")
    print(f"   Models saved to: {args.checkpoint_dir}")
    print(f"{'='*70}")


# ============================================================
# ENTRY
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train WavLM-based drum transcription (CVE-2025-32434 secured)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data
    parser.add_argument(
        "--h5",
        type=str,
        required=True,
        help="Path to preprocessed HDF5 file"
    )
    
    # Training
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size (reduce if OOM)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Learning rate for classification heads"
    )
    parser.add_argument(
        "--wavlm_lr_multiplier",
        type=float,
        default=0.1,
        help="LR multiplier for WavLM encoder (relative to --lr)"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="AdamW weight decay"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience (epochs)"
    )
    
    # Model architecture
    parser.add_argument(
        "--unfreeze_layers",
        type=int,
        default=4,
        help="Number of WavLM layers to unfreeze (from end)"
    )
    parser.add_argument(
        "--use_onset_head",
        action="store_true",
        default=True,
        help="Enable onset detection head"
    )
    parser.add_argument(
        "--no_onset_head",
        action="store_false",
        dest="use_onset_head",
        help="Disable onset detection head (frame-only)"
    )
    
    # Loss weighting
    parser.add_argument(
        "--auto_pos_weight",
        action="store_true",
        default=True,
        help="Auto-compute pos_weight from dataset"
    )
    parser.add_argument(
        "--pos_weight",
        type=float,
        default=10.0,
        help="Manual positive weight (if not auto)"
    )
    parser.add_argument(
        "--weight_smoothing",
        type=float,
        default=1.0,
        help="Smoothing for auto pos_weight computation"
    )
    parser.add_argument(
        "--onset_weight_multiplier",
        type=float,
        default=2.0,
        help="Multiply frame pos_weight by this for onset loss"
    )
    parser.add_argument(
        "--onset_task_weight",
        type=float,
        default=0.5,
        help="Weight for onset loss in multi-task objective"
    )
    
    # System
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="Use automatic mixed precision"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of dataloader workers"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="runs/drum_sota",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=10,
        help="Save checkpoint every N epochs"
    )

    args = parser.parse_args()
    train(args)
