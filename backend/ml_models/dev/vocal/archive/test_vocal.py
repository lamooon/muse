"""
Vocal AMT Training Pipeline
Complete training code for vocal pitch detection using MIR-1K and MDB-stem-synth datasets
"""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import librosa
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    # Paths
    'base_path': '/Volumes/T7/vocal_amt',
    'checkpoint_dir': '/Volumes/T7/vocal_amt/checkpoints',
    'log_dir': '/Volumes/T7/vocal_amt/logs',

    # Audio parameters
    'sample_rate': 16000,
    'n_fft': 1024,
    'hop_length': 320,  # 20ms hop = 50fps to match annotations
    'n_mels': 128,
    'f_min': 50,
    'f_max': 2000,

    # Annotation parameters
    'annotation_fps': 50,  # frames per second in .pv files
    'min_midi': 36,  # C2, ~65 Hz
    'max_midi': 84,  # C6, ~1047 Hz
    'num_pitch_bins': 48,  # 48 semitones = 4 octaves

    # Training parameters
    'batch_size': 16,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'num_epochs': 100,
    'patience': 15,
    'segment_length': 128,  # frames per segment (~2.56 seconds)

    # Model parameters
    'hidden_dim': 256,
    'num_layers': 3,
    'dropout': 0.2,

    # Device
    'device': 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu',

    # Random seed
    'seed': 42,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

class VocalPitchDataset(Dataset):
    """Dataset for vocal pitch detection training"""

    def __init__(self, split='train', config=None):
        self.config = config or CONFIG
        self.split = split
        self.base_path = Path(self.config['base_path'])

        # Collect all audio files for this split
        self.samples = []
        audio_split_dir = self.base_path / 'audio' / split

        if not audio_split_dir.exists():
            raise ValueError(f"Split directory not found: {audio_split_dir}")

        for dataset_dir in audio_split_dir.iterdir():
            if not dataset_dir.is_dir():
                continue

            dataset_name = dataset_dir.name
            pitch_dir = self.base_path / 'annotations' / 'pitch' / dataset_name
            voiced_dir = self.base_path / 'annotations' / 'voiced' / dataset_name

            for audio_file in dataset_dir.glob('*.wav'):
                pitch_file = pitch_dir / f"{audio_file.stem}.pv"
                voiced_file = voiced_dir / f"{audio_file.stem}.unv"

                if pitch_file.exists():
                    self.samples.append({
                        'audio': audio_file,
                        'pitch': pitch_file,
                        'voiced': voiced_file if voiced_file.exists() else None,
                        'dataset': dataset_name
                    })

        if len(self.samples) == 0:
            raise ValueError(f"No samples found for split: {split}")

        print(f"{split}: Found {len(self.samples)} samples")

        # Precompute mel spectrogram parameters
        self.mel_basis = librosa.filters.mel(
            sr=self.config['sample_rate'],
            n_fft=self.config['n_fft'],
            n_mels=self.config['n_mels'],
            fmin=self.config['f_min'],
            fmax=self.config['f_max']
        )

        # For training, we'll extract random segments
        # For validation/test, we'll use full files
        self.is_train = (split == 'train')

        # Cache for validation/test (optional, saves time)
        self.cache = {}
        self.use_cache = not self.is_train

    def __len__(self):
        if self.is_train:
            # For training, return a larger number to allow more iterations
            return len(self.samples) * 10
        return len(self.samples)

    def load_audio(self, audio_path):
        """Load and preprocess audio"""
        y, sr = librosa.load(audio_path, sr=self.config['sample_rate'])
        return y

    def compute_melspec(self, y):
        """Compute mel spectrogram"""
        # STFT
        D = librosa.stft(
            y,
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length'],
            win_length=self.config['n_fft'],
            window='hann',
            center=True,
            pad_mode='reflect'
        )

        # Magnitude spectrogram
        S = np.abs(D) ** 2

        # Mel spectrogram
        mel = np.dot(self.mel_basis, S)

        # Log scale
        mel = np.log(mel + 1e-9)

        return mel.T  # (time, n_mels)

    def load_pitch(self, pitch_path):
        """Load pitch annotations from .pv file"""
        with open(pitch_path, 'r') as f:
            pitches = [float(line.strip()) for line in f if line.strip()]
        return np.array(pitches, dtype=np.float32)

    def load_voiced(self, voiced_path):
        """Load voiced annotations from .unv file"""
        if voiced_path is None:
            return None
        with open(voiced_path, 'r') as f:
            voiced = [int(line.strip()) for line in f if line.strip()]
        # Convert to binary (any value > 0 is voiced)
        return np.array(voiced, dtype=np.float32) > 0

    def midi_to_bin(self, midi_pitch):
        """Convert MIDI pitch to bin index"""
        if midi_pitch <= 0:
            return -1  # Unvoiced
        bin_idx = int(round(midi_pitch - self.config['min_midi']))
        if bin_idx < 0 or bin_idx >= self.config['num_pitch_bins']:
            return -1  # Out of range
        return bin_idx

    def align_features_and_labels(self, mel, pitch, voiced=None):
        """Align mel spectrogram frames with pitch annotations"""
        n_mel_frames = mel.shape[0]
        n_pitch_frames = len(pitch)

        # Calculate expected ratio
        audio_duration = n_mel_frames * self.config['hop_length'] / self.config['sample_rate']
        expected_pitch_frames = int(audio_duration * self.config['annotation_fps'])

        # Resample pitch to match mel frames if needed
        if n_pitch_frames != n_mel_frames:
            # Linear interpolation
            old_indices = np.linspace(0, n_pitch_frames - 1, n_pitch_frames)
            new_indices = np.linspace(0, n_pitch_frames - 1, n_mel_frames)
            pitch = np.interp(new_indices, old_indices, pitch)

            if voiced is not None:
                voiced = np.interp(new_indices, old_indices, voiced.astype(float)) > 0.5

        return pitch, voiced

    def __getitem__(self, idx):
        if self.is_train:
            # Random sample for training
            sample_idx = idx % len(self.samples)
        else:
            sample_idx = idx

        sample = self.samples[sample_idx]

        # Check cache
        cache_key = str(sample['audio'])
        if self.use_cache and cache_key in self.cache:
            mel, pitch_bins, voiced_mask = self.cache[cache_key]
        else:
            # Load data
            y = self.load_audio(sample['audio'])
            mel = self.compute_melspec(y)
            pitch = self.load_pitch(sample['pitch'])
            voiced = self.load_voiced(sample['voiced'])

            # Align
            pitch, voiced = self.align_features_and_labels(mel, pitch, voiced)

            # Convert pitch to bins
            pitch_bins = np.array([self.midi_to_bin(p) for p in pitch], dtype=np.int64)

            # Create voiced mask from pitch if not available
            if voiced is None:
                voiced_mask = pitch > 0
            else:
                voiced_mask = voiced

            # Cache for val/test
            if self.use_cache:
                self.cache[cache_key] = (mel, pitch_bins, voiced_mask)

        # For training, extract random segment
        if self.is_train:
            seg_len = self.config['segment_length']
            if mel.shape[0] > seg_len:
                start = random.randint(0, mel.shape[0] - seg_len)
                mel = mel[start:start + seg_len]
                pitch_bins = pitch_bins[start:start + seg_len]
                voiced_mask = voiced_mask[start:start + seg_len]
            else:
                # Pad if too short
                pad_len = seg_len - mel.shape[0]
                mel = np.pad(mel, ((0, pad_len), (0, 0)), mode='constant')
                pitch_bins = np.pad(pitch_bins, (0, pad_len), mode='constant', constant_values=-1)
                voiced_mask = np.pad(voiced_mask, (0, pad_len), mode='constant', constant_values=False)

        # Convert to tensors
        mel = torch.FloatTensor(mel)
        pitch_bins = torch.LongTensor(pitch_bins)
        voiced_mask = torch.FloatTensor(voiced_mask.astype(np.float32))

        return {
            'mel': mel,
            'pitch_bins': pitch_bins,
            'voiced_mask': voiced_mask,
        }


def collate_fn(batch):
    """Collate function for variable-length sequences"""
    # Find max length in batch
    max_len = max(item['mel'].shape[0] for item in batch)

    # Pad all sequences
    mels = []
    pitch_bins = []
    voiced_masks = []
    lengths = []

    for item in batch:
        seq_len = item['mel'].shape[0]
        lengths.append(seq_len)

        # Pad mel
        pad_len = max_len - seq_len
        if pad_len > 0:
            mel_padded = F.pad(item['mel'], (0, 0, 0, pad_len))
            pitch_padded = F.pad(item['pitch_bins'], (0, pad_len), value=-1)
            voiced_padded = F.pad(item['voiced_mask'], (0, pad_len), value=0)
        else:
            mel_padded = item['mel']
            pitch_padded = item['pitch_bins']
            voiced_padded = item['voiced_mask']

        mels.append(mel_padded)
        pitch_bins.append(pitch_padded)
        voiced_masks.append(voiced_padded)

    return {
        'mel': torch.stack(mels),
        'pitch_bins': torch.stack(pitch_bins),
        'voiced_mask': torch.stack(voiced_masks),
        'lengths': torch.LongTensor(lengths),
    }


# ============================================================
# MODEL
# ============================================================

class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm and ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class VocalPitchModel(nn.Module):
    """
    Vocal Pitch Detection Model

    Architecture:
    - CNN encoder for local feature extraction
    - Bidirectional LSTM for sequence modeling
    - Dual output heads for pitch classification and voiced detection
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or CONFIG

        n_mels = self.config['n_mels']
        hidden_dim = self.config['hidden_dim']
        num_layers = self.config['num_layers']
        dropout = self.config['dropout']
        num_pitch_bins = self.config['num_pitch_bins']

        # CNN encoder
        self.encoder = nn.Sequential(
            ConvBlock(n_mels, hidden_dim // 2, kernel_size=3, padding=1),
            nn.Dropout(dropout),
            ConvBlock(hidden_dim // 2, hidden_dim, kernel_size=3, padding=1),
            nn.Dropout(dropout),
            ConvBlock(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.Dropout(dropout),
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Output projection
        lstm_output_dim = hidden_dim * 2  # bidirectional

        # Pitch classification head
        self.pitch_head = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_pitch_bins),
        )

        # Voiced detection head
        self.voiced_head = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, mel):
        """
        Args:
            mel: (batch, time, n_mels)

        Returns:
            pitch_logits: (batch, time, num_pitch_bins)
            voiced_logits: (batch, time, 1)
        """
        # Transpose for CNN: (batch, n_mels, time)
        x = mel.transpose(1, 2)

        # CNN encoder
        x = self.encoder(x)

        # Transpose back for LSTM: (batch, time, hidden)
        x = x.transpose(1, 2)

        # LSTM
        x, _ = self.lstm(x)

        # Output heads
        pitch_logits = self.pitch_head(x)
        voiced_logits = self.voiced_head(x)

        return pitch_logits, voiced_logits


# ============================================================
# LOSS FUNCTIONS
# ============================================================

class VocalPitchLoss(nn.Module):
    """Combined loss for pitch classification and voiced detection"""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or CONFIG

        # Pitch classification loss (only for voiced frames)
        self.pitch_loss = nn.CrossEntropyLoss(ignore_index=-1, reduction='none')

        # Voiced detection loss
        self.voiced_loss = nn.BCEWithLogitsLoss(reduction='none')

        # Loss weights
        self.pitch_weight = 1.0
        self.voiced_weight = 0.5

    def forward(self, pitch_logits, voiced_logits, pitch_bins, voiced_mask, lengths=None):
        """
        Args:
            pitch_logits: (batch, time, num_pitch_bins)
            voiced_logits: (batch, time, 1)
            pitch_bins: (batch, time) - target pitch bins, -1 for unvoiced
            voiced_mask: (batch, time) - 1 for voiced, 0 for unvoiced
            lengths: (batch,) - actual sequence lengths
        """
        batch_size, max_len = pitch_bins.shape

        # Create padding mask
        if lengths is not None:
            padding_mask = torch.arange(max_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            padding_mask = torch.ones_like(voiced_mask, dtype=torch.bool)

        # Pitch loss (only for voiced frames)
        pitch_logits_flat = pitch_logits.reshape(-1, pitch_logits.shape[-1])
        pitch_bins_flat = pitch_bins.reshape(-1)
        pitch_loss = self.pitch_loss(pitch_logits_flat, pitch_bins_flat)
        pitch_loss = pitch_loss.reshape(batch_size, max_len)

        # Mask out unvoiced and padded frames for pitch loss
        voiced_and_valid = voiced_mask.bool() & padding_mask & (pitch_bins >= 0)
        if voiced_and_valid.sum() > 0:
            pitch_loss = (pitch_loss * voiced_and_valid.float()).sum() / voiced_and_valid.sum()
        else:
            pitch_loss = torch.tensor(0.0, device=pitch_logits.device)

        # Voiced loss
        voiced_logits_flat = voiced_logits.squeeze(-1)
        voiced_loss = self.voiced_loss(voiced_logits_flat, voiced_mask)
        voiced_loss = (voiced_loss * padding_mask.float()).sum() / padding_mask.sum()

        # Combined loss
        total_loss = self.pitch_weight * pitch_loss + self.voiced_weight * voiced_loss

        return {
            'total': total_loss,
            'pitch': pitch_loss,
            'voiced': voiced_loss,
        }


# ============================================================
# METRICS
# ============================================================

def compute_metrics(pitch_logits, voiced_logits, pitch_bins, voiced_mask, lengths=None, config=None):
    """Compute evaluation metrics"""
    config = config or CONFIG

    batch_size, max_len = pitch_bins.shape
    device = pitch_logits.device

    # Create padding mask
    if lengths is not None:
        padding_mask = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    else:
        padding_mask = torch.ones_like(voiced_mask, dtype=torch.bool)

    # Predictions
    pitch_preds = pitch_logits.argmax(dim=-1)
    voiced_preds = torch.sigmoid(voiced_logits.squeeze(-1)) > 0.5

    # Voiced detection metrics
    voiced_target = voiced_mask.bool() & padding_mask
    voiced_pred_masked = voiced_preds & padding_mask

    voiced_tp = (voiced_pred_masked & voiced_target).sum().float()
    voiced_fp = (voiced_pred_masked & ~voiced_target & padding_mask).sum().float()
    voiced_fn = (~voiced_pred_masked & voiced_target).sum().float()
    voiced_tn = (~voiced_pred_masked & ~voiced_target & padding_mask).sum().float()

    voiced_precision = voiced_tp / (voiced_tp + voiced_fp + 1e-8)
    voiced_recall = voiced_tp / (voiced_tp + voiced_fn + 1e-8)
    voiced_f1 = 2 * voiced_precision * voiced_recall / (voiced_precision + voiced_recall + 1e-8)
    voiced_accuracy = (voiced_tp + voiced_tn) / (voiced_tp + voiced_tn + voiced_fp + voiced_fn + 1e-8)

    # Pitch accuracy (for correctly detected voiced frames)
    voiced_correct = voiced_pred_masked & voiced_target
    valid_pitch = voiced_correct & (pitch_bins >= 0)

    if valid_pitch.sum() > 0:
        pitch_correct = (pitch_preds == pitch_bins) & valid_pitch
        raw_pitch_accuracy = pitch_correct.sum().float() / valid_pitch.sum()

        # Raw Pitch Accuracy (within 50 cents = 0.5 semitones, so same bin)
        rpa = raw_pitch_accuracy

        # Chroma accuracy (pitch correct modulo 12)
        pitch_preds_chroma = pitch_preds % 12
        pitch_bins_chroma = pitch_bins % 12
        chroma_correct = (pitch_preds_chroma == pitch_bins_chroma) & valid_pitch
        rca = chroma_correct.sum().float() / valid_pitch.sum()
    else:
        rpa = torch.tensor(0.0, device=device)
        rca = torch.tensor(0.0, device=device)

    # Overall accuracy (considering both voicing and pitch)
    # A frame is correct if: (unvoiced and predicted unvoiced) OR (voiced, predicted voiced, and pitch correct)
    unvoiced_correct = ~voiced_target & ~voiced_pred_masked & padding_mask
    voiced_pitch_correct = valid_pitch & (pitch_preds == pitch_bins)
    overall_correct = unvoiced_correct | voiced_pitch_correct
    overall_accuracy = overall_correct.sum().float() / padding_mask.sum()

    return {
        'voiced_precision': voiced_precision.item(),
        'voiced_recall': voiced_recall.item(),
        'voiced_f1': voiced_f1.item(),
        'voiced_accuracy': voiced_accuracy.item(),
        'raw_pitch_accuracy': rpa.item(),
        'raw_chroma_accuracy': rca.item(),
        'overall_accuracy': overall_accuracy.item(),
    }


# ============================================================
# TRAINING
# ============================================================

class Trainer:
    """Training manager"""

    def __init__(self, model, train_loader, val_loader, config=None):
        self.config = config or CONFIG
        self.device = self.config['device']

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Loss
        self.criterion = VocalPitchLoss(config)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        # Scheduler (removed verbose parameter)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        # Tracking
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {'train': [], 'val': []}

        # Create checkpoint directory
        os.makedirs(self.config['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['log_dir'], exist_ok=True)

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_pitch_loss = 0
        total_voiced_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            mel = batch['mel'].to(self.device)
            pitch_bins = batch['pitch_bins'].to(self.device)
            voiced_mask = batch['voiced_mask'].to(self.device)
            lengths = batch['lengths'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            pitch_logits, voiced_logits = self.model(mel)

            # Compute loss
            losses = self.criterion(pitch_logits, voiced_logits, pitch_bins, voiced_mask, lengths)

            # Backward pass
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Track losses
            total_loss += losses['total'].item()
            total_pitch_loss += losses['pitch'].item()
            total_voiced_loss += losses['voiced'].item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'pitch': f"{losses['pitch'].item():.4f}",
                'voiced': f"{losses['voiced'].item():.4f}",
            })

        return {
            'loss': total_loss / num_batches,
            'pitch_loss': total_pitch_loss / num_batches,
            'voiced_loss': total_voiced_loss / num_batches,
        }

    @torch.no_grad()
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        total_pitch_loss = 0
        total_voiced_loss = 0
        num_batches = 0

        all_metrics = []

        pbar = tqdm(self.val_loader, desc='Validation')
        for batch in pbar:
            mel = batch['mel'].to(self.device)
            pitch_bins = batch['pitch_bins'].to(self.device)
            voiced_mask = batch['voiced_mask'].to(self.device)
            lengths = batch['lengths'].to(self.device)

            # Forward pass
            pitch_logits, voiced_logits = self.model(mel)

            # Compute loss
            losses = self.criterion(pitch_logits, voiced_logits, pitch_bins, voiced_mask, lengths)

            # Compute metrics
            metrics = compute_metrics(pitch_logits, voiced_logits, pitch_bins, voiced_mask, lengths, self.config)
            all_metrics.append(metrics)

            # Track losses
            total_loss += losses['total'].item()
            total_pitch_loss += losses['pitch'].item()
            total_voiced_loss += losses['voiced'].item()
            num_batches += 1

        # Average metrics
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])

        return {
            'loss': total_loss / num_batches,
            'pitch_loss': total_pitch_loss / num_batches,
            'voiced_loss': total_voiced_loss / num_batches,
            **avg_metrics,
        }

    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'history': self.history,
        }

        # Save latest
        latest_path = os.path.join(self.config['checkpoint_dir'], 'latest.pt')
        torch.save(checkpoint, latest_path)

        # Save best
        if is_best:
            best_path = os.path.join(self.config['checkpoint_dir'], 'best.pt')
            torch.save(checkpoint, best_path)
            print(f"  Saved best model with val_loss={self.best_val_loss:.4f}")

    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        return checkpoint['epoch']

    def train(self):
        """Full training loop"""
        print(f"\nTraining on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print("=" * 60)

        for epoch in range(1, self.config['num_epochs'] + 1):
            print(f"\nEpoch {epoch}/{self.config['num_epochs']}")
            print("-" * 40)

            # Train
            train_results = self.train_epoch()
            self.history['train'].append(train_results)

            # Validate
            val_results = self.validate()
            self.history['val'].append(val_results)

            # Print results
            print(f"\nTrain - Loss: {train_results['loss']:.4f}, "
                  f"Pitch: {train_results['pitch_loss']:.4f}, "
                  f"Voiced: {train_results['voiced_loss']:.4f}")

            print(f"Val   - Loss: {val_results['loss']:.4f}, "
                  f"Pitch: {val_results['pitch_loss']:.4f}, "
                  f"Voiced: {val_results['voiced_loss']:.4f}")

            print(f"Val Metrics - "
                  f"VoicedF1: {val_results['voiced_f1']:.4f}, "
                  f"RPA: {val_results['raw_pitch_accuracy']:.4f}, "
                  f"RCA: {val_results['raw_chroma_accuracy']:.4f}, "
                  f"Overall: {val_results['overall_accuracy']:.4f}")

            # Learning rate scheduling
            self.scheduler.step(val_results['loss'])

            # Check for improvement
            is_best = val_results['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_results['loss']
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # Save checkpoint
            self.save_checkpoint(epoch, is_best)

            # Early stopping
            if self.patience_counter >= self.config['patience']:
                print(f"\nEarly stopping at epoch {epoch}")
                break

        # Save training history
        history_path = os.path.join(self.config['log_dir'], 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        print("\n" + "=" * 60)
        print("Training complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Model saved to: {self.config['checkpoint_dir']}")
        print("=" * 60)


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, test_loader, config=None):
    """Full evaluation on test set"""
    config = config or CONFIG
    device = config['device']

    model.eval()
    model.to(device)

    all_metrics = []

    pbar = tqdm(test_loader, desc='Evaluating')
    for batch in pbar:
        mel = batch['mel'].to(device)
        pitch_bins = batch['pitch_bins'].to(device)
        voiced_mask = batch['voiced_mask'].to(device)
        lengths = batch['lengths'].to(device)

        # Forward pass
        pitch_logits, voiced_logits = model(mel)

        # Compute metrics
        metrics = compute_metrics(pitch_logits, voiced_logits, pitch_bins, voiced_mask, lengths, config)
        all_metrics.append(metrics)

    # Average metrics
    avg_metrics = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        avg_metrics[key] = np.mean(values)
        avg_metrics[f'{key}_std'] = np.std(values)

    return avg_metrics


# ============================================================
# INFERENCE
# ============================================================

class VocalPitchPredictor:
    """Inference wrapper for vocal pitch prediction"""

    def __init__(self, checkpoint_path, config=None):
        self.config = config or CONFIG
        self.device = self.config['device']

        # Load model
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model = VocalPitchModel(checkpoint.get('config', self.config))
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Mel spectrogram parameters
        self.mel_basis = librosa.filters.mel(
            sr=self.config['sample_rate'],
            n_fft=self.config['n_fft'],
            n_mels=self.config['n_mels'],
            fmin=self.config['f_min'],
            fmax=self.config['f_max']
        )

    def compute_melspec(self, y):
        """Compute mel spectrogram"""
        D = librosa.stft(
            y,
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length'],
            win_length=self.config['n_fft'],
            window='hann',
            center=True,
            pad_mode='reflect'
        )
        S = np.abs(D) ** 2
        mel = np.dot(self.mel_basis, S)
        mel = np.log(mel + 1e-9)
        return mel.T

    @torch.no_grad()
    def predict(self, audio_path):
        """
        Predict pitch for an audio file

        Returns:
            times: (n_frames,) time in seconds for each frame
            frequencies: (n_frames,) predicted frequency in Hz (0 for unvoiced)
            confidence: (n_frames,) voiced confidence
        """
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.config['sample_rate'])

        # Compute mel spectrogram
        mel = self.compute_melspec(y)
        mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(self.device)

        # Predict
        pitch_logits, voiced_logits = self.model(mel_tensor)

        # Post-process
        pitch_probs = F.softmax(pitch_logits, dim=-1)
        pitch_bins = pitch_probs.argmax(dim=-1).squeeze(0).cpu().numpy()
        voiced_probs = torch.sigmoid(voiced_logits).squeeze().cpu().numpy()

        # Convert bins to MIDI and then to Hz
        midi_pitches = pitch_bins + self.config['min_midi']
        frequencies = librosa.midi_to_hz(midi_pitches)

        # Zero out unvoiced frames
        voiced_mask = voiced_probs > 0.5
        frequencies[~voiced_mask] = 0

        # Time axis
        times = np.arange(len(frequencies)) * self.config['hop_length'] / self.config['sample_rate']

        return times, frequencies, voiced_probs

    def predict_to_midi(self, audio_path, output_path=None):
        """Predict and optionally save to MIDI file"""
        times, frequencies, confidence = self.predict(audio_path)

        # Convert to note events (simple onset/offset detection)
        notes = []
        current_note = None
        min_note_duration = 0.05  # 50ms minimum

        for i, (t, f, c) in enumerate(zip(times, frequencies, confidence)):
            if f > 0:  # Voiced
                midi_note = int(round(librosa.hz_to_midi(f)))
                if current_note is None:
                    current_note = {'pitch': midi_note, 'onset': t, 'velocity': int(c * 127)}
                elif abs(midi_note - current_note['pitch']) > 0.5:
                    # Note change
                    if t - current_note['onset'] >= min_note_duration:
                        current_note['offset'] = t
                        notes.append(current_note)
                    current_note = {'pitch': midi_note, 'onset': t, 'velocity': int(c * 127)}
            else:  # Unvoiced
                if current_note is not None:
                    if t - current_note['onset'] >= min_note_duration:
                        current_note['offset'] = t
                        notes.append(current_note)
                    current_note = None

        # Handle last note
        if current_note is not None:
            current_note['offset'] = times[-1]
            if current_note['offset'] - current_note['onset'] >= min_note_duration:
                notes.append(current_note)

        if output_path:
            # Save as MIDI (requires pretty_midi)
            try:
                import pretty_midi
                midi = pretty_midi.PrettyMIDI()
                voice = pretty_midi.Instrument(program=0, name='Vocal')

                for note in notes:
                    midi_note = pretty_midi.Note(
                        velocity=note['velocity'],
                        pitch=note['pitch'],
                        start=note['onset'],
                        end=note['offset']
                    )
                    voice.notes.append(midi_note)

                midi.instruments.append(voice)
                midi.write(output_path)
                print(f"Saved MIDI to {output_path}")
            except ImportError:
                print("pretty_midi not installed. Install with: pip install pretty_midi")

        return notes


# ============================================================
# MAIN
# ============================================================

def main():
    """Main training script"""
    print("=" * 60)
    print("VOCAL AMT TRAINING")
    print("=" * 60)

    # Set seed
    set_seed(CONFIG['seed'])

    # Print config
    print("\nConfiguration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")

    # Create datasets
    print("\n" + "=" * 60)
    print("Loading datasets...")
    print("=" * 60)

    train_dataset = VocalPitchDataset('train', CONFIG)
    val_dataset = VocalPitchDataset('val', CONFIG)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=0,  # Set to 0 for Mac compatibility
        collate_fn=collate_fn,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=False,
    )

    # Create model
    print("\n" + "=" * 60)
    print("Creating model...")
    print("=" * 60)

    model = VocalPitchModel(CONFIG)
    print(f"Model architecture:\n{model}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, CONFIG)

    # Train
    trainer.train()

    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)

    try:
        test_dataset = VocalPitchDataset('test', CONFIG)
        test_loader = DataLoader(
            test_dataset,
            batch_size=CONFIG['batch_size'],
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )

        # Load best model
        best_path = os.path.join(CONFIG['checkpoint_dir'], 'best.pt')
        checkpoint = torch.load(best_path, map_location=CONFIG['device'])
        model.load_state_dict(checkpoint['model_state_dict'])

        # Evaluate
        test_metrics = evaluate(model, test_loader, CONFIG)

        print("\nTest Results:")
        print("-" * 40)
        print(f"Voiced Detection:")
        print(f"  Precision: {test_metrics['voiced_precision']:.4f} ± {test_metrics['voiced_precision_std']:.4f}")
        print(f"  Recall:    {test_metrics['voiced_recall']:.4f} ± {test_metrics['voiced_recall_std']:.4f}")
        print(f"  F1 Score:  {test_metrics['voiced_f1']:.4f} ± {test_metrics['voiced_f1_std']:.4f}")
        print(f"\nPitch Estimation:")
        print(
            f"  Raw Pitch Accuracy:  {test_metrics['raw_pitch_accuracy']:.4f} ± {test_metrics['raw_pitch_accuracy_std']:.4f}")
        print(
            f"  Raw Chroma Accuracy: {test_metrics['raw_chroma_accuracy']:.4f} ± {test_metrics['raw_chroma_accuracy_std']:.4f}")
        print(
            f"\nOverall Accuracy: {test_metrics['overall_accuracy']:.4f} ± {test_metrics['overall_accuracy_std']:.4f}")

        # Save test results
        results_path = os.path.join(CONFIG['log_dir'], 'test_results.json')
        with open(results_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        print(f"\nResults saved to: {results_path}")

    except Exception as e:
        print(f"Could not evaluate on test set: {e}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()