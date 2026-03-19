import os
import glob
import argparse
import logging
import numpy as np

# ============================================================
# NumPy compatibility patch (CRITICAL)
# ============================================================
if not hasattr(np, "int"):
    np.int = int

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchaudio
import librosa
import pretty_midi
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score

# ============================================================
# 1. CONFIGURATION
# ============================================================
SAMPLE_RATE = 22050
HOP_LENGTH = 512

FMIN = librosa.note_to_hz("E1")
BINS_PER_OCTAVE = 12
N_OCTAVES = 6
N_BINS = N_OCTAVES * BINS_PER_OCTAVE

HARMONICS = [1, 2, 3, 4]

MIDI_LOW = 28
MIDI_HIGH = 67
N_MIDI_BINS = MIDI_HIGH - MIDI_LOW + 1

SEQUENCE_LENGTH = 400
BATCH_SIZE = 8

EPOCHS = 18                     ### <<< CHANGED (fits ~5.5h)
LEARNING_RATE = 5e-4

CKPT_PATH = "ckpt_latest.pt"    ### <<< CHANGED

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ============================================================
# 2. HCQT
# ============================================================
def compute_hcqt(waveform):
    y = waveform.squeeze(0).cpu().numpy()
    hcqt = []

    for h in HARMONICS:
        cqt = librosa.cqt(
            y=y,
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            fmin=FMIN * h,
            n_bins=N_BINS,
            bins_per_octave=BINS_PER_OCTAVE
        )
        hcqt.append(np.abs(cqt))

    hcqt = np.stack(hcqt, axis=0)
    hcqt = np.log(hcqt + 1e-9)

    hcqt = torch.from_numpy(hcqt).float()
    hcqt = hcqt.permute(0, 2, 1)

    return hcqt

# ============================================================
# 3. DATASET
# ============================================================
class BassDataset(Dataset):
    def __init__(self, audio_dir, midi_dir, is_validation=False):
        self.is_validation = is_validation
        self.pairs = []

        audio_files = sorted(glob.glob(os.path.join(audio_dir, "*.flac")))
        for af in audio_files:
            base = os.path.splitext(os.path.basename(af))[0]
            mf = os.path.join(midi_dir, base + ".mid")
            if not os.path.exists(mf):
                mf = os.path.join(midi_dir, base + ".midi")

            if os.path.exists(mf):
                self.pairs.append((af, mf))

        logging.info(
            f"{'Validation' if is_validation else 'Training'} set: "
            f"{len(self.pairs)} pairs"
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        audio_path, midi_path = self.pairs[idx]

        try:
            waveform, sr = torchaudio.load(audio_path)
            if sr != SAMPLE_RATE:
                waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            spec = compute_hcqt(waveform)
            T = spec.shape[1]

            pm = pretty_midi.PrettyMIDI(midi_path)
            fs = SAMPLE_RATE / HOP_LENGTH
            roll = pm.get_piano_roll(fs=fs).T

            if roll.shape[0] < T:
                roll = np.pad(roll, ((0, T - roll.shape[0]), (0, 0)))
            else:
                roll = roll[:T]

            label = (roll[:, MIDI_LOW:MIDI_HIGH + 1] > 0).astype(np.float32)

            if T > SEQUENCE_LENGTH:
                start = 0 if self.is_validation else np.random.randint(0, T - SEQUENCE_LENGTH)
                spec = spec[:, start:start + SEQUENCE_LENGTH, :]
                label = label[start:start + SEQUENCE_LENGTH]
            else:
                pad = SEQUENCE_LENGTH - T
                spec = torch.nn.functional.pad(spec, (0, 0, 0, pad))
                label = np.pad(label, ((0, pad), (0, 0)))

            return spec, torch.from_numpy(label)

        except Exception as e:
            logging.warning(f"Skipping bad sample: {audio_path} | {e}")
            return (
                torch.zeros(len(HARMONICS), SEQUENCE_LENGTH, N_BINS),
                torch.zeros(SEQUENCE_LENGTH, N_MIDI_BINS)
            )

# ============================================================
# 4. MODEL
# ============================================================
class BassTranscriber(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(len(HARMONICS), 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        )

        self.lstm = nn.LSTM(
            input_size=32 * (N_BINS // 4),
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(512, N_MIDI_BINS)

    def forward(self, x):
        x = self.cnn(x)
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, -1)
        x, _ = self.lstm(x)
        return self.fc(x)

# ============================================================
# 5. EVALUATION
# ============================================================
def evaluate(model, loader):
    model.eval()
    total_f1 = total_prec = total_rec = 0.0
    n = 0

    with torch.no_grad():
        for spec, label in loader:
            spec = spec.to(DEVICE)
            logits = model(spec)
            probs = torch.sigmoid(logits)

            preds = (probs > 0.5).cpu().numpy()
            labels = label.numpy()

            total_f1 += f1_score(labels.flatten(), preds.flatten(), zero_division=0)
            total_prec += precision_score(labels.flatten(), preds.flatten(), zero_division=0)
            total_rec += recall_score(labels.flatten(), preds.flatten(), zero_division=0)
            n += 1

    return total_f1 / n, total_prec / n, total_rec / n

# ============================================================
# 6. TRAINING LOOP
# ============================================================
def train(args):
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    train_set = BassDataset(args.train_audio, args.train_midi, False)
    val_set = BassDataset(args.val_audio, args.val_midi, True)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        drop_last=True, num_workers=0
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model = BassTranscriber().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([5.0] * N_MIDI_BINS).to(DEVICE)
    )
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    # ----------------------------
    # RESUME LOGIC
    # ----------------------------
    start_epoch = 1              ### <<< CHANGED
    best_f1 = 0.0

    if os.path.exists(CKPT_PATH):
        logging.info(f"Resuming from {CKPT_PATH}")
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        logging.info(f"Resumed at epoch {start_epoch}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    patience_ctr = 0

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for spec, label in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            spec, label = spec.to(DEVICE), label.to(DEVICE)

            logits = model(spec)
            loss = criterion(logits, label)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        f1, p, r = evaluate(model, val_loader)
        scheduler.step(1.0 - f1)

        lr = optimizer.param_groups[0]["lr"]
        logging.info(
            f"Epoch {epoch} | Loss {total_loss/len(train_loader):.4f} | "
            f"Val F1 {f1:.4f} P {p:.4f} R {r:.4f} | LR {lr:.2e}"
        )

        # ----------------------------
        # SAVE BEST MODEL
        # ----------------------------
        if f1 > best_f1:
            best_f1 = f1
            patience_ctr = 0
            torch.save(
                model.state_dict(),
                os.path.join(args.checkpoint_dir, "best_model.pth")
            )
        else:
            patience_ctr += 1

        # ----------------------------
        # SAVE LATEST CHECKPOINT (CRITICAL)
        # ----------------------------
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_f1": best_f1,
            },
            CKPT_PATH,
        )

        if patience_ctr >= 7:
            logging.info("Early stopping triggered")
            break

    logging.info(f"Training complete. Best Val F1: {best_f1:.4f}")

# ============================================================
# 7. MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_audio", required=True)
    parser.add_argument("--train_midi", required=True)
    parser.add_argument("--val_audio", required=True)
    parser.add_argument("--val_midi", required=True)
    parser.add_argument("--checkpoint_dir", default="./checkpoints_hcqt")

    train(parser.parse_args())
