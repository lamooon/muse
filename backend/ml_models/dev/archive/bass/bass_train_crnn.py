import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
import pretty_midi
import numpy as np
from tqdm import tqdm
import argparse
import logging
import random
import librosa

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
SAMPLE_RATE = 22050
HOP_LENGTH = 512
N_BINS = 88  # Mel bins (simulating CQT range)
SEQUENCE_LENGTH = 400 # Frames (~9 seconds of audio)
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.0005
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==========================================
# 2. DATA AUGMENTATION
# ==========================================
class AudioAugmentor:
    def __init__(self, sample_rate, pitch_shift_steps=2, time_stretch_rate=0.05, noise_level=0.005):
        self.sample_rate = sample_rate
        self.pitch_shift_steps = pitch_shift_steps
        self.time_stretch_rate = time_stretch_rate
        self.noise_level = noise_level

    def __call__(self, waveform):
        # Waveform: torch.Tensor [Channels, Time]
        y = waveform.numpy()
        if y.ndim > 1:
            y = y[0] # Assume mono for augmentation logic simplicity

        # 1. Random Pitch Shift
        if random.random() < 0.5:
            steps = random.uniform(-self.pitch_shift_steps, self.pitch_shift_steps)
            y = librosa.effects.pitch_shift(y, sr=self.sample_rate, n_steps=steps)

        # 2. Random Time Stretch
        if random.random() < 0.3:
            rate = random.uniform(1.0 - self.time_stretch_rate, 1.0 + self.time_stretch_rate)
            y = librosa.effects.time_stretch(y, rate=rate)

        # 3. Add Gaussian Noise
        if random.random() < 0.5:
            noise = np.random.randn(len(y)) * self.noise_level
            y = y + noise
            
        return torch.from_numpy(y).float().unsqueeze(0)

# ==========================================
# 3. DATASET CLASS
# ==========================================
class BassDataset(Dataset):
    def __init__(self, audio_dir, midi_dir, sequence_length=200, augment=False):
        self.audio_dir = audio_dir
        self.midi_dir = midi_dir
        self.sequence_length = sequence_length
        self.augment = augment
        self.augmentor = AudioAugmentor(SAMPLE_RATE) if augment else None
        self.data_map = []
        
        # 1. Find all FLAC files
        all_files = sorted(glob.glob(os.path.join(audio_dir, '*.flac')))
        
        logging.info(f"Found {len(all_files)} potential FLAC files. Filtering...")

        for af in all_files:
            filename = os.path.basename(af)
            
            # --- CRITICAL FIX: Ignore macOS metadata files ---
            if filename.startswith('._'):
                continue
                
            basename = os.path.splitext(filename)[0]
            
            # Check for corresponding MIDI
            # Try both .mid and .midi extensions
            mf = os.path.join(midi_dir, basename + '.mid')
            if not os.path.exists(mf):
                mf = os.path.join(midi_dir, basename + '.midi')
            
            if os.path.exists(mf):
                self.data_map.append((af, mf))
            else:
                # Optional: Uncomment to see missing midis
                # logging.warning(f"No MIDI found for {basename}")
                pass

        logging.info(f"Final Dataset Size: {len(self.data_map)} valid pairs.")

    def __len__(self):
        return len(self.data_map)

    def __getitem__(self, idx):
        audio_path, midi_path = self.data_map[idx]
        
        try:
            # 1. Load Audio (FLAC)
            # torchaudio handles flac automatically if backend is set up
            waveform, sr = torchaudio.load(audio_path)
            
            if sr != SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
                waveform = resampler(waveform)
            
            # Mix to mono
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # Apply Augmentation
            if self.augment and self.augmentor:
                waveform = self.augmentor(waveform)

            # 2. Compute Mel Spectrogram (Tuned for Bass)
            # We use MelSpec as a proxy for CQT for pure PyTorch speed
            spec_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=SAMPLE_RATE,
                n_fft=2048,
                hop_length=HOP_LENGTH,
                n_mels=N_BINS,
                f_min=27.5,   # A0 (Lowest piano note, covers low B on bass)
                f_max=1000.0, # Cut off high freq noise
                normalized=True
            )
            spec = spec_transform(waveform).squeeze(0)
            spec = torch.log(spec + 1e-9) # Log magnitude
            spec = spec.transpose(0, 1) # [time, n_mels]

            # 3. Load MIDI
            pm = pretty_midi.PrettyMIDI(midi_path)
            fs = SAMPLE_RATE / HOP_LENGTH
            piano_roll = pm.get_piano_roll(fs=fs) # [128, time]
            
            # Align shapes
            target_len = spec.shape[0]
            current_roll_len = piano_roll.shape[1]
            
            # Prepare Label (88 keys standard)
            label = np.zeros((target_len, 88), dtype=np.float32)
            valid_len = min(target_len, current_roll_len)
            
            # Transpose and slice standard piano range (MIDI 21 to 108)
            roll_transposed = piano_roll.T 
            relevant_roll = roll_transposed[:valid_len, 21:109]
            label[:valid_len, :] = relevant_roll
            label = (label > 0).astype(np.float32)

            # 4. Random Crop
            if spec.shape[0] > self.sequence_length:
                start = np.random.randint(0, spec.shape[0] - self.sequence_length)
                end = start + self.sequence_length
                spec = spec[start:end]
                label = label[start:end]
            else:
                pad_len = self.sequence_length - spec.shape[0]
                if pad_len > 0:
                    spec = torch.nn.functional.pad(spec, (0, 0, 0, pad_len))
                    label = np.pad(label, ((0, pad_len), (0, 0)))

            return spec, torch.from_numpy(label)

        except Exception as e:
            logging.error(f"Error loading {audio_path}: {e}")
            # Return zeros in case of error to keep batch flowing (or handle in collate)
            # Returning a silent chunk
            return torch.zeros((self.sequence_length, N_BINS)), torch.zeros((self.sequence_length, 88))

# ==========================================
# 3. MODEL (CRNN)
# ==========================================
class BassTranscriber(nn.Module):
    def __init__(self, input_features, hidden_size, num_classes):
        super(BassTranscriber, self).__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)), 
            
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)), 
        )
        
        cnn_out_features = 32 * (input_features // 4)
        
        self.lstm = nn.LSTM(
            input_size=cnn_out_features,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.unsqueeze(1) # Add channel dim
        x = self.cnn(x)
        b, c, t, f = x.size()
        x = x.permute(0, 2, 1, 3).contiguous().view(b, t, -1)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return self.sigmoid(x)

# ==========================================
# 4. TRAINING LOOP
# ==========================================
def train(args):
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    train_dataset = BassDataset(args.train_audio, args.train_midi, sequence_length=SEQUENCE_LENGTH, augment=True)
    
    # Drop last to avoid issues with batch norm on small last batches
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, drop_last=True)
    
    model = BassTranscriber(input_features=N_BINS, hidden_size=256, num_classes=88).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    logging.info(f"Starting training on {DEVICE} with {len(train_dataset)} samples.")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for specs, labels in progress_bar:
            specs = specs.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(specs)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        logging.info(f"Epoch {epoch+1} Avg Loss: {avg_loss:.5f}")
        
        if (epoch + 1) % 5 == 0:
            save_path = os.path.join(args.checkpoint_dir, f"bass_model_ep{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            logging.info(f"Saved checkpoint: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_audio', type=str, required=True)
    parser.add_argument('--train_midi', type=str, required=True)
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    args = parser.parse_args()
    
    train(args)

