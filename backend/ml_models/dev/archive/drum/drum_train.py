import torch
import torchaudio.transforms as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import h5py
import numpy as np
import os
import math
from tqdm import tqdm

# --- CONFIGURATION ---
# Increased Batch Size for GPU Farm (Set to 64 if you run out of VRAM)
BATCH_SIZE = 128 
# Start with a standard LR, let the Scheduler reduce it later
LEARNING_RATE = 3e-4 
# Set high, let Early Stopping kill it if it finishes early
NUM_EPOCHS = 150 
H5_FILE = "processed_drums_cnnsa.h5"
MODEL_SAVE_PATH = "drum_transcriber_cnnsa_best.pth"
NUM_CLASSES = 9

# --- DATASET ---
class H5DrumDataset(Dataset):
    def __init__(self, h5_path, augment=False):
        self.h5_path = h5_path
        self.augment = augment
        with h5py.File(self.h5_path, 'r') as f:
            self.length = f['mels'].shape[0]
        
        # SpecAugment Transforms
        if augment:
            self.freq_mask = T.FrequencyMasking(freq_mask_param=10)
            self.time_mask = T.TimeMasking(time_mask_param=15)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, 'r') as f:
            # Mel Shape: (Freq=64, Time_Spec)
            mel = torch.tensor(f['mels'][idx], dtype=torch.float32)
            
            # Apply SpecAugment if enabled (Expects channel dim: [1, Freq, Time] or similar)
            # Current mel: [64, Time]
            if self.augment:
                # Add channel dim for transform: [1, 64, Time]
                mel = mel.unsqueeze(0)
                mel = self.freq_mask(mel)
                mel = self.time_mask(mel)
                # Remove channel dim
                mel = mel.squeeze(0)
            # Target Shape: (Time_Target, 9)
            target = torch.tensor(f['targets'][idx], dtype=torch.float32)

        # --- ALIGNMENT ---
        # CNNSA pooling factor is 4 (2*2*1*1)
        target_time_dim = mel.shape[1] // 4
        
        target = target.transpose(0, 1).unsqueeze(0) 
        target = torch.nn.functional.interpolate(
            target, 
            size=target_time_dim, 
            mode='linear', 
            align_corners=False
        )
        target = target.squeeze(0).transpose(0, 1)
        target = (target > 0.5).float()

        return mel, target

# --- HELPER: POSITIONAL ENCODING ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :].unsqueeze(1)

# --- MODEL: CNNSA (Beefed Up) ---
class CNNSA(nn.Module):
    def __init__(self, input_freq_bins=64, num_classes=9, d_model=512, nhead=8, num_layers=3):
        super(CNNSA, self).__init__()
        
        # 1. CNN Feature Extractor
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, d_model, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(d_model)

        # Pooling
        self.pool_sq = nn.MaxPool2d(2, 2)
        self.pool_freq = nn.MaxPool2d((2, 1))

        # Calculate Flatten Dimension
        # 64 -> 32 -> 16 -> 8 -> 4
        cnn_output_height = input_freq_bins // (2**4) 
        self.cnn_flatten_dim = d_model * cnn_output_height
        
        # 2. Transformer
        self.projection = nn.Linear(self.cnn_flatten_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Increased dropout slightly to prevent overfitting with larger model
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=1024, dropout=0.2)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # 3. Classification Head
        self.fc1 = nn.Linear(d_model, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.unsqueeze(1) 
        
        x = self.pool_sq(F.relu(self.bn1(self.conv1(x))))
        x = self.pool_sq(F.relu(self.bn2(self.conv2(x))))
        x = self.pool_freq(F.relu(self.bn3(self.conv3(x))))
        x = self.pool_freq(F.relu(self.bn4(self.conv4(x))))
        
        b, c, f, t = x.shape
        x = x.permute(3, 0, 1, 2).contiguous().view(t, b, c * f) 
        
        x = self.projection(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        
        x = x.permute(1, 0, 2) # [Batch, Time, d_model]
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return self.sigmoid(x)

# --- TRAINING LOOP ---
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(H5_FILE):
        print(f"Error: {H5_FILE} not found. Run drum.py first.")
        return

    full_dataset = H5DrumDataset(H5_FILE, augment=True)
    
    train_size = int(0.85 * len(full_dataset)) # 85/15 split for more training data
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # High num_workers for GPU farm
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

    # Initialize Larger Model
    model = CNNSA(input_freq_bins=64, num_classes=NUM_CLASSES, d_model=512, nhead=8, num_layers=3).to(device)
    
    if torch.cuda.device_count() > 1:
        print(f"--> Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # SCHEDULER: Reduces LR if validation loss stops improving
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    criterion = nn.BCELoss() 

    # EARLY STOPPING VARS
    best_val_loss = float('inf')
    patience_limit = 15
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
        for mels, targets in loop:
            mels, targets = mels.to(device), targets.to(device)
            
            outputs = model(mels) 
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for mels, targets in val_loader:
                mels, targets = mels.to(device), targets.to(device)
                outputs = model(mels)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        
        # Step Scheduler
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Save Best Model & Early Stopping Logic
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0 # Reset counter
            
            state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state_dict, MODEL_SAVE_PATH)
            print(f"--> Saved best model to {MODEL_SAVE_PATH}")
        else:
            patience_counter += 1
            print(f"--> No improvement. Patience: {patience_counter}/{patience_limit}")
            
            if patience_counter >= patience_limit:
                print("--> Early stopping triggered. Training finished.")
                break

if __name__ == "__main__":
    train()
