#!/usr/bin/env python3
"""
Training script for chord recognition models (CRNN or MERT).

Usage:
    # CRNN on log-mel features
    python train.py --preextracted data/prepared

    # MERT fine-tuning on waveforms
    python train.py --model mert --preextracted data/prepared_mert

    # Smoke-test with synthetic data
    python train.py --synthetic

    # Resume training from a checkpoint
    python train.py --model mert --preextracted data/prepared_mert --resume checkpoints/best.pt

Checkpoints are saved to:
    checkpoints/best.pt     ← best validation loss
    checkpoints/latest.pt   ← most recent epoch

Training log is printed to stdout; redirect to a file for persistence.
"""

from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.vocab import Vocabulary
from src.data.dataset import ChordDataset, SyntheticChordDataset, PreExtractedDataset, WaveformDataset
from src.models.crnn import build_crnn
from src.models.mert_chord import build_mert


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def frame_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Per-frame classification accuracy (ignoring N class? — No, count all)."""
    preds = logits.argmax(dim=-1)
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / total if total > 0 else 0.0


def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(state, path)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device, training: bool) -> tuple[float, float]:
    model.train(training)
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for feats, labels in loader:
            feats = feats.to(device)    # (B, T, n_mels)
            labels = labels.to(device)  # (B, T)

            logits = model(feats)       # (B, T, n_classes)

            # Reshape for cross-entropy: (B*T, n_classes) and (B*T,)
            # Truncate to min T — MERT's CNN kernel sizes mean its output length
            # can differ by ±1 from the label sequence length.
            B, T_logits, C = logits.shape
            T = min(T_logits, labels.shape[1])
            loss = criterion(logits[:, :T].reshape(B * T, C), labels[:, :T].reshape(B * T))

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item()
            total_acc += frame_accuracy(logits.detach(), labels)
            n_batches += 1

    return total_loss / max(n_batches, 1), total_acc / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--manifest', default='data/manifest.csv')
    parser.add_argument('--model', default='crnn', choices=['crnn', 'mert'],
                        help='Model architecture: crnn or mert.')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic random data (for pipeline testing).')
    parser.add_argument('--preextracted', default=None,
                        help='Path to pre-extracted dataset dir (from HF download).')
    parser.add_argument('--resume', default=None, help='Path to checkpoint to resume from.')
    parser.add_argument('--device', default=None,
                        help='Force device: cpu, cuda, mps. Default: auto-detect.')
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg['training']
    set_seed(train_cfg['seed'])

    # --- Device ---
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    # --- Vocabulary ---
    vocab = Vocabulary(cfg['vocab']['type'])
    print(f"Vocabulary: {vocab}")

    # --- Datasets ---
    use_mert = args.model == 'mert'

    if args.synthetic:
        print("Using SYNTHETIC data (smoke-test mode).")
        n_train, n_val = 400, 80
        train_ds = SyntheticChordDataset(vocab, cfg, n_samples=n_train, seq_len=train_cfg['seq_len'])
        val_ds   = SyntheticChordDataset(vocab, cfg, n_samples=n_val,   seq_len=train_cfg['seq_len'])
    elif args.preextracted and use_mert:
        # MERT: load waveforms for fine-tuning
        mert_cfg = cfg.get('mert', {})
        chunk_sec = mert_cfg.get('chunk_seconds', 10.0)
        print(f"Using MERT waveform dataset: {args.preextracted} (chunks={chunk_sec}s)")
        train_ds = WaveformDataset(
            args.preextracted, split='train', chunk_seconds=chunk_sec,
        )
        val_ds = WaveformDataset(
            args.preextracted, split='val', chunk_seconds=chunk_sec,
        )
    elif args.preextracted:
        # CRNN: load pre-extracted log-mel features
        print(f"Using pre-extracted dataset: {args.preextracted}")
        train_ds = PreExtractedDataset(
            args.preextracted, split='train', seq_len=train_cfg['seq_len'],
        )
        val_ds = PreExtractedDataset(
            args.preextracted, split='val', seq_len=train_cfg['seq_len'],
        )
    else:
        print(f"Loading manifest: {args.manifest}")
        cache_dir = os.path.join(cfg['paths']['data_dir'], 'cache')
        train_ds = ChordDataset(
            args.manifest, vocab, cfg, split='train',
            seq_len=train_cfg['seq_len'], augment=True, cache_dir=cache_dir,
        )
        val_ds = ChordDataset(
            args.manifest, vocab, cfg, split='val',
            seq_len=train_cfg['seq_len'], augment=False, cache_dir=cache_dir,
        )
    print(f"Train chunks: {len(train_ds)}, Val chunks: {len(val_ds)}")

    # --- DataLoaders ---
    batch_size = train_cfg['batch_size']
    if use_mert:
        # MERT needs smaller batches (waveforms are large)
        batch_size = cfg.get('mert', {}).get('batch_size', 4)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=train_cfg['num_workers'], pin_memory=(device.type == 'cuda'),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=train_cfg['num_workers'],
    )

    # --- Model ---
    if use_mert:
        model = build_mert(cfg, n_classes=vocab.n_classes).to(device)
        print(f"Model: MERT ({model.model_name})")
        print(f"  Total parameters: {model.total_parameters():,}")
        print(f"  Trainable parameters: {model.count_parameters():,}")
        print(f"  Fine-tuning last {model.finetune_layers} transformer layers + head")
    else:
        model = build_crnn(cfg, n_classes=vocab.n_classes).to(device)
        print(f"Model: CRNN — {model.count_parameters():,} parameters")

    # --- Loss ---
    weights = torch.ones(vocab.n_classes, device=device)
    weights[0] = 0.5
    criterion = nn.CrossEntropyLoss(weight=weights)

    # --- Optimizer ---
    # Only optimize trainable parameters (MERT freezes most of its layers)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = cfg.get('mert', {}).get('lr', 1e-4) if use_mert else train_cfg['lr']
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=lr,
        weight_decay=train_cfg['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5,
    )

    start_epoch = 0
    best_val_loss = float('inf')

    # --- Resume ---
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        print(f"  Resumed at epoch {start_epoch}, best val loss {best_val_loss:.4f}")

    ckpt_dir = cfg['paths']['checkpoints_dir']
    best_path = os.path.join(ckpt_dir, 'best.pt')
    latest_path = os.path.join(ckpt_dir, 'latest.pt')

    # --- Training loop ---
    patience_counter = 0
    for epoch in range(start_epoch, train_cfg['epochs']):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        val_loss, val_acc     = run_epoch(model, val_loader,   criterion, optimizer, device, training=False)

        scheduler.step(val_loss)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch+1:03d}/{train_cfg['epochs']} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )

        state = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'best_val_loss': best_val_loss,
            'config': cfg,
            'vocab_type': vocab.vocab_type,
            'model_type': args.model,
        }
        save_checkpoint(state, latest_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            state['best_val_loss'] = best_val_loss
            save_checkpoint(state, best_path)
            print(f"  ✓ New best model saved ({best_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= train_cfg['patience']:
                print(f"Early stopping after {patience_counter} epochs without improvement.")
                break

    print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"Best checkpoint: {best_path}")


if __name__ == '__main__':
    main()
