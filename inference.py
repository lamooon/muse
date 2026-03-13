#!/usr/bin/env python3
"""
Run chord recognition inference on one or more audio files.

Usage:
    # Single file → prints to stdout
    python inference.py audio/song.wav --checkpoint checkpoints/best.pt

    # Single file → save as .lab
    python inference.py audio/song.wav --checkpoint checkpoints/best.pt \
        --output predictions/song.lab

    # Directory of files → save all predictions
    python inference.py audio/ --checkpoint checkpoints/best.pt \
        --output_dir predictions/

    # With median filter smoothing (recommended)
    python inference.py audio/song.wav --checkpoint checkpoints/best.pt \
        --smooth median --smooth_window 9

Output format (.lab):
    0.000   1.163   C:maj
    1.163   2.791   A:min
    ...
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import yaml

from src.vocab import Vocabulary
from src.features.extract import extract_from_file, fps_from_config
from src.models.crnn import build_crnn
from src.utils.smooth import median_filter, make_uniform_transition, viterbi_decode, labels_to_intervals

AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aiff'}


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device: torch.device):
    """Load model and config from a checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt['config']
    vocab_type = ckpt.get('vocab_type', cfg['vocab']['type'])
    vocab = Vocabulary(vocab_type)
    model = build_crnn(cfg, n_classes=vocab.n_classes)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    model.to(device)
    return model, vocab, cfg


@torch.no_grad()
def predict_file(
    audio_path: str,
    model: torch.nn.Module,
    vocab: Vocabulary,
    cfg: dict,
    device: torch.device,
    smooth: str = 'median',
    smooth_window: int = 9,
) -> list[tuple[float, float, str]]:
    """
    Run inference on a single audio file.

    Returns:
        List of (start_sec, end_sec, chord_str) intervals.
    """
    feats, duration = extract_from_file(audio_path, cfg['audio'], feature='logmel')
    fps = fps_from_config(cfg['audio'])

    # Process in chunks to handle arbitrarily long files
    seq_len = cfg['training']['seq_len']
    n_frames = len(feats)
    all_logits = []

    # Pad to multiple of seq_len
    pad_len = (seq_len - n_frames % seq_len) % seq_len
    if pad_len > 0:
        feats = np.concatenate([feats, np.zeros((pad_len, feats.shape[1]), dtype=np.float32)])

    for start in range(0, len(feats), seq_len):
        chunk = feats[start:start + seq_len]
        chunk_t = torch.from_numpy(chunk).float().unsqueeze(0).to(device)  # (1, T, F)
        logits = model(chunk_t)  # (1, T, n_classes)
        all_logits.append(logits.squeeze(0).cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)[:n_frames]  # (n_frames, n_classes)

    # Decode
    if smooth == 'viterbi':
        log_probs = np.log(
            torch.softmax(torch.from_numpy(all_logits), dim=-1).numpy() + 1e-10
        )
        trans = make_uniform_transition(vocab.n_classes, self_loop=0.9)
        labels = viterbi_decode(log_probs, trans)
    else:
        labels = all_logits.argmax(axis=-1)
        if smooth == 'median':
            labels = median_filter(labels, window=smooth_window)

    min_dur = cfg['inference']['min_chord_duration']
    intervals = labels_to_intervals(labels, fps, min_duration=min_dur)

    return [(s, e, vocab.idx_to_chord(c)) for s, e, c in intervals]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def intervals_to_lab(intervals: list[tuple[float, float, str]]) -> str:
    lines = []
    for start, end, chord in intervals:
        lines.append(f"{start:.6f}\t{end:.6f}\t{chord}")
    return '\n'.join(lines) + '\n'


def save_lab(intervals, path: str):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        f.write(intervals_to_lab(intervals))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Chord recognition inference.')
    parser.add_argument('input', help='Audio file or directory.')
    parser.add_argument('--checkpoint', default='checkpoints/best.pt')
    parser.add_argument('--output', default=None,
                        help='Output .lab file (single file mode).')
    parser.add_argument('--output_dir', default=None,
                        help='Output directory (batch mode).')
    parser.add_argument('--config', default=None,
                        help='Config YAML override (default: use config embedded in checkpoint).')
    parser.add_argument('--smooth', choices=['none', 'median', 'viterbi'], default='median')
    parser.add_argument('--smooth_window', type=int, default=9,
                        help='Median filter window in frames (default: 9 ≈ 0.2s).')
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    if not os.path.exists(args.checkpoint):
        sys.exit(f"Checkpoint not found: {args.checkpoint}")

    model, vocab, cfg = load_model(args.checkpoint, device)

    # Override config from file if provided
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f))

    print(f"Model loaded | vocab={vocab} | device={device}")

    # Collect audio files
    if os.path.isdir(args.input):
        audio_files = [
            os.path.join(args.input, f)
            for f in sorted(os.listdir(args.input))
            if os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS
        ]
        if not audio_files:
            sys.exit(f"No audio files found in: {args.input}")
    else:
        audio_files = [args.input]

    for audio_path in audio_files:
        print(f"Processing: {audio_path}")
        try:
            intervals = predict_file(
                audio_path, model, vocab, cfg, device,
                smooth=args.smooth,
                smooth_window=args.smooth_window,
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        if args.output_dir or len(audio_files) > 1:
            out_dir = args.output_dir or 'predictions'
            stem = os.path.splitext(os.path.basename(audio_path))[0]
            out_path = os.path.join(out_dir, stem + '.lab')
            save_lab(intervals, out_path)
            print(f"  Saved → {out_path}")
        elif args.output:
            save_lab(intervals, args.output)
            print(f"  Saved → {args.output}")
        else:
            # Print to stdout
            print(intervals_to_lab(intervals), end='')


if __name__ == '__main__':
    main()
