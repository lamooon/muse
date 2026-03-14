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
from src.features.extract import extract_from_file, fps_from_config, load_audio
from src.models.crnn import build_crnn
from src.models.mert_chord import build_mert, MERT_SAMPLE_RATE, MERT_STRIDE
from src.utils.smooth import median_filter, make_uniform_transition, viterbi_decode, labels_to_intervals
from src.utils.chord_lm import load_chord_lm

AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aiff'}


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device: torch.device):
    """Load model and config from a checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt['config']
    vocab_type = ckpt.get('vocab_type', cfg['vocab']['type'])
    model_type = ckpt.get('model_type', 'crnn')
    vocab = Vocabulary(vocab_type)

    if model_type == 'mert':
        model = build_mert(cfg, n_classes=vocab.n_classes)
    else:
        model = build_crnn(cfg, n_classes=vocab.n_classes)

    model.load_state_dict(ckpt['model_state'])
    model.eval()
    model.to(device)
    return model, vocab, cfg, model_type


@torch.no_grad()
def predict_file(
    audio_path: str,
    model: torch.nn.Module,
    vocab: Vocabulary,
    cfg: dict,
    device: torch.device,
    model_type: str = 'crnn',
    smooth: str = 'median',
    smooth_window: int = 9,
    transition_matrix: np.ndarray | None = None,
) -> list[tuple[float, float, str]]:
    """
    Run inference on a single audio file.

    Returns:
        List of (start_sec, end_sec, chord_str) intervals.
    """
    if model_type == 'mert':
        return _predict_mert(audio_path, model, vocab, cfg, device, smooth, smooth_window, transition_matrix)
    else:
        return _predict_crnn(audio_path, model, vocab, cfg, device, smooth, smooth_window, transition_matrix)


def _predict_crnn(audio_path, model, vocab, cfg, device, smooth, smooth_window, transition_matrix):
    """CRNN inference: extract log-mel, process in seq_len chunks."""
    feats, duration = extract_from_file(audio_path, cfg['audio'], feature='logmel')
    fps = fps_from_config(cfg['audio'])

    seq_len = cfg['training']['seq_len']
    n_frames = len(feats)
    all_logits = []

    pad_len = (seq_len - n_frames % seq_len) % seq_len
    if pad_len > 0:
        feats = np.concatenate([feats, np.zeros((pad_len, feats.shape[1]), dtype=np.float32)])

    for start in range(0, len(feats), seq_len):
        chunk = feats[start:start + seq_len]
        chunk_t = torch.from_numpy(chunk).float().unsqueeze(0).to(device)
        logits = model(chunk_t)
        all_logits.append(logits.squeeze(0).cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)[:n_frames]
    return _decode_logits(all_logits, vocab, fps, cfg, smooth, smooth_window, transition_matrix)


def _predict_mert(audio_path, model, vocab, cfg, device, smooth, smooth_window, transition_matrix):
    """MERT inference: load waveform at 24kHz, process in chunks."""
    y, sr = load_audio(audio_path, sample_rate=MERT_SAMPLE_RATE)
    fps = MERT_SAMPLE_RATE / MERT_STRIDE  # 75 Hz
    n_frames = len(y) // MERT_STRIDE

    mert_cfg = cfg.get('mert', {})
    chunk_seconds = mert_cfg.get('chunk_seconds', 10.0)
    chunk_samples = int(chunk_seconds * MERT_SAMPLE_RATE)

    all_logits = []

    pad_len = (chunk_samples - len(y) % chunk_samples) % chunk_samples
    if pad_len > 0:
        y = np.concatenate([y, np.zeros(pad_len, dtype=np.float32)])

    for start in range(0, len(y), chunk_samples):
        chunk = y[start:start + chunk_samples]
        chunk_t = torch.from_numpy(chunk).float().unsqueeze(0).to(device)
        logits = model(chunk_t)
        all_logits.append(logits.squeeze(0).cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)[:n_frames]
    return _decode_logits(all_logits, vocab, fps, cfg, smooth, smooth_window, transition_matrix)


def _decode_logits(all_logits, vocab, fps, cfg, smooth, smooth_window, transition_matrix=None):
    """Common decoding: logits → smoothed labels → intervals."""
    if smooth == 'viterbi':
        log_probs = torch.log_softmax(
            torch.from_numpy(all_logits).float(), dim=-1
        ).numpy()
        if transition_matrix is not None:
            trans = transition_matrix
        else:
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
    parser.add_argument('--chord_lm', default=None,
                        help='Path to chord LM JSON (for viterbi decoding with learned transitions).')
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

    model, vocab, cfg, model_type = load_model(args.checkpoint, device)

    # Override config from file if provided
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f))

    # Load chord LM transition matrix if provided
    transition_matrix = None
    if args.chord_lm:
        if not os.path.exists(args.chord_lm):
            sys.exit(f"Chord LM not found: {args.chord_lm}")
        transition_matrix, lm_meta = load_chord_lm(args.chord_lm)
        print(f"Loaded chord LM from {args.chord_lm} (vocab={lm_meta['vocab_type']})")

    print(f"Model loaded | type={model_type} | vocab={vocab} | device={device}")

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
                model_type=model_type,
                smooth=args.smooth,
                smooth_window=args.smooth_window,
                transition_matrix=transition_matrix,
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
