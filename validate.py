#!/usr/bin/env python3
"""
Dry-run pipeline validation.

Verifies that every component (config, vocab, features, model, dataset,
inference output, evaluation parsing) works correctly before you touch
real data. Run this after install and before training.

Usage:
    python validate.py
    python validate.py --config config/default.yaml

Expected output: all checks pass with ✓. Any ✗ means something is broken
and must be fixed before proceeding.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback

import numpy as np
import yaml


def check(name: str, fn):
    """Run a check function and report pass/fail."""
    try:
        fn()
        print(f"  ✓ {name}")
        return True
    except Exception as e:
        print(f"  ✗ {name}")
        traceback.print_exc()
        print()
        return False


def main():
    parser = argparse.ArgumentParser(description='Validate the chord recognition pipeline.')
    parser.add_argument('--config', default='config/default.yaml')
    args = parser.parse_args()

    passed = 0
    failed = 0

    def tally(ok: bool):
        nonlocal passed, failed
        if ok:
            passed += 1
        else:
            failed += 1

    # ------------------------------------------------------------------
    print("1. Config loading")
    # ------------------------------------------------------------------
    cfg = None

    def check_config():
        nonlocal cfg
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        assert 'audio' in cfg, "Missing 'audio' section"
        assert 'model' in cfg, "Missing 'model' section"
        assert 'training' in cfg, "Missing 'training' section"
        assert 'vocab' in cfg, "Missing 'vocab' section"
        assert 'inference' in cfg, "Missing 'inference' section"
        assert 'paths' in cfg, "Missing 'paths' section"
        assert cfg['audio']['n_mels'] > 0
        assert cfg['audio']['hop_length'] > 0
        assert cfg['audio']['sample_rate'] > 0

    tally(check("config loads and has required sections", check_config))

    # ------------------------------------------------------------------
    print("\n2. Vocabulary")
    # ------------------------------------------------------------------
    from src.vocab import Vocabulary

    vocab = None

    def check_vocab_init():
        nonlocal vocab
        vocab = Vocabulary(cfg['vocab']['type'])
        expected = 25 if cfg['vocab']['type'] == 'majmin' else 37
        assert vocab.n_classes == expected, (
            f"Expected {expected} classes, got {vocab.n_classes}"
        )

    tally(check("vocabulary creates correct number of classes", check_vocab_init))

    def check_vocab_majmin():
        v = Vocabulary('majmin')
        assert v.n_classes == 25, f"majmin should have 25 classes, got {v.n_classes}"
        # C:maj should be class 1
        assert v.chord_to_idx('C:maj') == 1, f"C:maj → {v.chord_to_idx('C:maj')}, expected 1"
        assert v.chord_to_idx('C:min') == 13, f"C:min → {v.chord_to_idx('C:min')}, expected 13"
        assert v.chord_to_idx('N') == 0
        assert v.chord_to_idx('X') == 0
        # Dominant 7th collapses to major in majmin vocab
        assert v.chord_to_idx('C:7') == 1, f"C:7 in majmin → {v.chord_to_idx('C:7')}, expected 1 (maj)"

    tally(check("majmin vocab (25 classes) maps correctly", check_vocab_majmin))

    def check_vocab_majmin7():
        v = Vocabulary('majmin7')
        assert v.n_classes == 37, f"majmin7 should have 37 classes, got {v.n_classes}"
        assert v.chord_to_idx('C:7') == 25, f"C:7 → {v.chord_to_idx('C:7')}, expected 25"
        assert v.chord_to_idx('G:7') == 32, f"G:7 → {v.chord_to_idx('G:7')}, expected 32"
        assert v.idx_to_chord(25) == 'C:7'
        assert v.idx_to_chord(0) == 'N'

    tally(check("majmin7 vocab (37 classes) maps dom7 correctly", check_vocab_majmin7))

    def check_vocab_shorthands():
        v = Vocabulary('majmin7')
        # Shorthand without colon
        assert v.chord_to_idx('Am') == v.chord_to_idx('A:min'), "Am != A:min"
        assert v.chord_to_idx('G7') == v.chord_to_idx('G:7'), "G7 != G:7"
        assert v.chord_to_idx('Bb:maj') == v.chord_to_idx('Bb'), "Bb:maj != Bb"
        assert v.chord_to_idx('Cmaj7') != 0, "Cmaj7 should not map to N"
        assert v.chord_to_idx('Cmin') == v.chord_to_idx('C:min'), "Cmin != C:min"
        assert v.chord_to_idx('Cmin7') == v.chord_to_idx('C:min'), "Cmin7 should map to C:min"
        # Enharmonics
        assert v.chord_to_idx('Db:maj') == v.chord_to_idx('C#:maj'), "Db != C#"
        assert v.chord_to_idx('Eb:min') == v.chord_to_idx('D#:min'), "Eb:min != D#:min"
        # Bass note stripping
        assert v.chord_to_idx('C:maj/5') == v.chord_to_idx('C:maj'), "C:maj/5 != C:maj"

    tally(check("shorthand and enharmonic parsing", check_vocab_shorthands))

    # ------------------------------------------------------------------
    print("\n3. Feature extraction shapes")
    # ------------------------------------------------------------------
    import torch

    def check_feature_shapes():
        from src.features.extract import extract_logmel, extract_chroma
        # 1 second of silence at 22050 Hz
        y = np.zeros(22050, dtype=np.float32)
        sr = cfg['audio']['sample_rate']
        hop = cfg['audio']['hop_length']
        expected_frames = 1 + len(y) // hop  # librosa STFT frame count

        log_mel = extract_logmel(y, sample_rate=sr, hop_length=hop,
                                  n_fft=cfg['audio']['n_fft'],
                                  n_mels=cfg['audio']['n_mels'],
                                  fmin=cfg['audio']['fmin'],
                                  fmax=cfg['audio']['fmax'])
        assert log_mel.shape[1] == cfg['audio']['n_mels'], (
            f"log_mel shape {log_mel.shape}, expected (T, {cfg['audio']['n_mels']})"
        )
        assert log_mel.dtype == np.float32
        assert abs(log_mel.shape[0] - expected_frames) <= 1, (
            f"Frame count {log_mel.shape[0]} too far from expected {expected_frames}"
        )

        chroma = extract_chroma(y, sample_rate=sr, hop_length=hop,
                                 n_fft=cfg['audio']['n_fft'])
        assert chroma.shape[1] == 12, f"chroma shape {chroma.shape}, expected (T, 12)"
        assert chroma.dtype == np.float32

    tally(check("log-mel and chroma shapes match config", check_feature_shapes))

    # ------------------------------------------------------------------
    print("\n4. Model forward pass")
    # ------------------------------------------------------------------
    import torch
    from src.models.crnn import build_crnn

    def check_model_forward():
        model = build_crnn(cfg, n_classes=vocab.n_classes)
        B, T, F = 2, cfg['training']['seq_len'], cfg['audio']['n_mels']
        x = torch.randn(B, T, F)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (B, T, vocab.n_classes), (
            f"Model output shape {logits.shape}, expected ({B}, {T}, {vocab.n_classes})"
        )

    tally(check("CRNN forward: (B, T, n_mels) → (B, T, n_classes)", check_model_forward))

    def check_model_params():
        model = build_crnn(cfg, n_classes=vocab.n_classes)
        n_params = model.count_parameters()
        assert n_params > 0, "Model has 0 parameters"
        assert n_params < 50_000_000, f"Model has {n_params:,} params — suspiciously large"

    tally(check(f"model parameter count is reasonable", check_model_params))

    # ------------------------------------------------------------------
    print("\n5. Synthetic dataset + training step")
    # ------------------------------------------------------------------
    from src.data.dataset import SyntheticChordDataset

    def check_synthetic_dataset():
        ds = SyntheticChordDataset(vocab, cfg, n_samples=8,
                                    seq_len=cfg['training']['seq_len'])
        assert len(ds) == 8
        feats, labels = ds[0]
        assert feats.shape == (cfg['training']['seq_len'], cfg['audio']['n_mels'])
        assert labels.shape == (cfg['training']['seq_len'],)
        assert feats.dtype == torch.float32
        assert labels.dtype == torch.int64
        assert labels.min() >= 0
        assert labels.max() < vocab.n_classes

    tally(check("synthetic dataset produces correct shapes and dtypes", check_synthetic_dataset))

    def check_training_step():
        import torch.nn as nn
        model = build_crnn(cfg, n_classes=vocab.n_classes)
        model.train()
        ds = SyntheticChordDataset(vocab, cfg, n_samples=4,
                                    seq_len=cfg['training']['seq_len'])
        from torch.utils.data import DataLoader
        loader = DataLoader(ds, batch_size=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        feats, labels = next(iter(loader))
        logits = model(feats)
        B, T, C = logits.shape
        loss = criterion(logits.view(B * T, C), labels.view(B * T))
        loss.backward()
        optimizer.step()
        assert loss.item() > 0, "Loss should be positive"

    tally(check("one training step completes without error", check_training_step))

    # ------------------------------------------------------------------
    print("\n6. Annotation parsing")
    # ------------------------------------------------------------------
    from src.data.annotations import parse_lab, intervals_to_frames

    def check_annotation_parsing():
        # Write a small .lab file and parse it
        with tempfile.NamedTemporaryFile(mode='w', suffix='.lab', delete=False) as f:
            f.write("0.000000\t1.000000\tC:maj\n")
            f.write("1.000000\t2.500000\tA:min\n")
            f.write("2.500000\t3.000000\tG:7\n")
            lab_path = f.name

        try:
            intervals = parse_lab(lab_path)
            assert len(intervals) == 3, f"Expected 3 intervals, got {len(intervals)}"
            assert intervals[0] == (0.0, 1.0, 'C:maj')
            assert intervals[2] == (2.5, 3.0, 'G:7')

            fps = cfg['audio']['sample_rate'] / cfg['audio']['hop_length']
            labels = intervals_to_frames(intervals, vocab, fps, total_duration=3.0)
            assert labels.dtype == np.int64
            assert len(labels) > 0
            # First frame should be C:maj
            assert labels[0] == vocab.chord_to_idx('C:maj'), (
                f"Frame 0 label {labels[0]}, expected {vocab.chord_to_idx('C:maj')}"
            )
        finally:
            os.unlink(lab_path)

    tally(check("parse .lab file → frame labels", check_annotation_parsing))

    # ------------------------------------------------------------------
    print("\n7. Inference output format")
    # ------------------------------------------------------------------
    from src.utils.smooth import median_filter, labels_to_intervals

    def check_inference_output():
        fps = cfg['audio']['sample_rate'] / cfg['audio']['hop_length']
        # Simulate model output: 100 frames of random labels
        labels = np.random.randint(0, vocab.n_classes, size=100).astype(np.int64)
        smoothed = median_filter(labels, window=9)
        assert smoothed.shape == labels.shape
        assert smoothed.dtype == np.int64

        intervals = labels_to_intervals(smoothed, fps,
                                         min_duration=cfg['inference']['min_chord_duration'])
        assert len(intervals) > 0, "No intervals produced"
        for start, end, cls_idx in intervals:
            assert isinstance(start, float)
            assert isinstance(end, float)
            assert end > start, f"Invalid interval: {start} >= {end}"
            assert 0 <= cls_idx < vocab.n_classes

        # Check .lab format output
        lines = []
        for s, e, c in intervals:
            chord_str = vocab.idx_to_chord(c)
            lines.append(f"{s:.6f}\t{e:.6f}\t{chord_str}")
        lab_text = '\n'.join(lines) + '\n'
        # Verify it can be re-parsed
        with tempfile.NamedTemporaryFile(mode='w', suffix='.lab', delete=False) as f:
            f.write(lab_text)
            lab_path = f.name
        try:
            re_parsed = parse_lab(lab_path)
            assert len(re_parsed) == len(intervals), (
                f"Round-trip parse: {len(re_parsed)} intervals, expected {len(intervals)}"
            )
        finally:
            os.unlink(lab_path)

    tally(check("smoothing → intervals → .lab round-trip", check_inference_output))

    # ------------------------------------------------------------------
    print("\n8. Evaluation parsing compatibility")
    # ------------------------------------------------------------------

    def check_eval_parsing():
        # Write a prediction and reference .lab file, verify evaluate.py can parse them
        with tempfile.TemporaryDirectory() as tmpdir:
            pred_path = os.path.join(tmpdir, 'test.lab')
            ref_path = os.path.join(tmpdir, 'test_ref.lab')

            with open(pred_path, 'w') as f:
                f.write("0.000000\t1.500000\tC:maj\n")
                f.write("1.500000\t3.000000\tA:min\n")

            with open(ref_path, 'w') as f:
                f.write("0.000000\t1.000000\tC:maj\n")
                f.write("1.000000\t3.000000\tA:min\n")

            from evaluate import evaluate_pair
            result = evaluate_pair(pred_path, ref_path)
            assert 'wcsr' in result, f"Missing 'wcsr' in result: {result}"
            assert 'root' in result, f"Missing 'root' in result: {result}"
            assert 0.0 <= result['wcsr'] <= 1.0, f"WCSR out of range: {result['wcsr']}"

    tally(check("evaluate_pair produces valid WCSR on test .lab files", check_eval_parsing))

    # ------------------------------------------------------------------
    print("\n9. Baseline model")
    # ------------------------------------------------------------------
    from src.models.baseline import ChromaTemplateBaseline

    def check_baseline():
        baseline = ChromaTemplateBaseline(vocab, threshold=0.5)
        # Random chroma input
        chroma = np.random.rand(50, 12).astype(np.float32)
        norms = np.linalg.norm(chroma, axis=1, keepdims=True)
        chroma = chroma / (norms + 1e-8)
        labels = baseline.predict(chroma)
        assert labels.shape == (50,)
        assert labels.dtype == np.int64
        assert labels.min() >= 0
        assert labels.max() < vocab.n_classes

    tally(check("baseline template matching produces valid labels", check_baseline))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*50}")
    total = passed + failed
    print(f"Results: {passed}/{total} passed, {failed}/{total} failed")
    if failed > 0:
        print("FIX ALL FAILURES before proceeding with training.")
        sys.exit(1)
    else:
        print("All checks passed. Pipeline is ready.")
        sys.exit(0)


if __name__ == '__main__':
    main()
