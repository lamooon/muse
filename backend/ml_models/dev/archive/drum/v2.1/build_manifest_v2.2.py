#!/usr/bin/env python3
import os
import json
from pathlib import Path

def build_manifest():
    dataset_root = Path("/Volumes/T7/dataset/drum")
    pairs = []

    # 1. e-GMD
    egmd_dir = dataset_root / "e-gmd-v1.0.0"
    if egmd_dir.exists():
        for root, _, files in os.walk(egmd_dir):
            file_set = set(files)
            for f in files:
                if f.endswith('.wav') and not f.startswith('._'):
                    midi_name = f.rsplit('.', 1)[0] + '.midi'
                    if midi_name in file_set:
                        pairs.append({
                            "dataset": "e-gmd",
                            "audio": str(Path(root) / f),
                            "annotation": str(Path(root) / midi_name),
                            "ann_type": "midi"
                        })

    # 2. SLAKH
    slakh_dir = dataset_root / "slakh_drum"
    if slakh_dir.exists():
        for root, _, files in os.walk(slakh_dir):
            file_set = set(files)
            for f in files:
                if f == 'drums.flac':
                    if "drums.mid" in file_set:
                        pairs.append({
                            "dataset": "slakh",
                            "audio": str(Path(root) / f),
                            "annotation": str(Path(root) / "drums.mid"),
                            "ann_type": "midi"
                        })

    # 3. IDMT-SMT-DRUMS-V2
    idmt_dir = dataset_root / "IDMT-SMT-DRUMS-V2" / "audio"
    if idmt_dir.exists():
        for root, _, files in os.walk(idmt_dir):
            for f in files:
                if f.endswith('.wav') and not f.startswith('._'):
                    audio_path = Path(root) / f
                    pairs.append({
                        "dataset": "idmt-smt",
                        "audio": str(audio_path),
                        "annotation": "",
                        "ann_type": "idmt_wav"
                    })

    # Rough segment estimate (8s window, 4s hop)
    est_segments = 0
    for p in pairs:
        if p["dataset"] == "e-gmd":
            est_segments += 30   # ~2min avg track → ~30 segments
        elif p["dataset"] == "slakh":
            est_segments += 45   # ~3min avg → ~45 segments
        elif p["dataset"] == "idmt-smt":
            est_segments += 3    # short clips → ~3 segments
            
    print(f"Estimated output segments: ~{est_segments:,} (should be ~140k)")

    # Spot check
    print(f"\nSample entries:")
    for ds in ["e-gmd", "slakh", "idmt-smt"]:
        subset = [p for p in pairs if p["dataset"] == ds]
        if subset:
            p = subset[0]
            print(f"  [{ds}] {Path(p['audio']).name}")
            print(f"       ann: {Path(p['annotation']).name if p['annotation'] else '(runtime discovery)'}")

    # Save off-T7 for safety
    OUT_DIR = Path.home() / ".drum_curate_v2.2"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT = OUT_DIR / "curate_pairs.json"
    
    with open(OUT, "w") as f:
        json.dump(pairs, f, indent=1)
    print(f"\nSaved → {OUT}  ({len(pairs)} entries)")

if __name__ == "__main__":
    build_manifest()
