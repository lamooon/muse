#!/usr/bin/env python3
"""
curate_drum_v2.2.py — Drum data curation → TAR SHARDS (SSD-friendly)

Fixes T7 throttling by buffering segments in RAM and flushing
as tar shards (~500 segments each) instead of individual .npz files.
Each shard is one large sequential write — no SSD controller stalls.

Tar format is WebDataset-native: each entry is {key}.npz containing
arrays: audio(128000,), onsets(800,9), frames(800,9) float32.

State/resume on internal SSD:  ~/.drum_curate_v2.2/
Reuses manifest from:          ~/.drum_curate_v2.2/curate_pairs.json
"""

import os, sys, io, json, argparse, warnings, time, traceback, tarfile
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import librosa
import pretty_midi
import xml.etree.ElementTree as ET

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════
#  DRUM CLASS TAXONOMY  (9 classes)
# ════════════════════════════════════════════════════════════════

DRUM_CLASSES = [
    "kick", "snare", "closed_hh", "open_hh",
    "low_tom", "mid_tom", "high_tom", "crash", "ride",
]
NUM_CLASSES = len(DRUM_CLASSES)

GM_DRUM_MAP: Dict[int, int] = {
    35: 0, 36: 0,
    38: 1, 40: 1, 37: 1, 39: 1,
    42: 2, 44: 2, 22: 2,
    46: 3, 26: 3,
    41: 4, 43: 4,
    45: 5, 47: 5,
    48: 6, 50: 6,
    49: 7, 52: 7, 55: 7, 57: 7,
    51: 8, 53: 8, 59: 8,
}

DRUM_SUSTAIN_SEC = {
    0: 0.15, 1: 0.15, 2: 0.10, 3: 0.30, 4: 0.40,
    5: 0.35, 6: 0.30, 7: 1.00, 8: 0.80,
}

IDMT_INSTRUMENT_MAP = {"KD": 0, "SD": 1, "HH": 2}


@dataclass
class CurationConfig:
    output_dir:       Path  = Path("/Volumes/T7/dataset/drum/curated_v2.2")
    state_dir:        Path  = Path.home() / ".drum_curate_v2.2"
    manifest_path:    Path  = Path.home() / ".drum_curate_v2.2" / "curate_pairs.json"
    sample_rate:      int   = 16_000
    frame_rate:       int   = 100
    segment_duration: float = 8.0
    segment_hop:      float = 4.0
    shard_size:       int   = 500
    cooldown_secs:    float = 15.0
    fallback_dir:     Path  = Path.home() / "drum_curated_overflow"

    @property
    def segment_samples(self) -> int:
        return int(self.segment_duration * self.sample_rate)

    @property
    def hop_samples(self) -> int:
        return int(self.segment_hop * self.sample_rate)

    @property
    def segment_frames(self) -> int:
        return int(self.segment_duration * self.frame_rate)


# ════════════════════════════════════════════════════════════════
#  ANNOTATION PARSING
# ════════════════════════════════════════════════════════════════

def parse_drum_midi(midi_path: str):
    events = []
    midi_notes = []
    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception:
        return events, midi_notes
    for inst in pm.instruments:
        if not inst.is_drum:
            continue
        for note in inst.notes:
            if note.pitch in GM_DRUM_MAP:
                cls = GM_DRUM_MAP[note.pitch]
                events.append((note.start, cls))
                midi_notes.append((note.start, note.end, cls))
    events.sort(key=lambda x: x[0])
    midi_notes.sort(key=lambda x: x[0])
    return events, midi_notes


def parse_idmt_wav(wav_path: str) -> List[Tuple[float, int]]:
    events = []
    wav = Path(wav_path)
    base = wav.name.rsplit(".", 1)[0]

    ann_dir = None
    curr = wav.parent
    while curr != curr.parent:
        if curr.name == "audio":
            ann_dir = curr.parent / "annotation_xml"
            break
        curr = curr.parent

    if not ann_dir or not ann_dir.exists():
        return events

    if "#MIX" in base:
        base_name = base.split("#")[0]
        for inst_code in ("KD", "SD", "HH"):
            class_idx = IDMT_INSTRUMENT_MAP[inst_code]
            for candidate in [
                ann_dir / f"{base_name}#{inst_code}.xml",
                ann_dir / f"{base_name}#{inst_code}#train.xml",
                ann_dir / f"{base_name}_{inst_code}.xml",
            ]:
                if candidate.exists():
                    events += _parse_xml_onsets(str(candidate), class_idx)
                    break
    else:
        inst_code = None
        if "KD" in base:
            inst_code = "KD"
        elif "SD" in base:
            inst_code = "SD"
        elif "HH" in base:
            inst_code = "HH"
        if inst_code:
            class_idx = IDMT_INSTRUMENT_MAP[inst_code]
            xml_path = ann_dir / f"{base}.xml"
            if not xml_path.exists():
                xml_path = ann_dir / f"{base.replace('#train', '')}.xml"
            if xml_path.exists():
                events = _parse_xml_onsets(str(xml_path), class_idx)

    events.sort(key=lambda x: x[0])
    return events


def _parse_xml_onsets(xml_path: str, class_idx: int) -> List[Tuple[float, int]]:
    events = []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception:
        return events

    for tag in ["onsetSec", "ONSET_SEC", "onset", "time", "Time"]:
        found = False
        for elem in root.iter(tag):
            try:
                t = float(elem.text.strip())
                events.append((t, class_idx))
                found = True
            except Exception:
                pass
        if found:
            return events

    for elem in root.iter():
        try:
            t = float(elem.text.strip())
            if 0.0 <= t < 600.0:
                events.append((t, class_idx))
        except Exception:
            pass
    return events


# ════════════════════════════════════════════════════════════════
#  LABEL GENERATION
# ════════════════════════════════════════════════════════════════

def events_to_onsets(events, T, frame_rate=100) -> np.ndarray:
    onsets = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    for t_sec, cls in events:
        if cls < 0 or cls >= NUM_CLASSES:
            continue
        f = int(round(t_sec * frame_rate))
        if 0 <= f < T:
            onsets[f, cls] = 1.0
    return onsets


def events_to_frames(events, midi_notes, T, frame_rate=100) -> np.ndarray:
    frames = np.zeros((T, NUM_CLASSES), dtype=np.float32)

    if midi_notes is not None and len(midi_notes) > 0:
        for start_sec, end_sec, cls in midi_notes:
            if cls < 0 or cls >= NUM_CLASSES:
                continue
            sf = int(round(start_sec * frame_rate))
            ef = max(sf + 1, int(round(end_sec * frame_rate)))
            sf = max(0, sf)
            ef = min(T, ef)
            frames[sf:ef, cls] = 1.0
    else:
        for t_sec, cls in events:
            if cls < 0 or cls >= NUM_CLASSES:
                continue
            sustain = DRUM_SUSTAIN_SEC.get(cls, 0.15)
            sf = int(round(t_sec * frame_rate))
            ef = int(round((t_sec + sustain) * frame_rate))
            sf = max(0, sf)
            ef = min(T, ef)
            frames[sf:ef, cls] = 1.0

    return frames


# ════════════════════════════════════════════════════════════════
#  SHARD WRITER
# ════════════════════════════════════════════════════════════════

def _flush_shard(shard_buffer, shard_idx, shard_dir, fallback_dir):
    """Write buffered segments as a single tar shard."""
    import shutil
    try:
        free_bytes = shutil.disk_usage(shard_dir).free
    except Exception:
        free_bytes = 100 * 1024**3
        
    if free_bytes < 5 * 1024**3:
        target_dir = fallback_dir / "shards"
        target_dir.mkdir(parents=True, exist_ok=True)
    else:
        target_dir = shard_dir

    shard_path = target_dir / f"shard_{shard_idx:05d}.tar"
    tmp_path = target_dir / f"shard_{shard_idx:05d}.tar.tmp"

    with tarfile.open(str(tmp_path), "w") as tar:
        for key, npz_bytes in shard_buffer:
            info = tarfile.TarInfo(name=f"{key}.npz")
            info.size = len(npz_bytes)
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(npz_bytes))

    # Atomic rename — shard is either complete or absent
    os.replace(tmp_path, shard_path)

    size_mb = shard_path.stat().st_size / 1e6
    print(f"  📦 {shard_path.name}: {len(shard_buffer)} segments, {size_mb:.1f}MB")
    sys.stdout.flush()
    return size_mb


# ════════════════════════════════════════════════════════════════
#  CHECKPOINT (internal SSD only)
# ════════════════════════════════════════════════════════════════

def _checkpoint(processed_set, new_files, new_mappings,
                seg_idx, shard_idx, processed_path, state_path, cfg):
    """Atomically save resume state to internal Mac SSD."""
    processed_set.update(new_files)

    if new_mappings:
        with open(cfg.state_dir / "segment_mapping.csv", "a") as f:
            f.write("\n".join(new_mappings) + "\n")

    tmp = processed_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(list(processed_set), f)
    os.replace(tmp, processed_path)

    tmp = state_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump({"segment_index": seg_idx, "shard_index": shard_idx}, f)
    os.replace(tmp, state_path)

    print(f"  💾 State: {len(processed_set)} files, "
          f"seg={seg_idx}, shard={shard_idx}")
    sys.stdout.flush()


# ════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ════════════════════════════════════════════════════════════════

def curate(cfg: CurationConfig):
    print("=" * 72)
    print("  DRUM DATA CURATION V2.2 — TAR SHARD OUTPUT")
    print("=" * 72)
    print(f"  SR={cfg.sample_rate}Hz  Frames={cfg.frame_rate}Hz  "
          f"Seg={cfg.segment_duration}s / {cfg.segment_hop}s hop")
    print(f"  Shard size:  {cfg.shard_size} segments per tar")
    print(f"  Cooldown:    {cfg.cooldown_secs}s after each shard flush")
    print(f"  Output:      {cfg.output_dir}/shards/")
    print(f"  State:       {cfg.state_dir}/")
    print()

    # ── Load manifest ──────────────────────────────────────────
    print(f"  Manifest: {cfg.manifest_path}")
    if not cfg.manifest_path.exists():
        print(f"  ✗ Not found. Run build_manifest_v2.2.py first.")
        sys.exit(1)
    with open(cfg.manifest_path) as f:
        all_pairs = json.load(f)
    print(f"  Manifest entries: {len(all_pairs)}")

    # ── Load resume state ──────────────────────────────────────
    cfg.state_dir.mkdir(parents=True, exist_ok=True)

    processed_files_path = cfg.state_dir / "processed_files.json"
    processed_set = set()
    if processed_files_path.exists():
        try:
            with open(processed_files_path) as f:
                processed_set = set(json.load(f))
            print(f"  Resumed: {len(processed_set)} files already done")
        except Exception as e:
            print(f"  ⚠ Could not load processed list: {e}")

    state_path = cfg.state_dir / "state.json"
    seg_idx = 0
    shard_idx = 0
    if state_path.exists():
        try:
            with open(state_path) as f:
                st = json.load(f)
            seg_idx = st.get("segment_index", 0)
            shard_idx = st.get("shard_index", 0)
            print(f"  ⚡ seg_idx={seg_idx}, shard_idx={shard_idx}")
        except Exception:
            pass

    remaining = [p for p in all_pairs if p["audio"] not in processed_set]
    print(f"  Files remaining: {len(remaining)}")
    print()

    if not remaining:
        print("  🎉 All files already processed.")
        return

    # ── Prepare output ─────────────────────────────────────────
    shard_dir = cfg.output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    shard_buffer: List[Tuple[str, bytes]] = []
    processed_buffer: List[str] = []
    mapping_buffer: List[str] = []

    dataset_counts = Counter()
    files_done = 0
    errors = 0
    total_mb = 0.0
    t0 = time.time()

    def flush_and_checkpoint():
        """Flush any buffered segments and save state."""
        nonlocal shard_buffer, shard_idx, processed_buffer, mapping_buffer, total_mb
        if shard_buffer:
            mb = _flush_shard(shard_buffer, shard_idx, shard_dir, cfg.fallback_dir)
            total_mb += mb
            shard_idx += 1
            shard_buffer = []
        _checkpoint(processed_set, processed_buffer, mapping_buffer,
                    seg_idx, shard_idx,
                    processed_files_path, state_path, cfg)
        processed_buffer = []
        mapping_buffer = []

    try:
        for rec in remaining:
            try:
                # ── Load audio ──
                y, _ = librosa.load(rec["audio"], sr=cfg.sample_rate, mono=True)
                peak = np.abs(y).max()
                if peak > 1e-6:
                    y = y / peak

                # ── Parse annotations ──
                events = []
                midi_notes = None
                if rec["ann_type"] == "midi":
                    events, midi_notes = parse_drum_midi(rec["annotation"])
                elif rec["ann_type"] == "idmt_wav":
                    events = parse_idmt_wav(rec["audio"])
                else:
                    processed_buffer.append(rec["audio"])
                    files_done += 1
                    continue

                if not events:
                    processed_buffer.append(rec["audio"])
                    files_done += 1
                    continue

                # ── Pad short audio ──
                if len(y) < cfg.segment_samples:
                    y = np.pad(y, (0, cfg.segment_samples - len(y)))

                # ── Sliding window ──
                n_segs = max(1, 1 + (len(y) - cfg.segment_samples) // cfg.hop_samples)

                for s in range(int(n_segs)):
                    ss = s * cfg.hop_samples
                    se = ss + cfg.segment_samples
                    if se > len(y):
                        break

                    seg_audio = y[ss:se].astype(np.float32)
                    t_start = ss / cfg.sample_rate
                    t_end = se / cfg.sample_rate

                    seg_events = [
                        (t - t_start, c) for t, c in events
                        if t_start <= t < t_end
                    ]

                    seg_midi = None
                    if midi_notes is not None:
                        seg_midi = [
                            (max(0.0, s_sec - t_start),
                             min(cfg.segment_duration, e_sec - t_start),
                             cls)
                            for s_sec, e_sec, cls in midi_notes
                            if s_sec < t_end and e_sec > t_start
                        ]

                    seg_onsets = events_to_onsets(
                        seg_events, cfg.segment_frames, cfg.frame_rate)
                    seg_frames = events_to_frames(
                        seg_events, seg_midi, cfg.segment_frames, cfg.frame_rate)

                    if seg_onsets.sum() < 0.5:
                        continue

                    key = f"{seg_idx:07d}"

                    # Serialize to compressed npz bytes IN MEMORY
                    npz_buf = io.BytesIO()
                    np.savez_compressed(npz_buf,
                                        audio=seg_audio,
                                        onsets=seg_onsets,
                                        frames=seg_frames)
                    shard_buffer.append((key, npz_buf.getvalue()))
                    mapping_buffer.append(
                        f"{key},{rec['dataset']},{rec['audio']}")
                    seg_idx += 1

                    # ── Flush shard when full ──
                    if len(shard_buffer) >= cfg.shard_size:
                        mb = _flush_shard(shard_buffer, shard_idx, shard_dir, cfg.fallback_dir)
                        total_mb += mb
                        shard_idx += 1
                        shard_buffer = []

                        _checkpoint(processed_set, processed_buffer,
                                    mapping_buffer, seg_idx, shard_idx,
                                    processed_files_path, state_path, cfg)
                        processed_buffer = []
                        mapping_buffer = []

                        print(f"  💤 Cooldown {cfg.cooldown_secs:.0f}s...",
                              end=" ", flush=True)
                        time.sleep(cfg.cooldown_secs)
                        print("Resumed.")
                        sys.stdout.flush()

                dataset_counts[rec["dataset"]] += 1
                processed_buffer.append(rec["audio"])

            except Exception as e:
                errors += 1
                if errors <= 30:
                    print(f"  ⚠ [{errors}] "
                          f"{Path(rec.get('audio', '')).name}: {e}")
                processed_buffer.append(rec["audio"])

            files_done += 1

            # ── Progress ──
            if files_done % 500 == 0:
                elapsed = time.time() - t0
                rate = files_done / elapsed if elapsed > 0 else 0
                eta_h = (((len(remaining) - files_done) / rate / 3600)
                         if rate > 0 else 0)
                print(f"  � Files {files_done}/{len(remaining)} | "
                      f"Segs {seg_idx} | Shards {shard_idx} | "
                      f"{total_mb / 1000:.1f}GB | ETA {eta_h:.1f}h")
                sys.stdout.flush()

        # ── Final flush ──
        flush_and_checkpoint()

        elapsed = time.time() - t0
        print()
        print("=" * 72)
        print(f"  ✅ Done!")
        print(f"  Shards:   {shard_idx}")
        print(f"  Segments: {seg_idx}")
        print(f"  Size:     {total_mb / 1000:.2f} GB")
        print(f"  Time:     {elapsed / 3600:.2f} h")
        print(f"  Errors:   {errors}")
        print(f"  Datasets: {dict(dataset_counts)}")
        print("=" * 72)

    except KeyboardInterrupt:
        print("\n  🛑 Interrupted — flushing & saving...")
        flush_and_checkpoint()
        sys.exit(0)

    except Exception as e:
        print(f"\n  ❌ Fatal: {e}")
        traceback.print_exc()
        try:
            flush_and_checkpoint()
        except Exception:
            pass
        sys.exit(1)


# ════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Drum curation v2.2 — tar shard output")
    parser.add_argument("--output-dir",
                        default="/Volumes/T7/dataset/drum/curated_v2.2")
    parser.add_argument("--manifest-path",
                        default=str(Path.home() /
                                    ".drum_curate_v2.2" / "curate_pairs.json"))
    parser.add_argument("--shard-size", type=int, default=500,
                        help="Segments per tar shard (default: 500)")
    parser.add_argument("--cooldown-secs", type=float, default=15.0,
                        help="Seconds to sleep after each shard flush")
    args = parser.parse_args()

    cfg = CurationConfig(
        output_dir=Path(args.output_dir),
        manifest_path=Path(args.manifest_path),
        shard_size=args.shard_size,
        cooldown_secs=args.cooldown_secs,
    )
    curate(cfg)
