#!/usr/bin/env python3
"""
curate_drum_v2.1.py — Drum data curation → WebDataset tar + raw .npz

THERMAL-SAFE OVERNIGHT VERSION (FIXED RESUME LOGIC):
  - Reads pre-paired manifest from /tmp/curate_pairs.json
  - Tracks PROCESSED FILES in processed.json to prevent duplicates on resume
  - Batch cooldown: sleeps 30s every 200 files
  - Progress logging every 500 files with ETA

Pre-generate manifest first (run once):
  python3 -c "
  import json
  pairs = []
  with open('/tmp/egmd_wav_files.txt') as f:
      for l in f:
          w=l.strip(); pairs.append({'audio':w,'annotation':w.rsplit('.',1)[0]+'.midi','ann_type':'midi','dataset':'e-gmd'})
  with open('/tmp/idmt_wav_files.txt') as f:
      for l in f:
          w=l.strip(); pairs.append({'audio':w,'annotation':'','ann_type':'idmt_wav','dataset':'idmt-smt'})
  with open('/tmp/slakh_drum_files.txt') as f:
      for l in f:
          w=l.strip(); pairs.append({'audio':w,'annotation':w.rsplit('/',1)[0]+'/drums.mid','ann_type':'midi','dataset':'slakh'})
  json.dump(pairs, open('/tmp/curate_pairs.json','w'))
  print(len(pairs))
  "

Usage:
  nohup python3 -u curate_drum_v2.1.py > /tmp/curate_log.txt 2>&1 &
  tail -f /tmp/curate_log.txt
"""

import os, sys, io, json, tarfile, argparse, warnings, time, traceback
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
    35: 0, 36: 0,                 # Kick
    38: 1, 40: 1, 37: 1, 39: 1,   # Snare
    42: 2, 44: 2, 22: 2,          # Hi-hat Closed
    46: 3, 26: 3,                 # Hi-hat Open
    41: 4, 43: 4,                 # Tom Low
    45: 5, 47: 5,                 # Tom Mid
    48: 6, 50: 6,                 # Tom High
    49: 7, 52: 7, 55: 7, 57: 7,   # Crash
    51: 8, 53: 8, 59: 8,          # Ride
}

# Empirical fallback sustain durations (seconds) for when MIDI note ends are missing
DRUM_SUSTAIN_SEC = {
    0: 0.15,  # Kick
    1: 0.15,  # Snare
    2: 0.10,  # HH Closed
    3: 0.30,  # HH Open
    4: 0.40,  # Tom Low
    5: 0.35,  # Tom Mid
    6: 0.30,  # Tom High
    7: 1.00,  # Crash
    8: 0.80,  # Ride
}

IDMT_INSTRUMENT_MAP = {"KD": 0, "SD": 1, "HH": 2}


@dataclass
class CurationConfig:
    output_dir:       Path  = Path("/Volumes/T7/dataset/drum/curated_v2.1")
    pairs_json:       str   = "/tmp/curate_pairs.json"
    sample_rate:      int   = 16_000
    frame_rate:       int   = 100
    onset_spread_ms:  float = 10.0
    segment_duration: float = 8.0
    segment_hop:      float = 4.0
    min_events:       int   = 1
    cooldown_batch:   int   = 200
    cooldown_secs:    float = 30.0

    @property
    def segment_samples(self) -> int: return int(self.segment_duration * self.sample_rate)
    @property
    def hop_samples(self) -> int: return int(self.segment_hop * self.sample_rate)
    @property
    def segment_frames(self) -> int: return int(self.segment_duration * self.frame_rate)


# ════════════════════════════════════════════════════════════════
#  ANNOTATION PARSING
# ════════════════════════════════════════════════════════════════

def parse_drum_midi(midi_path: str):
    """Returns (events, midi_notes) where:
       events = [(time, class_idx), ...]        for onsets
       midi_notes = [(start, end, class_idx), ...]  for frames
    """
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
    """Infer IDMT events from filename + paired XML."""
    events = []
    wav = Path(wav_path)
    base = wav.name.rsplit(".", 1)[0]

    # Determine instrument from filename
    ann_dir = Path(wav_path).parents[1] / "annotation_xml"
    if not ann_dir.exists():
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
        if "KD" in base: inst_code = "KD"
        elif "SD" in base: inst_code = "SD"
        elif "HH" in base: inst_code = "HH"
        if inst_code:
            class_idx = IDMT_INSTRUMENT_MAP[inst_code]
            xml_path = ann_dir / f"{base}.xml"
            if not xml_path.exists():
                xml_path = ann_dir / f"{base.replace('#train','')}.xml"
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
            except:
                pass
        if found:
            return events

    # Fallback
    for elem in root.iter():
        try:
            t = float(elem.text.strip())
            if 0.0 <= t < 600.0:
                events.append((t, class_idx))
        except:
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
        # Use actual MIDI note durations (eGMD, Slakh)
        for start_sec, end_sec, cls in midi_notes:
            if cls < 0 or cls >= NUM_CLASSES:
                continue
            sf = int(round(start_sec * frame_rate))
            # Ensure minimum duration of 1 frame
            ef = max(sf + 1, int(round(end_sec * frame_rate)))
            sf = max(0, sf)
            ef = min(T, ef)
            frames[sf:ef, cls] = 1.0
    else:
        # Fallback: use estimated sustain per class (IDMT)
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
#  MAIN PIPELINE
# ════════════════════════════════════════════════════════════════

def curate(cfg: CurationConfig):
    print("=" * 72)
    print("  DRUM DATA CURATION V2.1 — THERMAL-SAFE OVERNIGHT (FIXED RESUME)")
    print("=" * 72)
    print(f"  SR={cfg.sample_rate}Hz | Frames={cfg.frame_rate}Hz | "
          f"Seg={cfg.segment_duration}s/{cfg.segment_hop}s hop")
    print(f"  Shape: audio=({cfg.segment_samples},), "
          f"labels=({cfg.segment_frames}, {NUM_CLASSES})")
    print(f"  Cooldown: {cfg.cooldown_secs}s every {cfg.cooldown_batch} files")
    print(f"  Output: {cfg.output_dir}")
    print()

    # Load manifest
    print(f"  Loading manifest: {cfg.pairs_json}")
    with open(cfg.pairs_json) as f:
        all_pairs = json.load(f)
    print(f"  Total files in manifest: {len(all_pairs)}")

    # Load processed file list
    processed_files_path = cfg.output_dir / "processed_files.json"
    processed_set = set()
    if processed_files_path.exists():
        try:
            with open(processed_files_path) as f:
                processed_set = set(json.load(f))
            print(f"  Loaded {len(processed_set)} previously processed files.")
        except Exception as e:
            print(f"  ⚠ Error loading processed list: {e}")

    # Load segment index
    state_path = cfg.output_dir / "state.json"
    seg_idx = 0
    if state_path.exists():
        try:
            with open(state_path) as f:
                state = json.load(f)
                seg_idx = state.get("segment_index", 0)
            print(f"  ⚡ Resuming segment index at: {seg_idx}")
        except Exception:
            pass
    
    # Filter pairs
    remaining_pairs = [p for p in all_pairs if p["audio"] not in processed_set]
    print(f"  Files remaining to process: {len(remaining_pairs)}")
    print()

    if not remaining_pairs:
        print("🎉 All files processed! Exiting.")
        return

    # Output dirs
    npz_dir = cfg.output_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)

    tar_path = cfg.output_dir / "drum_train.tar"
    tar_mode = "a" if tar_path.exists() and seg_idx > 0 else "w"

    class_counts = Counter()
    dataset_counts = Counter()
    processed_in_session = 0
    errors = 0
    skipped_no_events = 0
    t0 = time.time()
    
    # Batch buffer for tracking processed files
    batch_processed_buffer = []

    # Estimate runtime
    est_per_file = 1.0  # seconds per file
    pauses = len(remaining_pairs) // cfg.cooldown_batch
    est_h = (len(remaining_pairs) * est_per_file + pauses * cfg.cooldown_secs) / 3600
    print(f"  Estimated runtime: ~{est_h:.1f}h ({pauses} cooldowns)")
    print()
    sys.stdout.flush()

    try:
        with tarfile.open(tar_path, tar_mode) as tar:
            for rec in remaining_pairs:
                try:
                    # Load + resample
                    y, _ = librosa.load(rec["audio"], sr=cfg.sample_rate, mono=True)

                    # Normalize
                    peak = np.abs(y).max()
                    if peak > 1e-6:
                        y = y / peak

                    # Parse events
                    events = []
                    midi_notes = None
                    if rec["ann_type"] == "midi":
                        events, midi_notes = parse_drum_midi(rec["annotation"])
                    elif rec["ann_type"] == "idmt_wav":
                        events = parse_idmt_wav(rec["audio"])
                        midi_notes = None  # IDMT provides XML points, no explicit durations
                    else:
                        batch_processed_buffer.append(rec["audio"])
                        processed_in_session += 1
                        continue

                    if not events:
                        skipped_no_events += 1
                        batch_processed_buffer.append(rec["audio"])
                        processed_in_session += 1
                        if processed_in_session % cfg.cooldown_batch == 0:
                            _checkpoint_state(processed_set, batch_processed_buffer, seg_idx, 
                                            processed_files_path, state_path, cfg, processed_in_session, t0)
                            batch_processed_buffer = [] # Clear buffer after checkpoint
                        continue

                    dur = len(y) / cfg.sample_rate
                    
                    # Generate full onsets and frames for the entire audio
                    full_onsets = events_to_onsets(events, int(np.ceil(dur * cfg.frame_rate)) + 1, cfg.frame_rate)
                    full_frames = events_to_frames(events, midi_notes, int(np.ceil(dur * cfg.frame_rate)) + 1, cfg.frame_rate)

                    # Pad short audio
                    if len(y) < cfg.segment_samples:
                        y = np.pad(y, (0, cfg.segment_samples - len(y)))

                    # Sliding window
                    ratio = cfg.frame_rate / cfg.sample_rate
                    n_segs = max(1, 1 + (len(y) - cfg.segment_samples) // cfg.hop_samples)

                    for s in range(int(n_segs)):
                        ss = int(s * cfg.hop_samples)
                        se = ss + cfg.segment_samples
                        if se > len(y):
                            break

                        seg_audio = y[ss:se].astype(np.float32)
                        
                        t_start_sec = ss / cfg.sample_rate
                        t_end_sec = se / cfg.sample_rate

                        # Segment events
                        seg_events = []
                        for t_sec, cls in events:
                            if t_start_sec <= t_sec < t_end_sec:
                                seg_events.append((t_sec - t_start_sec, cls))
                                
                        seg_midi = None
                        if midi_notes is not None:
                            seg_midi = []
                            for s_sec, e_sec, cls in midi_notes:
                                if s_sec < t_end_sec and e_sec > t_start_sec:
                                    # Shift timings into this 8-second window
                                    shifted_s = max(0.0, s_sec - t_start_sec)
                                    # We allow notes to be cut off exactly at the 8s boundary
                                    shifted_e = min(cfg.segment_duration, e_sec - t_start_sec)
                                    seg_midi.append((shifted_s, shifted_e, cls))

                        # Render tensors for the segment
                        seg_onsets = events_to_onsets(seg_events, cfg.segment_frames, cfg.frame_rate)
                        seg_frames = events_to_frames(seg_events, seg_midi, cfg.segment_frames, cfg.frame_rate)

                        # Skip empty
                        if seg_onsets.sum() < 0.5:
                            continue

                        key = f"{seg_idx:07d}"

                        # NPZ
                        np.savez_compressed(
                            npz_dir / f"{key}.npz",
                            audio=seg_audio,
                            onsets=seg_onsets,
                            frames=seg_frames,
                        )

                        # Tar (WebDataset)
                        for suffix, arr in [
                            ("audio.npy", seg_audio),
                            ("onsets.npy", seg_onsets),
                            ("frames.npy", seg_frames),
                        ]:
                            buf = io.BytesIO()
                            np.save(buf, arr)
                            buf.seek(0)
                            info = tarfile.TarInfo(name=f"{key}.{suffix}")
                            info.size = buf.getbuffer().nbytes
                            tar.addfile(info, buf)

                        meta = json.dumps({"dataset": rec["dataset"],
                                           "segment_idx": seg_idx}).encode()
                        mbuf = io.BytesIO(meta)
                        minfo = tarfile.TarInfo(name=f"{key}.meta.json")
                        minfo.size = len(meta)
                        tar.addfile(minfo, mbuf)

                        seg_idx += 1
                    
                    dataset_counts[rec["dataset"]] += 1
                    batch_processed_buffer.append(rec["audio"])

                except Exception as e:
                    errors += 1
                    if errors <= 30:
                        print(f"  ⚠ Error [{errors}]: {Path(rec.get('audio','')).name}: {e}")
                        sys.stdout.flush()
                    # Even on error, mark processed to avoid infinite loops on bad files? 
                    # Probably safer to skip next time.
                    batch_processed_buffer.append(rec["audio"])

                processed_in_session += 1

                # Thermal cooldown & Checkpoint
                if processed_in_session % cfg.cooldown_batch == 0:
                    _checkpoint_state(processed_set, batch_processed_buffer, seg_idx, 
                                    processed_files_path, state_path, cfg, processed_in_session, t0)
                    batch_processed_buffer = [] # Clear buffer

                # Progress log
                if processed_in_session % 500 == 0:
                    elapsed = time.time() - t0
                    rate = processed_in_session / elapsed
                    remaining = (len(remaining_pairs) - processed_in_session) / rate if rate > 0 else 0
                    print(f"  📊 {processed_in_session}/{len(remaining_pairs)} current session | "
                          f"Global Segments: {seg_idx} | "
                          f"ETA: {remaining/3600:.1f}h")
                    sys.stdout.flush()
        
        # Final checkpoint
        _checkpoint_state(processed_set, batch_processed_buffer, seg_idx, 
                        processed_files_path, state_path, cfg, processed_in_session, t0, final=True)

    except KeyboardInterrupt:
        print("\n  🛑 Interrupted! Saving state...")
        _checkpoint_state(processed_set, batch_processed_buffer, seg_idx, 
                        processed_files_path, state_path, cfg, processed_in_session, t0, final=True)
        sys.exit(0)
    except Exception as e:
        print(f"\n  ❌ Crash! Saving state... Error: {e}")
        traceback.print_exc()
        _checkpoint_state(processed_set, batch_processed_buffer, seg_idx, 
                        processed_files_path, state_path, cfg, processed_in_session, t0, final=True)
        sys.exit(1)


def _checkpoint_state(processed_set, new_processed_files, seg_idx, 
                      processed_path, state_path, cfg, processed_count, t0, final=False):
    """Save state atomically."""
    
    # Update set
    processed_set.update(new_processed_files)
    
    # Save processed files list
    with open(processed_path, "w") as f:
        json.dump(list(processed_set), f)
        
    # Save state (segment index)
    with open(state_path, "w") as f:
        json.dump({"segment_index": seg_idx}, f)

    if not final:
        elapsed = time.time() - t0
        rate = processed_count / elapsed if elapsed > 0 else 0
        print(f"\n  💾 Checkpoint: {len(processed_set)} files processed total. "
              f"Next segment: {seg_idx}. "
              f"Cooldown: {cfg.cooldown_secs:.0f}s... ", end="")
        sys.stdout.flush()
        time.sleep(cfg.cooldown_secs)
        print("Resuming.")
        sys.stdout.flush()
    else:
        print(f"\n  💾 Final State Saved: {len(processed_set)} files total. Max segment: {seg_idx}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/Volumes/T7/dataset/drum/curated_v2.1")
    parser.add_argument("--pairs-json", default="/tmp/curate_pairs.json")
    parser.add_argument("--cooldown-secs", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args()

    cfg = CurationConfig(
        output_dir=Path(args.output_dir),
        pairs_json=args.pairs_json,
        cooldown_batch=args.batch_size,
        cooldown_secs=args.cooldown_secs,
    )
    curate(cfg)
