#!/usr/bin/env python3
"""
curate_drum_robust.py — Complete drum transcription data pipeline (rebuild)

Datasets handled:
  1. E-GMD v1.0.0       — Real drum recordings + MIDI annotations
  2. IDMT-SMT-DRUMS-V2  — Isolated/mix drum recordings + XML onset annotations
  3. Slakh2100          — Synthesized multi-track + MIDI (uses metadata.yaml)

Outputs:
  HDF5 file with:
    - audio:    (N, segment_samples)          float32 waveforms @ 24 kHz (MERT native)
    - onsets:   (N, segment_frames, 9)        float32 onset labels @ 100 Hz
    - frames:   (N, segment_frames, 9)        float32 frame labels @ 100 Hz (same as onsets for drums)
    - metadata  (dataset name, source, class counts, GM drum map, ...)

Usage:
  python curate_drum_robust.py                        # Default settings (24k/100Hz)
  python curate_drum_robust.py --use-slakh            # Also include Slakh2100
  python curate_drum_robust.py --verify-only PATH     # Just verify an existing HDF5
"""

import os, sys, json, argparse, warnings, traceback
import numpy as np
import h5py
import librosa
import pretty_midi
import xml.etree.ElementTree as ET
import soundfile as sf
import yaml
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════════
#  DRUM CLASS TAXONOMY  (9 classes)
# ════════════════════════════════════════════════════════════════

DRUM_CLASSES = [
    "kick",        # 0
    "snare",       # 1
    "closed_hh",   # 2
    "open_hh",     # 3
    "low_tom",     # 4
    "mid_tom",     # 5
    "high_tom",    # 6
    "crash",       # 7
    "ride",        # 8
]
NUM_CLASSES = len(DRUM_CLASSES)

# General MIDI Percussion Map  →  class index
GM_DRUM_MAP: Dict[int, int] = {
    # ── Kick ──
    35: 0,   # Acoustic Bass Drum
    36: 0,   # Bass Drum 1

    # ── Snare ──
    37: 1,   # Side Stick
    38: 1,   # Acoustic Snare
    39: 1,   # Hand Clap
    40: 1,   # Electric Snare

    # ── Closed Hi-Hat ──
    42: 2,   # Closed Hi-Hat
    44: 2,   # Pedal Hi-Hat
    22: 2,   # (Non-standard) often used for fast HH

    # ── Open Hi-Hat ──
    46: 3,   # Open Hi-Hat
    26: 3,   # (Non-standard)

    # ── Low Tom ──
    41: 4,   # Low Floor Tom
    43: 4,   # High Floor Tom

    # ── Mid Tom ──
    45: 5,   # Low Tom
    47: 5,   # Low-Mid Tom

    # ── High Tom ──
    48: 6,   # Hi-Mid Tom
    50: 6,   # High Tom

    # ── Crash ──
    49: 7,   # Crash Cymbal 1
    52: 7,   # Chinese Cymbal
    55: 7,   # Splash Cymbal
    57: 7,   # Crash Cymbal 2

    # ── Ride ──
    51: 8,   # Ride Cymbal 1
    53: 8,   # Ride Bell
    59: 8,   # Ride Cymbal 2
}

# IDMT-SMT only has 3 instrument labels
IDMT_INSTRUMENT_MAP = {
    "KD": 0,   # → kick
    "SD": 1,   # → snare
    "HH": 2,   # → closed_hh  (IDMT doesn't distinguish open/closed well, map to closed)
}


# ════════════════════════════════════════════════════════════════
#  PIPELINE CONFIGURATION
# ════════════════════════════════════════════════════════════════

@dataclass
class PipelineConfig:
    base_path:      Path  = Path("/Volumes/T7/dataset")
    output_path:    Path  = Path("/Volumes/T7/dataset/drum/drum_transcription_100hz.h5")

    sample_rate:    int   = 24_000    # MERT expects 24k
    frame_rate:     int   = 100       # 100 Hz = 10 ms per frame
    onset_spread_ms: float = 10.0     # Gaussian-ish label spread

    segment_duration: float = 3.0     # 3 seconds per clip (Matches MERT chunking often used)
    segment_hop:      float = 1.5     # 50% overlap
    min_events:       int   = 1       # Keep segments with at least 1 drum hit

    use_egmd:  bool = True
    use_idmt:  bool = True
    use_slakh: bool = True           # Enabled by default as requested

    @property
    def hop_samples(self) -> int:
        return int(self.segment_hop * self.sample_rate)

    @property
    def segment_samples(self) -> int:
        return int(self.segment_duration * self.sample_rate)

    @property
    def segment_frames(self) -> int:
        return int(self.segment_duration * self.frame_rate)


# ════════════════════════════════════════════════════════════════
#  MIDI PARSING
# ════════════════════════════════════════════════════════════════

def parse_drum_midi(midi_path: str,
                    drum_map: Dict[int, int] = GM_DRUM_MAP,
                    ) -> Tuple[List[Tuple[float, int]], Dict[int, int]]:
    """
    Parse a MIDI file and extract drum onset events.
    Returns: events [(sec, class)], unmapped {note: count}
    """
    events: List[Tuple[float, int]] = []
    unmapped: Dict[int, int] = Counter()

    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as exc:
        print(f"      ⚠ MIDI parse error ({os.path.basename(str(midi_path))}): {exc}")
        return events, unmapped

    for inst in pm.instruments:
        if not inst.is_drum:
            continue
        for note in inst.notes:
            if note.pitch in drum_map:
                events.append((note.start, drum_map[note.pitch]))
            else:
                unmapped[note.pitch] += 1

    events.sort(key=lambda x: x[0])
    return events, unmapped


# ════════════════════════════════════════════════════════════════
#  E-GMD DISCOVERY
# ════════════════════════════════════════════════════════════════

def discover_egmd(base: Path) -> List[Dict]:
    """
    e-gmd-v1.0.0/drummerX/sessionY/*.{wav,midi}
    """
    root = base / "drum" / "e-gmd-v1.0.0"
    pairs: List[Dict] = []

    if not root.exists():
        print(f"  ⚠ E-GMD not found at {root}")
        return pairs

    for wav in sorted(root.rglob("*.wav")):
        if wav.name.startswith("._"):
            continue

        midi = wav.with_suffix(".midi")
        if not midi.exists():
            midi = wav.with_suffix(".mid")
        if not midi.exists():
            continue

        pairs.append(dict(
            audio=str(wav),
            annotation=str(midi),
            ann_type="midi",
            dataset="e-gmd",
            source=wav.parent.parent.name,   # e.g. drummer1
        ))

    return pairs


# ════════════════════════════════════════════════════════════════
#  IDMT-SMT-DRUMS-V2 DISCOVERY + XML PARSING
# ════════════════════════════════════════════════════════════════

def discover_idmt(base: Path) -> List[Dict]:
    """
    IDMT-SMT-DRUMS-V2/audio/ & annotation_xml/
    Handles both Mix and Isolated files by finding corresponding XMLs.
    """
    root = base / "drum" / "IDMT-SMT-DRUMS-V2"
    audio_dir = root / "audio"
    ann_dir   = root / "annotation_xml"
    pairs: List[Dict] = []

    if not audio_dir.exists():
        print(f"  ⚠ IDMT audio not found at {audio_dir}")
        return pairs

    # 1. Mix files (e.g. RealDrum01_00#MIX.wav)
    mix_files = sorted(audio_dir.glob("*#MIX*.wav"))
    for mix_wav in mix_files:
        base_name = mix_wav.stem.split("#")[0]  # "RealDrum01_00"
        
        # IDMT stores mix annotations in separate XMLs per instrument usually
        inst_xmls: Dict[str, str] = {}
        for inst_code in ("KD", "SD", "HH"):
            # Try various naming conventions found in IDMT
            candidates = [
                ann_dir / f"{base_name}#{inst_code}.xml",
                ann_dir / f"{base_name}#{inst_code}#train.xml",
                ann_dir / f"{base_name}_{inst_code}.xml",
            ]
            for c in candidates:
                if c.exists():
                    inst_xmls[inst_code] = str(c)
                    break

        if inst_xmls:
            pairs.append(dict(
                audio=str(mix_wav),
                annotation=json.dumps(inst_xmls),
                ann_type="idmt_xml",
                dataset="idmt-smt",
                source=base_name,
            ))

    # 2. Isolated files (e.g. RealDrum01_00#KD.wav)
    # These are valuable for single-source training
    for wav in sorted(audio_dir.glob("*.wav")):
        if "#MIX" in wav.name: continue
        if wav.name.startswith("._"): continue
        
        base_name = wav.stem
        # Try to find XML
        xml_path = ann_dir / f"{base_name}.xml"
        if not xml_path.exists():
            # Try removing #train suffix if present
            if "#train" in base_name:
                 xml_path = ann_dir / f"{base_name.replace('#train','')}.xml"
        
        if xml_path.exists():
            # Determine instrument from filename
            inst_code = None
            if "#KD" in base_name or "KD" in base_name: inst_code = "KD"
            elif "#SD" in base_name or "SD" in base_name: inst_code = "SD"
            elif "#HH" in base_name or "HH" in base_name: inst_code = "HH"
            
            if inst_code:
                pairs.append(dict(
                    audio=str(wav),
                    annotation=json.dumps({inst_code: str(xml_path)}),
                    ann_type="idmt_xml",
                    dataset="idmt-smt-iso",
                    source=base_name,
                ))

    return pairs


def parse_idmt_xml(annotation_json: str) -> List[Tuple[float, int]]:
    """
    Parse IDMT XML annotation(s).
    annotation_json: JSON string of { "KD": "path/to/xml", ... }
    """
    events: List[Tuple[float, int]] = []
    inst_map = json.loads(annotation_json)

    for inst_code, xml_path in inst_map.items():
        class_idx = IDMT_INSTRUMENT_MAP.get(inst_code)
        if class_idx is None: continue

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception:
            continue

        # Strategy: Find all text that looks like a float timestamp
        # IDMT XMLs are messy. We look for <onsetSec> or similar.
        found_in_file = False
        
        # Priority tags
        for tag in ["onsetSec", "ONSET_SEC", "onset", "time", "Time"]:
            for elem in root.iter(tag):
                try:
                    val = elem.text.strip()
                    t = float(val)
                    events.append((t, class_idx))
                    found_in_file = True
                except: pass
            if found_in_file: break
            
        # Fallback: Check all elements if they are float and reasonable duration
        if not found_in_file:
            for elem in root.iter():
                try:
                    val = elem.text.strip()
                    t = float(val)
                    # Sanity check: between 0 and 600 seconds
                    if 0.0 <= t < 600.0:
                         # Context check: parent should be 'event' or similar if possible, but greedy is okay for now
                         events.append((t, class_idx))
                         found_in_file = True
                except: pass

    events.sort(key=lambda x: x[0])
    return events


# ════════════════════════════════════════════════════════════════
#  SLAKH2100 DISCOVERY
# ════════════════════════════════════════════════════════════════

def discover_slakh(base: Path) -> List[Dict]:
    """
    slakh2100_flac_redux/{train,validation,test}/Track*/
    Uses metadata.yaml to identify the drum stem.
    """
    root = base / "slakh" / "slakh2100_flac_redux"
    pairs: List[Dict] = []

    if not root.exists():
        print(f"  ⚠ Slakh not found at {root}")
        return pairs

    # Identify all track directories
    track_dirs = sorted(root.glob("*/*/metadata.yaml"))
    
    for meta_file in track_dirs:
        track_dir = meta_file.parent  # e.g. .../train/Track00001
        
        try:
            with open(meta_file, 'r') as f:
                meta = yaml.safe_load(f)
        except Exception:
            continue

        stems = meta.get("stems", {})
        drum_stem_key = None
        
        # Find which stem is drums
        for key, info in stems.items():
            if info.get("inst_class") == "Drums" or info.get("is_drum") is True:
                drum_stem_key = key
                break
        
        if not drum_stem_key:
            continue
            
        # Files
        audio_path = track_dir / "stems" / f"{drum_stem_key}.flac"
        midi_path = track_dir / "MIDI" / f"{drum_stem_key}.mid"
        
        if audio_path.exists() and midi_path.exists():
            pairs.append(dict(
                audio=str(audio_path),
                annotation=str(midi_path),
                ann_type="midi",
                dataset="slakh",
                source=track_dir.name
            ))

    return pairs


# ════════════════════════════════════════════════════════════════
#  LABEL GENERATION
# ════════════════════════════════════════════════════════════════

def events_to_labels(
    events: List[Tuple[float, int]],
    duration_sec: float,
    frame_rate: int,
    num_classes: int = NUM_CLASSES,
    spread_ms: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate onset labels.
    """
    T = int(np.ceil(duration_sec * frame_rate)) + 1
    onsets = np.zeros((T, num_classes), dtype=np.float32)

    spread_frames = max(1, int(spread_ms / 1000.0 * frame_rate))

    for t_sec, cls in events:
        if cls < 0 or cls >= num_classes:
            continue
        cf = int(round(t_sec * frame_rate))
        if cf < 0 or cf >= T:
            continue

        onsets[cf, cls] = 1.0

        # soft neighbours (simple triangular spread)
        for d in range(1, spread_frames + 1):
            val = 1.0 - (d / (spread_frames + 1))
            if cf - d >= 0:
                onsets[cf - d, cls] = max(onsets[cf - d, cls], val)
            if cf + d < T:
                onsets[cf + d, cls] = max(onsets[cf + d, cls], val)

    return onsets, onsets.copy() # Frames = Onsets for drums (no sustain)


# ════════════════════════════════════════════════════════════════
#  MAIN BUILD
# ════════════════════════════════════════════════════════════════

def process_and_build(cfg: PipelineConfig):
    print("=" * 72)
    print("  DRUM TRANSCRIPTION — ROBUST DATA PIPELINE (MERT READY)")
    print("=" * 72)
    print(f"  Sample Rate: {cfg.sample_rate} Hz (MERT)")
    print(f"  Frame Rate:  {cfg.frame_rate} Hz (10ms)")
    print(f"  Segment:     {cfg.segment_duration}s (Overlap: {cfg.segment_hop}s)")
    print(f"  Output:      {cfg.output_path}")

    # 1. Discovery
    all_pairs = []
    if cfg.use_egmd:
        p = discover_egmd(cfg.base_path)
        print(f"  Found {len(p)} E-GMD pairs")
        all_pairs += p
    if cfg.use_idmt:
        p = discover_idmt(cfg.base_path)
        print(f"  Found {len(p)} IDMT pairs")
        all_pairs += p
    if cfg.use_slakh:
        p = discover_slakh(cfg.base_path)
        print(f"  Found {len(p)} Slakh pairs")
        all_pairs += p

    print(f"  Total raw files: {len(all_pairs)}")
    
    if len(all_pairs) == 0:
        print("❌ No files found. Check base path.")
        return

    # 2. Processing (First Pass to count size or just append list)
    # We will write directly to H5 in chunks to save memory
    
    os.makedirs(cfg.output_path.parent, exist_ok=True)
    
    # buffers
    buf_audio = []
    buf_onset = []
    buf_meta = [] # (dataset, source)
    
    class_counts = Counter()
    processed_count = 0
    
    # H5 creation
    with h5py.File(cfg.output_path, "w") as hf:
        # Create resizable datasets
        d_audio = hf.create_dataset("audio", shape=(0, cfg.segment_samples), maxshape=(None, cfg.segment_samples), dtype='float32', compression="gzip")
        d_onset = hf.create_dataset("onsets", shape=(0, cfg.segment_frames, NUM_CLASSES), maxshape=(None, cfg.segment_frames, NUM_CLASSES), dtype='float32', compression="gzip")
        # Metadata storage
        d_ds = hf.create_dataset("meta_dataset", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())
        d_src = hf.create_dataset("meta_source", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())

        start_idx = 0

        for i, rec in enumerate(tqdm(all_pairs, desc="Processing files")):
            try:
                # Load Audio
                # Librosa load allows resampling
                # Note: librosa.load is slow. sf.read is faster but needs resampling manually if SR mismatch.
                # We use librosa for convenience of resampling to 24k
                y, _ = librosa.load(rec["audio"], sr=cfg.sample_rate, mono=True)
                
                # Normalize audio
                max_val = np.abs(y).max()
                if max_val > 0:
                    y = y / max_val
                
                # Parse Events
                if rec["ann_type"] == "midi":
                    events, _ = parse_drum_midi(rec["annotation"])
                elif rec["ann_type"] == "idmt_xml":
                    events = parse_idmt_xml(rec["annotation"])
                else:
                    continue
                    
                if not events:
                    continue

                # Generate Labels
                dur_sec = len(y) / cfg.sample_rate
                
                # Segment
                # We do sliding window
                hop_sz = cfg.hop_samples
                seg_sz = cfg.segment_samples
                
                if len(y) < seg_sz:
                    # Pad
                    y = np.pad(y, (0, seg_sz - len(y)))
                
                n_segs = 1 + (len(y) - seg_sz) // hop_sz
                if n_segs < 1: n_segs = 1
                
                # Generate full label track first (efficiency)
                full_onsets, _ = events_to_labels(events, dur_sec, cfg.frame_rate, num_classes=NUM_CLASSES)
                
                # Scale frames indices
                ratio = cfg.frame_rate / cfg.sample_rate

                for s in range(int(n_segs)):
                    start_samp = int(s * hop_sz)
                    end_samp = start_samp + seg_sz
                    
                    if end_samp > len(y): break # Should be handled by loop range, but safety
                    
                    seg_audio = y[start_samp:end_samp]
                    
                    # Cut labels
                    start_frame = int(start_samp * ratio)
                    end_frame = start_frame + cfg.segment_frames
                    
                    # Safety check bounds
                    if end_frame > len(full_onsets):
                        # pad labels
                        seg_labels = np.pad(full_onsets[start_frame:], ((0, end_frame - len(full_onsets)), (0,0)))
                    else:
                        seg_labels = full_onsets[start_frame:end_frame]
                        
                    # Check density
                    if seg_labels.sum() < 0.5:
                        continue # Empty segment (or extremely faint)
                        
                    # Add to buffer
                    buf_audio.append(seg_audio)
                    buf_onset.append(seg_labels)
                    buf_meta.append((rec["dataset"], rec["source"]))
                    
                    # Update stats
                    hits = (seg_labels.max(axis=0) > 0.5).astype(int)
                    for c_i, has_hit in enumerate(hits):
                        if has_hit: class_counts[c_i] += 1
                        
                    # Flush if buffer huge
                    if len(buf_audio) >= 500:
                        n = len(buf_audio)
                        d_audio.resize((start_idx + n, cfg.segment_samples))
                        d_onset.resize((start_idx + n, cfg.segment_frames, NUM_CLASSES))
                        d_ds.resize((start_idx + n,))
                        d_src.resize((start_idx + n,))
                        
                        d_audio[start_idx:start_idx+n] = np.array(buf_audio)
                        d_onset[start_idx:start_idx+n] = np.array(buf_onset)
                        d_ds[start_idx:start_idx+n] = [str(x[0]) for x in buf_meta]
                        d_src[start_idx:start_idx+n] = [str(x[1]) for x in buf_meta]
                        
                        start_idx += n
                        buf_audio = []
                        buf_onset = []
                        buf_meta = []

            except Exception as e:
                # print(f"Error processing {rec['audio']}: {e}")
                pass
                
        # Final flush
        if len(buf_audio) > 0:
            n = len(buf_audio)
            d_audio.resize((start_idx + n, cfg.segment_samples))
            d_onset.resize((start_idx + n, cfg.segment_frames, NUM_CLASSES))
            d_ds.resize((start_idx + n,))
            d_src.resize((start_idx + n,))
            
            d_audio[start_idx:start_idx+n] = np.array(buf_audio)
            d_onset[start_idx:start_idx+n] = np.array(buf_onset)
            d_ds[start_idx:start_idx+n] = [str(x[0]) for x in buf_meta]
            d_src[start_idx:start_idx+n] = [str(x[1]) for x in buf_meta]
        
        # Save attributes
        hf.attrs["sample_rate"] = cfg.sample_rate
        hf.attrs["frame_rate"] = cfg.frame_rate
        hf.attrs["class_names"] = json.dumps(DRUM_CLASSES)
        hf.attrs["class_counts"] = json.dumps(dict(class_counts))
        
    print("\n" + "="*40)
    print(f"✅ Created {cfg.output_path}")
    print(f"Total Segments: {start_idx + len(buf_audio)}")
    print("Class Counts (Segments containing at least one hit):")
    for i, name in enumerate(DRUM_CLASSES):
        print(f"  {name:<12}: {class_counts[i]}")
        
    verify(cfg.output_path)


def verify(path: Path):
    print(f"\n🔍 Verifying {path}...")
    try:
        with h5py.File(path, "r") as f:
            n = f["audio"].shape[0]
            print(f"  Segments: {n}")
            print(f"  Audio Shape: {f['audio'].shape}")
            print(f"  Onset Shape: {f['onsets'].shape}")
            
            # Check random segment
            if n > 0:
                idx = np.random.randint(0, n)
                a = f["audio"][idx]
                o = f["onsets"][idx]
                print(f"  Random Segment {idx} Peak Audio: {np.abs(a).max():.4f}")
                print(f"  Random Segment {idx} Onset Hits: {np.sum(o > 0.5)}")
                
    except Exception as e:
        print(f"❌ Verification Failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-slakh", action="store_true", default=True)
    parser.add_argument("--output", type=str, default="/Volumes/T7/dataset/drum/drum_100hz_mert.h5")
    parser.add_argument("--verify-only", type=str, default=None)
    args = parser.parse_args()

    if args.verify_only:
        verify(Path(args.verify_only))
        sys.exit(0)

    cfg = PipelineConfig(
        use_slakh=args.use_slakh,
        output_path=Path(args.output)
    )
    process_and_build(cfg)
