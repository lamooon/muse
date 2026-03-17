"""
F0-to-note converter.
Converts continuous frame-level F0 contours (e.g. MedleyDB, ADC2004)
into discrete note events (onset, offset, pitch_midi).

Approach:
1. Load F0 CSV (time, f0_hz)
2. Quantize F0 to nearest MIDI semitone
3. Detect voicing transitions (voiced/unvoiced boundaries)
4. Merge consecutive same-pitch frames into note events
5. Filter out notes shorter than min_duration
"""

import csv
import math
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional


def hz_to_midi(freq_hz: float) -> float:
    """Convert frequency in Hz to MIDI note number (float)."""
    if freq_hz <= 0:
        return 0.0
    return 69.0 + 12.0 * math.log2(freq_hz / 440.0)


def midi_to_hz(midi_note: float) -> float:
    """Convert MIDI note number to frequency in Hz."""
    if midi_note <= 0:
        return 0.0
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def load_f0_csv(filepath: str, delimiter: str = ',') -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a frame-level F0 CSV file.
    Expected format: time_sec, f0_hz (0.0 = unvoiced)
    Returns: (times, f0_values) as numpy arrays
    """
    times = []
    f0s = []
    with open(filepath, 'r') as f:
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            if len(row) >= 2:
                try:
                    t = float(row[0])
                    freq = float(row[1])
                    times.append(t)
                    f0s.append(freq)
                except ValueError:
                    continue
    return np.array(times), np.array(f0s)


def f0_to_notes(
    times: np.ndarray,
    f0s: np.ndarray,
    min_note_duration: float = 0.05,
    pitch_tolerance_cents: float = 50.0,
    min_voiced_frames: int = 3
) -> List[dict]:
    """
    Convert continuous F0 contour to note events.
    
    Args:
        times: Frame timestamps in seconds
        f0s: F0 values in Hz (0.0 = unvoiced)
        min_note_duration: Minimum note length in seconds
        pitch_tolerance_cents: Merge notes within this cent tolerance
        min_voiced_frames: Minimum consecutive voiced frames to form a note
    
    Returns:
        List of notes: [{'onset': float, 'offset': float, 'pitch_midi': int, 'pitch_hz': float}]
    """
    if len(times) == 0:
        return []
    
    # Step 1: Quantize F0 to MIDI
    midi_raw = np.array([hz_to_midi(f) for f in f0s])
    midi_quantized = np.round(midi_raw).astype(int)
    
    # Mark unvoiced frames
    voiced = f0s > 0
    midi_quantized[~voiced] = 0
    
    # Step 2: Segment into runs of same pitch
    notes = []
    current_pitch = 0
    current_start_idx = 0
    current_f0_values = []
    
    for i in range(len(midi_quantized)):
        pitch = midi_quantized[i]
        
        if pitch != current_pitch:
            # End previous segment if it was voiced
            if current_pitch > 0 and len(current_f0_values) >= min_voiced_frames:
                onset = times[current_start_idx]
                offset = times[i - 1]
                if i < len(times):
                    # Use the midpoint between last frame and next frame
                    hop = times[1] - times[0] if len(times) > 1 else 0.01
                    offset = times[i - 1] + hop / 2
                
                if offset - onset >= min_note_duration:
                    median_f0 = float(np.median(current_f0_values))
                    notes.append({
                        'onset': round(onset, 6),
                        'offset': round(offset, 6),
                        'pitch_midi': int(current_pitch),
                        'pitch_hz': round(median_f0, 2)
                    })
            
            # Start new segment
            current_pitch = pitch
            current_start_idx = i
            current_f0_values = [f0s[i]] if voiced[i] else []
        else:
            if voiced[i]:
                current_f0_values.append(f0s[i])
    
    # Handle last segment
    if current_pitch > 0 and len(current_f0_values) >= min_voiced_frames:
        onset = times[current_start_idx]
        hop = times[1] - times[0] if len(times) > 1 else 0.01
        offset = times[-1] + hop / 2
        
        if offset - onset >= min_note_duration:
            median_f0 = float(np.median(current_f0_values))
            notes.append({
                'onset': round(onset, 6),
                'offset': round(offset, 6),
                'pitch_midi': int(current_pitch),
                'pitch_hz': round(median_f0, 2)
            })
    
    # Step 3: Merge notes with same pitch separated by tiny gaps
    tolerance_semitones = pitch_tolerance_cents / 100.0
    merged = []
    for note in notes:
        if merged and abs(note['pitch_midi'] - merged[-1]['pitch_midi']) <= tolerance_semitones:
            gap = note['onset'] - merged[-1]['offset']
            if gap < 0.03:  # 30ms gap tolerance
                merged[-1]['offset'] = note['offset']
                # Update Hz to re-calculate median
                continue
        merged.append(note.copy())
    
    return merged


def save_notes_csv(notes: List[dict], filepath: str, source_dataset: str = ""):
    """Save notes to unified CSV format."""
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['onset_sec', 'offset_sec', 'pitch_midi', 'pitch_hz', 'source_dataset'])
        for note in notes:
            writer.writerow([
                note['onset'],
                note['offset'],
                note['pitch_midi'],
                note['pitch_hz'],
                source_dataset
            ])


def convert_medleydb_melody(melody_csv: str, output_csv: str, source: str = "medleydb"):
    """Convert a MedleyDB Melody2 CSV to note events."""
    times, f0s = load_f0_csv(melody_csv)
    notes = f0_to_notes(times, f0s)
    save_notes_csv(notes, output_csv, source)
    return notes


def convert_mir_st500_json(json_path: str, output_dir: str):
    """
    Convert MIR-ST500 JSON annotations to per-track CSVs.
    JSON format: {"song_id": [[onset, offset, midi_pitch], ...]}
    """
    import json
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for song_id, notes_raw in data.items():
        notes = []
        for note in notes_raw:
            onset, offset, pitch_midi = note[0], note[1], int(note[2])
            notes.append({
                'onset': round(onset, 6),
                'offset': round(offset, 6),
                'pitch_midi': pitch_midi,
                'pitch_hz': round(midi_to_hz(pitch_midi), 2)
            })
        
        csv_path = output_dir / f"mir_st500_{song_id}.csv"
        save_notes_csv(notes, str(csv_path), "mir_st500")
    
    return len(data)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="F0-to-note converter")
    parser.add_argument("--input", required=True, help="Input F0 CSV or MIR-ST500 JSON")
    parser.add_argument("--output", required=True, help="Output CSV path or directory")
    parser.add_argument("--format", choices=["f0_csv", "mir_st500_json"], default="f0_csv")
    parser.add_argument("--source", default="unknown", help="Source dataset name")
    parser.add_argument("--verify", action="store_true", help="Print summary stats")
    
    args = parser.parse_args()
    
    if args.format == "mir_st500_json":
        count = convert_mir_st500_json(args.input, args.output)
        print(f"Converted {count} songs from MIR-ST500 JSON")
    else:
        notes = convert_medleydb_melody(args.input, args.output, args.source)
        print(f"Converted {len(notes)} notes from {args.input}")
    
    if args.verify:
        if args.format != "mir_st500_json":
            for n in notes[:5]:
                print(f"  {n['onset']:.3f}-{n['offset']:.3f}  MIDI:{n['pitch_midi']}  Hz:{n['pitch_hz']}")
            print(f"  ... total: {len(notes)} notes")
            if notes:
                durations = [n['offset'] - n['onset'] for n in notes]
                print(f"  Duration range: {min(durations):.3f}-{max(durations):.3f}s")
                pitches = [n['pitch_midi'] for n in notes]
                print(f"  Pitch range: MIDI {min(pitches)}-{max(pitches)}")
