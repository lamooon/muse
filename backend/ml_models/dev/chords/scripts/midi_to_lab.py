#!/usr/bin/env python3
"""
Parse MIDI files to extract chord annotations as .lab files.

This enables a MIDI → FL Studio render → audio+annotation augmentation pipeline:
  1. Run this script on MIDI files → get .lab chord annotations
  2. Render the same MIDIs in FL Studio through Keyscape/Kontakt → WAV audio
  3. Pair the .lab + .wav files as additional training data

The script analyzes simultaneous notes at each time step and identifies
the chord being played using pitch class set matching.

Usage:
    # Process one MIDI file
    python scripts/midi_to_lab.py data/midi/chord_prog_01.mid --output data/annotations_synth/

    # Process all MIDIs in a directory
    python scripts/midi_to_lab.py data/midi/ --output data/annotations_synth/

    # Scan the PML MIDI pack
    python scripts/midi_to_lab.py "/Users/leehamin/Desktop/Samples for Sketch/PML_MIDI_PROGRESSION_PACK/" \
        --output data/annotations_synth/ --filter Chord

Requirements:
    pip install mido
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

try:
    import mido
except ImportError:
    print("Error: mido not installed. Run: pip install mido", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Chord detection from MIDI notes
# ---------------------------------------------------------------------------

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Pitch class set templates: frozenset of semitone intervals from root
CHORD_TEMPLATES = {
    'maj': frozenset([0, 4, 7]),
    'min': frozenset([0, 3, 7]),
    '7':   frozenset([0, 4, 7, 10]),
    'maj7': frozenset([0, 4, 7, 11]),
    'min7': frozenset([0, 3, 7, 10]),
    'dim': frozenset([0, 3, 6]),
    'aug': frozenset([0, 4, 8]),
    'sus4': frozenset([0, 5, 7]),
    'sus2': frozenset([0, 2, 7]),
}

# Map to our vocabulary (majmin7: N, maj, min, 7)
QUALITY_MAP = {
    'maj': 'maj', 'min': 'min', '7': '7',
    'maj7': 'maj', 'min7': 'min',
    'dim': 'min', 'aug': 'maj',
    'sus4': 'maj', 'sus2': 'maj',
}


def identify_chord(active_notes: set[int]) -> str:
    """
    Given a set of MIDI note numbers, identify the chord.
    Returns chord label in Harte notation (e.g., 'C:maj', 'A:min', 'G:7') or 'N'.
    """
    if len(active_notes) < 2:
        return 'N'

    # Convert to pitch classes (0-11)
    pitch_classes = frozenset(n % 12 for n in active_notes)

    if len(pitch_classes) < 2:
        return 'N'

    best_match = None
    best_score = 0

    for root_pc in pitch_classes:
        # Normalize intervals relative to this root
        intervals = frozenset((pc - root_pc) % 12 for pc in pitch_classes)

        for quality, template in CHORD_TEMPLATES.items():
            # Count how many template notes are present
            overlap = len(intervals & template)
            # Score: overlap / max(template size, actual notes) — rewards full matches
            score = overlap / max(len(template), len(intervals))

            if overlap >= min(3, len(template)) and score > best_score:
                best_score = score
                mapped_quality = QUALITY_MAP.get(quality, quality)
                root_name = NOTE_NAMES[root_pc]
                if mapped_quality == 'maj':
                    best_match = root_name
                else:
                    best_match = f"{root_name}:{mapped_quality}"

    return best_match if best_match else 'N'


# ---------------------------------------------------------------------------
# MIDI parsing
# ---------------------------------------------------------------------------

def midi_to_chord_intervals(midi_path: str, min_duration: float = 0.1) -> list[tuple[float, float, str]]:
    """
    Parse a MIDI file and extract chord intervals.

    Returns list of (start_sec, end_sec, chord_label).
    """
    mid = mido.MidiFile(midi_path)

    # Collect all note_on/note_off events with absolute times
    events = []
    for track in mid.tracks:
        abs_time = 0.0
        for msg in track:
            abs_time += mido.tick2second(msg.time, mid.ticks_per_beat, 500000)
            if msg.type == 'note_on' and msg.velocity > 0:
                events.append((abs_time, 'on', msg.note))
            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                events.append((abs_time, 'off', msg.note))

    if not events:
        return []

    events.sort(key=lambda e: e[0])

    # Walk through events, tracking active notes at each time point
    active_notes: set[int] = set()
    intervals: list[tuple[float, float, str]] = []
    current_chord = 'N'
    chord_start = 0.0

    # Group events by time
    time_groups: dict[float, list] = defaultdict(list)
    for t, typ, note in events:
        time_groups[t].append((typ, note))

    for t in sorted(time_groups.keys()):
        for typ, note in time_groups[t]:
            if typ == 'on':
                active_notes.add(note)
            else:
                active_notes.discard(note)

        new_chord = identify_chord(active_notes)

        if new_chord != current_chord:
            if t - chord_start >= min_duration:
                intervals.append((chord_start, t, current_chord))
            current_chord = new_chord
            chord_start = t

    # Final interval
    if events:
        end_time = max(e[0] for e in events)
        if end_time - chord_start >= min_duration:
            intervals.append((chord_start, end_time, current_chord))

    return intervals


def save_lab(intervals: list[tuple[float, float, str]], output_path: str):
    """Save intervals as a .lab file."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        for start, end, chord in intervals:
            f.write(f"{start:.6f} {end:.6f} {chord}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Convert MIDI files to .lab chord annotations.')
    parser.add_argument('input', help='MIDI file or directory of MIDI files.')
    parser.add_argument('--output', default='data/annotations_synth',
                        help='Output directory for .lab files.')
    parser.add_argument('--filter', default=None,
                        help='Only process files containing this string (e.g., "Chord").')
    parser.add_argument('--min_duration', type=float, default=0.1,
                        help='Minimum chord segment duration in seconds.')
    args = parser.parse_args()

    # Collect MIDI files
    if os.path.isdir(args.input):
        midi_files = []
        for root, _, files in os.walk(args.input):
            for f in sorted(files):
                if f.endswith(('.mid', '.midi')):
                    if args.filter is None or args.filter in f:
                        midi_files.append(os.path.join(root, f))
    else:
        midi_files = [args.input]

    print(f"Found {len(midi_files)} MIDI files")

    success, skipped = 0, 0
    for midi_path in midi_files:
        stem = os.path.splitext(os.path.basename(midi_path))[0]

        try:
            intervals = midi_to_chord_intervals(midi_path, min_duration=args.min_duration)
        except Exception as e:
            print(f"  [SKIP] {stem}: {e}")
            skipped += 1
            continue

        if not intervals or all(c == 'N' for _, _, c in intervals):
            print(f"  [SKIP] {stem}: no chords detected")
            skipped += 1
            continue

        output_path = os.path.join(args.output, stem + '.lab')
        save_lab(intervals, output_path)

        n_chords = len(set(c for _, _, c in intervals if c != 'N'))
        duration = intervals[-1][1] if intervals else 0
        print(f"  [OK] {stem} → {len(intervals)} segments, {n_chords} unique chords, {duration:.1f}s")
        success += 1

    print(f"\nDone: {success} converted, {skipped} skipped")
    print(f"Output: {args.output}/")


if __name__ == '__main__':
    main()
