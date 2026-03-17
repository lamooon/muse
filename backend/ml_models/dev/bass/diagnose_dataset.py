#!/usr/bin/env python3
"""
Diagnose dataset quality issues.
Run this to understand what's in your training data.
"""

import os
import glob
import numpy as np
import librosa
import pretty_midi
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


def analyze_bass_dataset(audio_dir, midi_dir, output_dir='./dataset_analysis'):
    """Analyze bass dataset quality."""
    os.makedirs(output_dir, exist_ok=True)
    
    pairs = []
    for audio_file in sorted(glob.glob(f"{audio_dir}/*.flac"))[:100]:  # Sample 100
        base = os.path.splitext(os.path.basename(audio_file))[0]
        midi_file = f"{midi_dir}/{base}.mid"
        if os.path.exists(midi_file):
            pairs.append((audio_file, midi_file))
    
    print(f"Analyzing {len(pairs)} bass files...")
    
    stats = {
        'audio_rms': [],
        'midi_note_count': [],
        'bass_note_count': [],
        'duration_diff': [],
        'pitch_distribution': defaultdict(int),
        'issues': defaultdict(int)
    }
    
    for audio_path, midi_path in pairs:
        try:
            # Audio analysis
            y, sr = librosa.load(audio_path, sr=16000, duration=10)
            rms = np.sqrt(np.mean(y**2))
            stats['audio_rms'].append(rms)
            
            # MIDI analysis
            midi = pretty_midi.PrettyMIDI(midi_path)
            all_notes = [n for inst in midi.instruments for n in inst.notes]
            bass_notes = [n for n in all_notes if 28 <= n.pitch <= 67]
            
            stats['midi_note_count'].append(len(all_notes))
            stats['bass_note_count'].append(len(bass_notes))
            
            for note in bass_notes:
                stats['pitch_distribution'][note.pitch] += 1
            
            # Duration check
            audio_duration = len(y) / sr
            midi_duration = midi.get_end_time()
            stats['duration_diff'].append(abs(audio_duration - midi_duration))
            
            # Issue detection
            if rms < 0.001:
                stats['issues']['silent_audio'] += 1
            if len(bass_notes) == 0:
                stats['issues']['no_bass_notes'] += 1
            if len(all_notes) > 0 and len(bass_notes) < len(all_notes) * 0.3:
                stats['issues']['mostly_non_bass'] += 1
            if abs(audio_duration - midi_duration) > 2.0:
                stats['issues']['duration_mismatch'] += 1
                
        except Exception as e:
            stats['issues']['load_error'] += 1
            print(f"  Error on {Path(audio_path).name}: {e}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("BASS DATASET ANALYSIS")
    print("=" * 70)
    
    if stats['audio_rms']:
        print(f"\nAudio RMS:")
        print(f"  Mean: {np.mean(stats['audio_rms']):.6f}")
        print(f"  Min: {np.min(stats['audio_rms']):.6f}")
        print(f"  Max: {np.max(stats['audio_rms']):.6f}")
    
    if stats['midi_note_count']:
        print(f"\nMIDI Notes:")
        print(f"  Total notes (mean): {np.mean(stats['midi_note_count']):.1f}")
        print(f"  Bass notes (mean): {np.mean(stats['bass_note_count']):.1f}")
        if np.mean(stats['midi_note_count']) > 0:
            print(f"  Bass percentage: {np.mean(stats['bass_note_count']) / np.mean(stats['midi_note_count']) * 100:.1f}%")
    
    if stats['duration_diff']:
        print(f"\nDuration Mismatch:")
        print(f"  Mean difference: {np.mean(stats['duration_diff']):.2f}s")
        print(f"  Max difference: {np.max(stats['duration_diff']):.2f}s")
    
    print(f"\nIssues Found:")
    for issue, count in sorted(stats['issues'].items(), key=lambda x: -x[1]):
        pct = 100 * count / len(pairs) if len(pairs) > 0 else 0
        print(f"  {issue}: {count} ({pct:.1f}%)")
    
    # Plot pitch distribution
    if stats['pitch_distribution']:
        pitches = sorted(stats['pitch_distribution'].keys())
        counts = [stats['pitch_distribution'][p] for p in pitches]
        
        plt.figure(figsize=(12, 5))
        plt.bar(pitches, counts)
        plt.xlabel('MIDI Pitch')
        plt.ylabel('Count')
        plt.title('Bass Pitch Distribution (MIDI 28-67 is bass range)')
        plt.axvline(x=28, color='r', linestyle='--', alpha=0.5, label='Bass range start (E1)')
        plt.axvline(x=67, color='r', linestyle='--', alpha=0.5, label='Bass range end (G3)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f"{output_dir}/bass_pitch_distribution.png", dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved pitch distribution to {output_dir}/bass_pitch_distribution.png")
    
    return stats


def analyze_drum_dataset(audio_dir, midi_dir, output_dir='./dataset_analysis'):
    """Analyze drum dataset quality."""
    os.makedirs(output_dir, exist_ok=True)
    
    pairs = []
    for audio_file in sorted(glob.glob(f"{audio_dir}/*.wav"))[:100]:
        base = os.path.splitext(os.path.basename(audio_file))[0]
        midi_file = f"{midi_dir}/{base}.mid"
        if os.path.exists(midi_file):
            pairs.append((audio_file, midi_file))
    
    # Also try .midi extension
    if len(pairs) == 0:
        for audio_file in sorted(glob.glob(f"{audio_dir}/*.wav"))[:100]:
            base = os.path.splitext(os.path.basename(audio_file))[0]
            midi_file = f"{midi_dir}/{base}.midi"
            if os.path.exists(midi_file):
                pairs.append((audio_file, midi_file))
    
    print(f"\nAnalyzing {len(pairs)} drum files...")
    
    stats = {
        'has_drums': 0,
        'has_non_drums': 0,
        'drum_hit_count': [],
        'issues': defaultdict(int)
    }
    
    for audio_path, midi_path in pairs:
        try:
            midi = pretty_midi.PrettyMIDI(midi_path)
            
            drum_hits = 0
            non_drum_notes = 0
            
            for inst in midi.instruments:
                if inst.is_drum:
                    drum_hits += len(inst.notes)
                    stats['has_drums'] += 1
                else:
                    non_drum_notes += len(inst.notes)
                    stats['has_non_drums'] += 1
            
            stats['drum_hit_count'].append(drum_hits)
            
            if drum_hits == 0:
                stats['issues']['no_drum_hits'] += 1
            if non_drum_notes > 0:
                stats['issues']['contains_non_drums'] += 1
                
        except Exception as e:
            stats['issues']['load_error'] += 1
            print(f"  Error on {Path(audio_path).name}: {e}")
    
    print("\n" + "=" * 70)
    print("DRUM DATASET ANALYSIS")
    print("=" * 70)
    
    print(f"\nDrum content:")
    print(f"  Files with drums: {stats['has_drums']}")
    print(f"  Files with non-drums: {stats['has_non_drums']}")
    if stats['drum_hit_count']:
        print(f"  Mean drum hits: {np.mean(stats['drum_hit_count']):.1f}")
        print(f"  Min drum hits: {np.min(stats['drum_hit_count'])}")
        print(f"  Max drum hits: {np.max(stats['drum_hit_count'])}")
    
    print(f"\nIssues:")
    for issue, count in sorted(stats['issues'].items(), key=lambda x: -x[1]):
        pct = 100 * count / len(pairs) if len(pairs) > 0 else 0
        print(f"  {issue}: {count} ({pct:.1f}%)")
    
    return stats


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Diagnose dataset quality issues')
    parser.add_argument('--bass-audio', help='Bass audio directory')
    parser.add_argument('--bass-midi', help='Bass MIDI directory')
    parser.add_argument('--drum-audio', help='Drum audio directory')
    parser.add_argument('--drum-midi', help='Drum MIDI directory')
    parser.add_argument('--output', default='./dataset_analysis', help='Output directory for analysis')
    args = parser.parse_args()
    
    if not any([args.bass_audio, args.drum_audio]):
        print("Please specify at least one dataset to analyze:")
        print("  --bass-audio and --bass-midi")
        print("  --drum-audio and --drum-midi")
        parser.print_help()
        exit(1)
    
    if args.bass_audio and args.bass_midi:
        analyze_bass_dataset(args.bass_audio, args.bass_midi, args.output)
    
    if args.drum_audio and args.drum_midi:
        analyze_drum_dataset(args.drum_audio, args.drum_midi, args.output)
    
    print(f"\n✓ Analysis complete! Results saved to {args.output}/")
