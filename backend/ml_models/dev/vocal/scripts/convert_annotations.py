"""
Annotation converter — normalizes all datasets to unified CSV format.
Processes: MedleyDB, MIR-ST500, DALI, ADC2004, Annotated-VocalSet, VOCADITO.

Unified output format (CSV):
    onset_sec, offset_sec, pitch_midi, pitch_hz, source_dataset
"""

import os
import sys
import csv
import json
import glob
import yaml
import shutil
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from typing import List, Dict, Optional

# Add scripts dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f0_to_notes import (
    load_f0_csv, f0_to_notes, save_notes_csv,
    convert_mir_st500_json, hz_to_midi, midi_to_hz
)


def load_config(config_path: str = None) -> dict:
    """Load dataset config."""
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs", "dataset_config.yaml"
        )
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def resample_audio(input_path: str, output_path: str, target_sr: int = 24000):
    """Resample audio to target sample rate, mono, normalize."""
    try:
        y, sr = librosa.load(input_path, sr=target_sr, mono=True)
        # Peak normalize to -1dB
        peak = np.max(np.abs(y))
        if peak > 0:
            target_peak = 10 ** (-1.0 / 20)  # -1dB
            y = y * (target_peak / peak)
        sf.write(output_path, y, target_sr, subtype='PCM_16')
        return True
    except Exception as e:
        print(f"  Warning: Could not process {input_path}: {e}")
        return False


# ─── MedleyDB ────────────────────────────────────────────────

def convert_medleydb(config: dict, verify: bool = False):
    """Convert MedleyDB Melody2 annotations + resample audio."""
    root = config['paths']['project_root']
    melody_dir = os.path.join(root, config['paths']['medleydb_repo'], 'Annotations', 'Melody', 'Melody2')
    audio_dir = os.path.join(root, config['paths']['medleydb_audio'])
    out_labels = os.path.join(root, config['paths']['processed_labels'])
    out_audio = os.path.join(root, config['paths']['processed_audio'])
    
    os.makedirs(out_labels, exist_ok=True)
    os.makedirs(out_audio, exist_ok=True)
    
    melody_files = sorted(glob.glob(os.path.join(melody_dir, '*.csv')))
    print(f"\n[MedleyDB] Found {len(melody_files)} melody annotation files")
    
    converted = 0
    for mf in melody_files:
        basename = os.path.basename(mf).replace('_MELODY2.csv', '')
        
        # Find matching audio
        audio_path = os.path.join(audio_dir, basename, f"{basename}_MIX.wav")
        if not os.path.exists(audio_path):
            if verify:
                print(f"  Skipping {basename}: no audio found")
            continue
        
        # Convert F0 to notes
        out_csv = os.path.join(out_labels, f"medleydb_{basename}.csv")
        times, f0s = load_f0_csv(mf)
        notes = f0_to_notes(times, f0s)
        
        if len(notes) == 0:
            if verify:
                print(f"  Skipping {basename}: no notes detected")
            continue
        
        save_notes_csv(notes, out_csv, "medleydb")
        
        # Resample audio
        out_wav = os.path.join(out_audio, f"medleydb_{basename}.wav")
        if not os.path.exists(out_wav):
            resample_audio(audio_path, out_wav, config['audio']['sample_rate'])
        
        converted += 1
        if verify and converted <= 3:
            print(f"  {basename}: {len(notes)} notes, "
                  f"pitch range MIDI {min(n['pitch_midi'] for n in notes)}-"
                  f"{max(n['pitch_midi'] for n in notes)}")
    
    print(f"[MedleyDB] Converted {converted} tracks")
    return converted


# ─── MIR-ST500 ───────────────────────────────────────────────

def convert_mir_st500(config: dict, verify: bool = False):
    """Convert MIR-ST500 JSON annotations + resample available audio."""
    root = config['paths']['project_root']
    repo_dir = os.path.join(root, config['paths']['mir_st500_repo'])
    audio_dir = os.path.join(root, config['paths']['mir_st500_audio'])
    out_labels = os.path.join(root, config['paths']['processed_labels'])
    out_audio = os.path.join(root, config['paths']['processed_audio'])
    
    json_path = os.path.join(repo_dir, 'MIR-ST500_corrected.json')
    
    # Convert all annotations
    count = convert_mir_st500_json(json_path, out_labels)
    print(f"\n[MIR-ST500] Converted {count} annotation files")
    
    # Resample available audio files
    audio_converted = 0
    for song_dir in sorted(glob.glob(os.path.join(audio_dir, '*'))):
        if not os.path.isdir(song_dir):
            continue
        song_id = os.path.basename(song_dir)
        
        # Find audio file (m4a or wav)
        audio_files = glob.glob(os.path.join(song_dir, '*.m4a')) + \
                      glob.glob(os.path.join(song_dir, '*.wav')) + \
                      glob.glob(os.path.join(song_dir, '*.mp3'))
        
        if not audio_files:
            continue
        
        out_wav = os.path.join(out_audio, f"mir_st500_{song_id}.wav")
        if not os.path.exists(out_wav):
            if resample_audio(audio_files[0], out_wav, config['audio']['sample_rate']):
                audio_converted += 1
        else:
            audio_converted += 1
    
    print(f"[MIR-ST500] Audio available for {audio_converted} tracks")
    return count


# ─── DALI ────────────────────────────────────────────────────

def convert_dali(config: dict, verify: bool = False):
    """
    Convert DALI annotations to unified format.
    Uses dali-dataset package to load gz annotation files.
    """
    root = config['paths']['project_root']
    dali_dir = os.path.join(root, config['paths']['dali_repo'])
    out_labels = os.path.join(root, config['paths']['processed_labels'])
    
    # Try to import DALI
    try:
        # Add DALI code to path
        dali_code_path = os.path.join(dali_dir, 'code')
        sys.path.insert(0, dali_code_path)
        import DALI as dali_code
    except ImportError:
        try:
            import DALI as dali_code
        except ImportError:
            print("[DALI] dali-dataset not installed. Run: pip install dali-dataset")
            print("[DALI] Or install from local: cd 'DALI repo/code' && pip install .")
            return 0
    
    # Find DALI data (gz files)
    versions_dir = os.path.join(dali_dir, 'versions')
    dali_data_dirs = glob.glob(os.path.join(versions_dir, 'v*'))
    
    if not dali_data_dirs:
        print("[DALI] No version data found in versions/. Download DALI data first.")
        print("  See: https://github.com/gabolsgabs/DALI/blob/master/versions/")
        return 0
    
    dali_data_path = sorted(dali_data_dirs)[-1]  # Use latest version
    print(f"\n[DALI] Loading data from {dali_data_path}")
    
    try:
        # Load DALI dataset
        gt_files = glob.glob(os.path.join(dali_data_path, '*ground_truth*'))
        gt_file = gt_files[0] if gt_files else None
        
        dali_data = dali_code.get_the_DALI_dataset(dali_data_path, gt_file=gt_file)
        print(f"[DALI] Loaded {len(dali_data)} entries")
    except Exception as e:
        print(f"[DALI] Error loading data: {e}")
        return 0
    
    max_songs = config.get('dali', {}).get('max_songs', 1500)
    converted = 0
    
    for dali_id, entry in list(dali_data.items())[:max_songs]:
        try:
            annot = entry.annotations['annot']
            if 'notes' not in annot:
                if entry.annotations['type'] != 'horizontal':
                    entry.horizontal2vertical()
                    entry.vertical2horizontal()
                annot = entry.annotations['annot']
            
            if 'notes' not in annot:
                continue
            
            notes = []
            for note_data in annot['notes']:
                onset = note_data['time'][0]
                offset = note_data['time'][1]
                freq_start = note_data['freq'][0]
                freq_end = note_data['freq'][1]
                avg_freq = (freq_start + freq_end) / 2
                
                if avg_freq <= 0:
                    continue
                
                pitch_midi = int(round(hz_to_midi(avg_freq)))
                if pitch_midi < 21 or pitch_midi > 108:
                    continue
                
                if offset - onset < 0.05:
                    continue
                
                notes.append({
                    'onset': round(onset, 6),
                    'offset': round(offset, 6),
                    'pitch_midi': pitch_midi,
                    'pitch_hz': round(avg_freq, 2)
                })
            
            if len(notes) > 0:
                safe_id = dali_id.replace('/', '_').replace(' ', '_')
                out_csv = os.path.join(out_labels, f"dali_{safe_id}.csv")
                save_notes_csv(notes, out_csv, "dali")
                converted += 1
        except Exception as e:
            if verify:
                print(f"  Error processing {dali_id}: {e}")
            continue
    
    print(f"[DALI] Converted {converted} tracks")
    return converted


def convert_dali_tismir(config: dict, verify: bool = False):
    """
    Convert DALI TISMIR annotations to unified format.
    Reads .gz pickle files directly from annot_tismir/ directory.
    Each .gz file is a DALI Annotations object with note-level data.
    """
    root = config['paths']['project_root']
    annot_dir = os.path.join(root, 'annot_tismir')
    out_labels = os.path.join(root, config['paths']['processed_labels'])

    if not os.path.isdir(annot_dir):
        print("[DALI-TISMIR] annot_tismir/ directory not found.")
        return 0

    import gzip
    import pickle

    os.makedirs(out_labels, exist_ok=True)
    gz_files = sorted(glob.glob(os.path.join(annot_dir, '*.gz')))
    print(f"\n[DALI-TISMIR] Found {len(gz_files)} annotation files")

    converted = 0
    skipped_no_notes = 0
    skipped_empty = 0

    for gz_path in gz_files:
        entry_id = os.path.basename(gz_path).replace('.gz', '')
        out_csv = os.path.join(out_labels, f"dali_{entry_id}.csv")

        # Skip if already converted
        if os.path.exists(out_csv):
            converted += 1
            continue

        try:
            with gzip.open(gz_path, 'rb') as f:
                entry = pickle.load(f)

            annot = entry.annotations
            if not isinstance(annot, dict) or 'annot' not in annot:
                skipped_no_notes += 1
                continue

            note_data = annot['annot'].get('notes', [])
            if not note_data:
                skipped_no_notes += 1
                continue

            notes = []
            for nd in note_data:
                onset = nd['time'][0]
                offset = nd['time'][1]
                freq_start = nd['freq'][0]
                freq_end = nd['freq'][1]
                avg_freq = (freq_start + freq_end) / 2

                if avg_freq <= 0:
                    continue

                pitch_midi = int(round(hz_to_midi(avg_freq)))
                if pitch_midi < 21 or pitch_midi > 108:
                    continue

                if offset - onset < 0.05:
                    continue

                notes.append({
                    'onset': round(onset, 6),
                    'offset': round(offset, 6),
                    'pitch_midi': pitch_midi,
                    'pitch_hz': round(avg_freq, 2)
                })

            if len(notes) > 0:
                save_notes_csv(notes, out_csv, "dali")
                converted += 1

                if verify and converted <= 5:
                    print(f"  {entry_id}: {len(notes)} notes, "
                          f"pitch range MIDI {min(n['pitch_midi'] for n in notes)}-"
                          f"{max(n['pitch_midi'] for n in notes)}")
            else:
                skipped_empty += 1

        except Exception as e:
            if verify:
                print(f"  Error processing {entry_id}: {e}")
            continue

    print(f"[DALI-TISMIR] Converted {converted} tracks "
          f"(skipped: {skipped_no_notes} no notes, {skipped_empty} empty after filter)")
    return converted


def fetch_dali_audio(config: dict):
    """Download DALI audio using dali_code.get_audio()."""
    root = config['paths']['project_root']
    dali_dir = os.path.join(root, config['paths']['dali_repo'])
    audio_out = os.path.join(root, config.get('dali', {}).get('audio_output_dir', 'data/raw/dali_audio'))
    os.makedirs(audio_out, exist_ok=True)
    
    try:
        dali_code_path = os.path.join(dali_dir, 'code')
        sys.path.insert(0, dali_code_path)
        import DALI as dali_code
    except ImportError:
        try:
            import DALI as dali_code
        except ImportError:
            print("[DALI] dali-dataset not installed.")
            return
    
    # Load info
    versions_dir = os.path.join(dali_dir, 'versions')
    dali_data_dirs = glob.glob(os.path.join(versions_dir, 'v*'))
    if not dali_data_dirs:
        print("[DALI] No data dir found.")
        return
    
    dali_data_path = sorted(dali_data_dirs)[-1]
    info_files = glob.glob(os.path.join(dali_data_path, 'info', '*INFO*'))
    
    if info_files:
        dali_info = dali_code.get_info(info_files[0])
        max_songs = config.get('dali', {}).get('max_songs', 1500)
        
        # Filter to max_songs working entries
        keep_ids = [entry[0] for entry in dali_info if entry[3] == True][:max_songs]
        print(f"[DALI] Fetching audio for {len(keep_ids)} songs...")
        errors = dali_code.get_audio(dali_info, audio_out, keep=keep_ids)
        print(f"[DALI] Audio fetch complete. Errors: {len(errors)}")
    else:
        print("[DALI] No INFO file found. Trying to load full dataset...")
        dali_data = dali_code.get_the_DALI_dataset(dali_data_path)
        print(f"[DALI] Would need INFO file for audio download. Check {dali_data_path}/info/")


def download_dali_tismir_audio(config: dict, max_workers: int = 4):
    """
    Download audio for DALI TISMIR entries using yt-dlp.
    Extracts YouTube IDs from annotation .gz files and downloads as WAV.
    """
    import gzip
    import pickle
    import subprocess

    root = config['paths']['project_root']
    annot_dir = os.path.join(root, 'annot_tismir')
    out_audio = os.path.join(root, config['paths']['processed_audio'])
    out_labels = os.path.join(root, config['paths']['processed_labels'])

    os.makedirs(out_audio, exist_ok=True)

    # Check yt-dlp is available
    try:
        subprocess.run(['yt-dlp', '--version'], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("[DALI-TISMIR] yt-dlp not found. Install: pip install yt-dlp")
        return 0

    target_sr = config['audio']['sample_rate']
    gz_files = sorted(glob.glob(os.path.join(annot_dir, '*.gz')))

    # Only download for entries that have converted labels
    label_ids = {
        os.path.basename(f).replace('.csv', '').replace('dali_', '')
        for f in glob.glob(os.path.join(out_labels, 'dali_*.csv'))
    }

    print(f"[DALI-TISMIR] {len(label_ids)} labels exist, checking audio...")

    downloaded = 0
    skipped = 0
    failed = 0

    for gz_path in gz_files:
        entry_id = os.path.basename(gz_path).replace('.gz', '')
        if entry_id not in label_ids:
            continue

        out_wav = os.path.join(out_audio, f"dali_{entry_id}.wav")
        if os.path.exists(out_wav):
            skipped += 1
            continue

        try:
            with gzip.open(gz_path, 'rb') as f:
                entry = pickle.load(f)
            yt_id = entry.info.get('audio', {}).get('url', '')
            if not yt_id:
                failed += 1
                continue

            yt_url = f"https://www.youtube.com/watch?v={yt_id}"
            tmp_wav = out_wav + '.tmp.wav'

            result = subprocess.run([
                'yt-dlp',
                '-x', '--audio-format', 'wav',
                '--audio-quality', '0',
                '-o', tmp_wav.replace('.wav', '.%(ext)s'),
                '--no-playlist',
                '--quiet',
                yt_url
            ], capture_output=True, timeout=120)

            if result.returncode != 0:
                failed += 1
                # Clean up partial files
                for f in glob.glob(tmp_wav.replace('.wav', '.*')):
                    os.remove(f)
                continue

            # Resample to target SR
            if os.path.exists(tmp_wav):
                resample_audio(tmp_wav, out_wav, target_sr)
                os.remove(tmp_wav)
                downloaded += 1
            else:
                # yt-dlp may have saved with different extension
                tmp_files = glob.glob(tmp_wav.replace('.wav', '.*'))
                if tmp_files:
                    resample_audio(tmp_files[0], out_wav, target_sr)
                    os.remove(tmp_files[0])
                    downloaded += 1
                else:
                    failed += 1

            if (downloaded + failed) % 50 == 0:
                print(f"  Progress: {downloaded} downloaded, {failed} failed, {skipped} skipped")

        except Exception as e:
            failed += 1
            # Clean up partial files
            for f in glob.glob(out_wav + '*'):
                if f != out_wav:
                    os.remove(f)
            continue

    print(f"[DALI-TISMIR] Audio: {downloaded} downloaded, {skipped} already existed, {failed} failed")
    return downloaded


# ─── Main ────────────────────────────────────────────────────

def convert_all(config: dict, verify: bool = False, datasets: Optional[List[str]] = None):
    """Convert all (or specified) datasets."""
    all_datasets = ['medleydb', 'mir_st500', 'dali', 'dali_tismir']

    if datasets is None:
        datasets = all_datasets

    total = 0
    for ds in datasets:
        if ds == 'medleydb':
            total += convert_medleydb(config, verify)
        elif ds == 'mir_st500':
            total += convert_mir_st500(config, verify)
        elif ds == 'dali':
            total += convert_dali(config, verify)
        elif ds == 'dali_tismir':
            total += convert_dali_tismir(config, verify)
        else:
            print(f"Unknown dataset: {ds}")
    
    print(f"\n{'='*50}")
    print(f"Total converted: {total} tracks")
    
    # Summary
    labels_dir = os.path.join(config['paths']['project_root'], config['paths']['processed_labels'])
    label_files = glob.glob(os.path.join(labels_dir, '*.csv'))
    print(f"Label files in {labels_dir}: {len(label_files)}")
    
    audio_dir = os.path.join(config['paths']['project_root'], config['paths']['processed_audio'])
    audio_files = glob.glob(os.path.join(audio_dir, '*.wav'))
    print(f"Audio files in {audio_dir}: {len(audio_files)}")
    
    # Count matched pairs
    label_basenames = {os.path.splitext(os.path.basename(f))[0] for f in label_files}
    audio_basenames = {os.path.splitext(os.path.basename(f))[0] for f in audio_files}
    matched = label_basenames & audio_basenames
    print(f"Matched audio+label pairs: {len(matched)}")
    
    return total


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert dataset annotations")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--datasets", nargs='+', default=None,
                        help="Datasets to convert (medleydb, mir_st500, dali, dali_tismir)")
    parser.add_argument("--verify", action="store_true", help="Print verification info")
    parser.add_argument("--fetch-dali-audio", action="store_true",
                        help="Download DALI audio via dali_code.get_audio()")
    parser.add_argument("--download-tismir-audio", action="store_true",
                        help="Download DALI TISMIR audio via yt-dlp")

    args = parser.parse_args()
    config = load_config(args.config)

    if args.fetch_dali_audio:
        fetch_dali_audio(config)
    elif args.download_tismir_audio:
        download_dali_tismir_audio(config)
    else:
        convert_all(config, args.verify, args.datasets)
