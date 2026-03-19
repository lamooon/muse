# dataset_config.py
"""
Multi-dataset configuration for drum transcription.
CORRECTED: S01 is drums in Slakh2100, not S00.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DatasetConfig:
    """Configuration for a single dataset"""
    name: str
    path: Path
    enabled: bool = True
    weight: float = 1.0

    # File structure
    audio_ext: str = ".wav"
    midi_ext: str = ".mid"

    # Optional filters
    subdirs: Optional[List[str]] = None
    exclude_patterns: Optional[List[str]] = None

    # Metadata
    estimated_hours: float = 0.0
    genre: str = "Unknown"
    notes: str = ""


# ============================================================
# DATASET REGISTRY
# ============================================================

BASE_PATH = Path("/Volumes/T7/dataset")

DATASETS = [
    # ========== E-GMD (Extended Groove MIDI Dataset) ==========
    DatasetConfig(
        name="e-gmd",
        path=BASE_PATH / "e-gmd-v1.0.0",
        enabled=True,
        weight=1.0,
        audio_ext=".wav",
        midi_ext=".midi",
        estimated_hours=230,
        genre="Rock/Pop/Funk",
        notes="Structure: drummer*/session*/*.{wav,midi}"
    ),

    # ========== Slakh2100 ==========
    DatasetConfig(
        name="slakh2100",
        path=BASE_PATH / "slakh2100_flac_redux",
        enabled=True,
        weight=1.0,
        audio_ext=".flac",
        midi_ext=".mid",
        estimated_hours=140,
        genre="Multi-genre (synthesized)",
        notes="Structure: {train,test,validation}/Track*/stems/S01.flac + MIDI/S01.mid"
    ),
]


def get_enabled_datasets() -> List[DatasetConfig]:
    """Return only enabled datasets"""
    return [d for d in DATASETS if d.enabled]


def get_dataset_by_name(name: str) -> Optional[DatasetConfig]:
    """Find dataset by name"""
    for d in DATASETS:
        if d.name.lower() == name.lower():
            return d
    return None


def print_dataset_summary():
    """Print summary of all datasets"""
    enabled = get_enabled_datasets()

    print("=" * 80)
    print("📊 DATASET CONFIGURATION SUMMARY")
    print("=" * 80)

    total_hours = sum(d.estimated_hours for d in enabled)

    print(f"\n{'Dataset':<20} {'Status':<10} {'Hours':<10} {'Weight':<10} {'Genre':<20}")
    print("-" * 80)

    for d in DATASETS:
        status = "✅ ENABLED" if d.enabled else "⚪ DISABLED"
        print(f"{d.name:<20} {status:<10} {d.estimated_hours:<10.1f} "
              f"{d.weight:<10.1f} {d.genre:<20}")

    print("-" * 80)
    print(f"{'TOTAL (enabled)':<20} {'':<10} {total_hours:<10.1f}")
    print(f"\nEnabled datasets: {len(enabled)}/{len(DATASETS)}")
    print("=" * 80)


# ============================================================
# DATASET-SPECIFIC LOADERS
# ============================================================

class EGMDLoader:
    """
    E-GMD structure:
    e-gmd-v1.0.0/
    ├── drummer1/
    │   ├── session1/
    │   │   ├── 1_funk_80_beat_4-4_1.midi
    │   │   ├── 1_funk_80_beat_4-4_1.wav
    │   │   └── ...
    │   └── ...
    └── ...
    """

    @staticmethod
    def find_files(dataset_path: Path):
        """Find all e-GMD drum recordings"""
        pairs = []

        # Iterate through drummers
        for drummer_dir in sorted(dataset_path.glob("drummer*")):
            if not drummer_dir.is_dir():
                continue

            # Iterate through sessions
            for session_dir in sorted(drummer_dir.glob("*session*")):
                if not session_dir.is_dir():
                    continue

                # Find all WAV files
                for audio_file in sorted(session_dir.glob("*.wav")):
                    # Skip system files
                    if audio_file.name.startswith("._"):
                        continue

                    # Look for matching MIDI (.midi or .mid)
                    midi_file = audio_file.with_suffix(".midi")
                    if not midi_file.exists():
                        midi_file = audio_file.with_suffix(".mid")

                    if midi_file.exists():
                        pairs.append((str(audio_file), str(midi_file)))

        return pairs


class SlakhLoader:
    """
    Slakh2100 structure (all splits identical):
    slakh2100_flac_redux/
    ├── train/
    │   ├── Track00001/
    │   │   ├── stems/
    │   │   │   ├── S00.flac (piano/keys)
    │   │   │   ├── S01.flac (DRUMS) ← We want this
    │   │   │   ├── S02.flac (bass)
    │   │   │   └── ...
    │   │   ├── MIDI/
    │   │   │   ├── S01.mid (drum MIDI)
    │   │   │   └── all_src.mid
    │   │   └── mix.flac
    │   └── ...
    ├── test/ (same structure)
    └── validation/ (same structure)
    """

    @staticmethod
    def find_files(dataset_path: Path):
        """Find all Slakh drum stems (S01)"""
        pairs = []

        # Check all splits (same structure)
        for split_dir in ["train", "test", "validation"]:
            split_path = dataset_path / split_dir

            if not split_path.exists():
                continue

            # Iterate through Track folders
            for track_dir in sorted(split_path.glob("Track*")):
                if not track_dir.is_dir():
                    continue

                stems_dir = track_dir / "stems"
                midi_dir = track_dir / "MIDI"

                if not stems_dir.exists() or not midi_dir.exists():
                    continue

                # Find S01 drum stem
                drum_audio = None
                for stem_name in ["S01.flac", "S1.flac", "S01.wav", "S1.wav"]:
                    candidate = stems_dir / stem_name
                    if candidate.exists():
                        drum_audio = candidate
                        break

                if drum_audio is None:
                    continue

                # Find S01.mid (drum MIDI)
                midi_file = None

                # Try S01.mid first
                stem_midi = midi_dir / "S01.mid"
                if stem_midi.exists():
                    # VALIDATE it contains drums
                    try:
                        import pretty_midi
                        midi_data = pretty_midi.PrettyMIDI(str(stem_midi))
                        has_drums = any(inst.is_drum for inst in midi_data.instruments)
                        
                        if has_drums:
                            # Count drum events
                            drum_events = sum(
                                len(inst.notes) 
                                for inst in midi_data.instruments 
                                if inst.is_drum
                            )
                            
                            if drum_events >= 10:  # At least 10 drum hits
                                midi_file = stem_midi
                            # else: skip - too few drum events
                        # else: skip - no drum track
                    except Exception:
                        pass  # Skip on MIDI error
                else:
                    # Try S1.mid
                    alt_midi = midi_dir / "S1.mid"
                    if alt_midi.exists():
                        try:
                            import pretty_midi
                            midi_data = pretty_midi.PrettyMIDI(str(alt_midi))
                            has_drums = any(inst.is_drum for inst in midi_data.instruments)
                            if has_drums:
                                drum_events = sum(
                                    len(inst.notes) 
                                    for inst in midi_data.instruments 
                                    if inst.is_drum
                                )
                                if drum_events >= 10:
                                    midi_file = alt_midi
                        except Exception:
                            pass

                # REMOVED: all_src.mid fallback - it contains ALL instruments!

                if midi_file is not None:
                    pairs.append((str(drum_audio), str(midi_file)))

        return pairs


# ============================================================
# MAIN LOADER
# ============================================================

def load_dataset_files(config: DatasetConfig) -> List[tuple]:
    """Load all audio/MIDI pairs from a dataset"""

    if config.name == "e-gmd":
        return EGMDLoader.find_files(config.path)
    elif config.name == "slakh2100":
        return SlakhLoader.find_files(config.path)

    print(f"⚠️  Warning: No loader for {config.name}")
    return []


# ============================================================
# USAGE EXAMPLE
# ============================================================

if __name__ == "__main__":
    print_dataset_summary()

    print("\n" + "=" * 80)
    print("🔍 SCANNING ENABLED DATASETS")
    print("=" * 80 + "\n")

    total_pairs = 0

    for dataset in get_enabled_datasets():
        print(f"\n📂 Scanning {dataset.name}...")
        print(f"   Path: {dataset.path}")

        pairs = load_dataset_files(dataset)

        print(f"   ✓ Found {len(pairs)} aligned pairs")

        # Show examples
        if len(pairs) > 0:
            print(f"\n   Examples:")
            for audio_path, midi_path in pairs[:3]:
                print(f"      Audio: {Path(audio_path).name}")
                print(f"      MIDI:  {Path(midi_path).name}")
                print()

        total_pairs += len(pairs)

    print(f"\n{'=' * 80}")
    print(f"✅ TOTAL: {total_pairs:,} audio/MIDI pairs")
    print(f"{'=' * 80}")