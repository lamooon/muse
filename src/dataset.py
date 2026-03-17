"""
Vocal Melody Transcription Dataset — PyTorch Dataset
Loads audio + note labels from HuggingFace or local splits,
produces frame-level onset/pitch/frame targets at 50fps.
Supports on-the-fly augmentation (pitch shift, noise, EQ, downsample).
"""

import os
import csv
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import librosa
import yaml


def midi_to_bin(midi_note, min_pitch=21, max_pitch=108):
    """Convert MIDI note to pitch bin index."""
    if midi_note < min_pitch or midi_note > max_pitch:
        return -1
    return midi_note - min_pitch


def load_notes(csv_path):
    """Load notes from unified CSV."""
    notes = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            notes.append({
                'onset': float(row['onset_sec']),
                'offset': float(row['offset_sec']),
                'pitch_midi': int(row['pitch_midi']),
            })
    return notes


def notes_to_frames(notes, num_frames, fps=50, min_pitch=21, max_pitch=108,
                    onset_smooth_sigma=1.0):
    """
    Convert note events to frame-level targets.

    Returns:
        onset_frames: (num_frames,) float — Gaussian-smoothed onset peaks
        frame_active: (num_frames,) binary — 1 during active voiced frames
        pitch_frames: (num_frames,) int — pitch bin index (0 = unvoiced)
    """
    num_pitches = max_pitch - min_pitch + 1
    onset_frames = np.zeros(num_frames, dtype=np.float32)
    frame_active = np.zeros(num_frames, dtype=np.float32)
    pitch_frames = np.zeros(num_frames, dtype=np.int64)  # 0 = unvoiced

    for note in notes:
        onset_frame = int(note['onset'] * fps)
        offset_frame = int(note['offset'] * fps)
        pitch_bin = midi_to_bin(note['pitch_midi'], min_pitch, max_pitch)

        if pitch_bin < 0:
            continue

        onset_frame = min(onset_frame, num_frames - 1)
        offset_frame = min(offset_frame, num_frames)

        # Gaussian-smoothed onset target (σ=1 frame, ±2 frame window)
        if onset_frame < num_frames and onset_smooth_sigma > 0:
            radius = int(2 * onset_smooth_sigma + 0.5)
            for df in range(-radius, radius + 1):
                f = onset_frame + df
                if 0 <= f < num_frames:
                    val = np.exp(-0.5 * (df / onset_smooth_sigma) ** 2)
                    onset_frames[f] = max(onset_frames[f], val)
        elif onset_frame < num_frames:
            onset_frames[onset_frame] = 1.0

        for f in range(onset_frame, min(offset_frame, num_frames)):
            frame_active[f] = 1.0
            pitch_frames[f] = pitch_bin + 1  # +1 because 0 = unvoiced

    return onset_frames, frame_active, pitch_frames


class OnTheFlyAugmentor:
    """
    Applies random augmentations to audio + notes at training time.
    Replaces pre-computed augmentation files to save disk space.

    Label-aware: pitch shift adjusts MIDI labels.
    Label-preserving: noise, EQ, downsample don't change labels.
    """

    def __init__(self, sr=24000, prob=0.5,
                 pitch_shift_range=(-4, 4),
                 time_stretch_range=(0.85, 1.15),
                 noise_snr_range=(10, 40),
                 eq_gain_db=3.0, eq_bands=3,
                 downsample_rates=(16000, 22050),
                 oneshot_dir=None):
        self.sr = sr
        self.prob = prob
        self.pitch_shift_range = pitch_shift_range
        self.time_stretch_range = time_stretch_range
        self.noise_snr_range = noise_snr_range
        self.eq_gain_db = eq_gain_db
        self.eq_bands = eq_bands
        self.downsample_rates = downsample_rates
        # Vocal bleed oneshots
        self.oneshot_files = []
        if oneshot_dir and os.path.isdir(oneshot_dir):
            import glob
            for ext in ('*.wav', '*.mp3', '*.aif', '*.aiff', '*.flac'):
                self.oneshot_files.extend(
                    glob.glob(os.path.join(oneshot_dir, '**', ext), recursive=True))
            if self.oneshot_files:
                print(f"[Augmentor] Loaded {len(self.oneshot_files)} vocal oneshots for bleed")

    def __call__(self, audio, notes, min_pitch=21, max_pitch=108):
        """
        Args:
            audio: np.ndarray (samples,)
            notes: list of dicts with 'onset', 'offset', 'pitch_midi'
        Returns:
            audio, notes (possibly modified)
        """
        if random.random() > self.prob:
            return audio, notes

        # Pick 1-2 random augmentations per call
        augmentations = ['pitch_shift', 'time_stretch', 'noise', 'eq', 'downsample']
        if self.oneshot_files:
            augmentations.append('vocal_bleed')
        n_augs = random.randint(1, 2)
        chosen = random.sample(augmentations, n_augs)

        # Order: time_stretch before pitch_shift (stretch changes timing,
        # then pitch shift changes key — simulates different tempo + key)
        order = ['time_stretch', 'pitch_shift', 'downsample', 'noise', 'eq', 'vocal_bleed']
        chosen.sort(key=lambda x: order.index(x) if x in order else len(order))

        for aug in chosen:
            if aug == 'pitch_shift':
                audio, notes = self._pitch_shift(audio, notes, min_pitch, max_pitch)
            elif aug == 'time_stretch':
                audio, notes = self._time_stretch(audio, notes)
            elif aug == 'noise':
                audio = self._add_noise(audio)
            elif aug == 'eq':
                audio = self._random_eq(audio)
            elif aug == 'downsample':
                audio = self._downsample_resample(audio)
            elif aug == 'vocal_bleed':
                audio = self._add_vocal_bleed(audio)

        return audio, notes

    def _time_stretch(self, audio, notes):
        """Time stretch audio + adjust onset/offset labels."""
        lo, hi = self.time_stretch_range
        rate = random.uniform(lo, hi)
        if abs(rate - 1.0) < 0.01:
            return audio, notes
        stretched = librosa.effects.time_stretch(y=audio, rate=rate)
        new_notes = []
        for n in notes:
            new_notes.append({
                'onset': n['onset'] / rate,
                'offset': n['offset'] / rate,
                'pitch_midi': n['pitch_midi'],
            })
        return stretched, new_notes

    def _pitch_shift(self, audio, notes, min_pitch, max_pitch):
        lo, hi = self.pitch_shift_range
        semitones = random.randint(lo, hi)
        if semitones == 0:
            return audio, notes
        shifted = librosa.effects.pitch_shift(y=audio, sr=self.sr, n_steps=semitones)
        new_notes = []
        for n in notes:
            new_midi = n['pitch_midi'] + semitones
            if min_pitch <= new_midi <= max_pitch:
                new_notes.append({
                    'onset': n['onset'],
                    'offset': n['offset'],
                    'pitch_midi': new_midi,
                })
        return shifted, new_notes

    def _add_noise(self, audio):
        snr_db = random.uniform(*self.noise_snr_range)
        noise = np.random.randn(len(audio)).astype(np.float32)
        sig_power = np.mean(audio ** 2) + 1e-10
        noise_power = np.mean(noise ** 2) + 1e-10
        scale = np.sqrt(sig_power / (10 ** (snr_db / 10)) / noise_power)
        return audio + scale * noise

    def _random_eq(self, audio):
        try:
            from scipy.signal import butter, sosfilt
        except ImportError:
            return audio
        nyq = self.sr / 2
        result = audio.copy()
        for _ in range(self.eq_bands):
            center = random.uniform(100, min(8000, nyq - 100))
            bw = random.uniform(100, 1000)
            low = max(20, center - bw / 2) / nyq
            high = min(0.99, (center + bw / 2) / nyq)
            if low >= high:
                continue
            gain = 10 ** (random.uniform(-self.eq_gain_db, self.eq_gain_db) / 20)
            try:
                sos = butter(2, [low, high], btype='band', output='sos')
                band = sosfilt(sos, audio)
                result = result + (gain - 1) * band
            except Exception:
                continue
        return result

    def _downsample_resample(self, audio):
        target_sr = random.choice(self.downsample_rates)
        down = librosa.resample(audio, orig_sr=self.sr, target_sr=target_sr)
        return librosa.resample(down, orig_sr=target_sr, target_sr=self.sr)

    def _add_vocal_bleed(self, audio, snr_db_range=(25, 40)):
        """Overlay a random vocal oneshot at low volume to simulate Demucs bleed."""
        path = random.choice(self.oneshot_files)
        try:
            import soundfile as sf
            try:
                oneshot, sr = sf.read(path, dtype='float32')
                if oneshot.ndim > 1:
                    oneshot = oneshot.mean(axis=1)
                if sr != self.sr:
                    oneshot = librosa.resample(oneshot, orig_sr=sr, target_sr=self.sr)
            except Exception:
                oneshot, _ = librosa.load(path, sr=self.sr, mono=True)
        except Exception:
            return audio
        # Place at random position
        if len(oneshot) >= len(audio):
            oneshot = oneshot[:len(audio)]
        else:
            start = random.randint(0, len(audio) - len(oneshot))
            padded = np.zeros_like(audio)
            padded[start:start + len(oneshot)] = oneshot
            oneshot = padded
        snr_db = random.uniform(*snr_db_range)
        sig_power = np.mean(audio ** 2) + 1e-10
        noise_power = np.mean(oneshot ** 2) + 1e-10
        scale = np.sqrt(sig_power / (10 ** (snr_db / 10)) / noise_power)
        return audio + scale * oneshot


class VocalTranscriptionDataset(Dataset):
    """
    Dataset for vocal melody transcription.
    Loads from local split manifests (train.json / val.json / test.json).
    """

    def __init__(self, config, split='train', data_root=None, augment=False, datasets=None):
        self.config = config
        self.split = split
        self.sr = config['audio']['sample_rate']
        self.hop = config['audio']['hop_length']
        self.fps = self.sr // self.hop
        self.segment_sec = config['audio']['segment_length']
        self.segment_frames = int(self.segment_sec * self.fps)
        self.segment_samples = int(self.segment_sec * self.sr)
        self.min_pitch = config['model']['pitch_decoder']['min_pitch']
        self.max_pitch = config['model']['pitch_decoder']['max_pitch']

        # On-the-fly augmentation (train only)
        self.augmentor = None
        if augment and split == 'train':
            # Look for oneshots relative to data_root
            oneshot_dir = None
            if data_root:
                candidate = os.path.join(data_root, 'augmentation', 'oneshots')
                if os.path.isdir(candidate):
                    oneshot_dir = candidate
            self.augmentor = OnTheFlyAugmentor(sr=self.sr, oneshot_dir=oneshot_dir)
            print(f"[{split}] On-the-fly augmentation enabled")

        if data_root is None:
            data_root = config['paths']['data_dir']
        self.data_root = data_root

        # Load manifest
        manifest_path = os.path.join(data_root, 'splits', f'{split}.json')
        with open(manifest_path) as f:
            self.manifest = json.load(f)

        # Filter by dataset source (for ablation studies)
        if datasets:
            before = len(self.manifest)
            self.manifest = [e for e in self.manifest if e.get('source') in datasets]
            print(f"[{split}] Filtered to datasets {datasets}: {before} → {len(self.manifest)}")

        # Filter to entries that have both audio and label files
        valid = []
        for entry in self.manifest:
            audio_path = os.path.join(data_root, '..', entry['audio'])
            label_path = os.path.join(data_root, '..', entry['label'])
            if os.path.exists(audio_path) and os.path.exists(label_path):
                entry['_audio_path'] = audio_path
                entry['_label_path'] = label_path
                valid.append(entry)
        self.manifest = valid

        # DALI label quality filter (train only — don't filter eval/test)
        if split == 'train':
            before = len(self.manifest)
            quality_filtered = []
            filter_log = []
            for entry in self.manifest:
                if entry.get('source') == 'dali':
                    try:
                        notes = load_notes(entry['_label_path'])
                        if len(notes) < 10:
                            filter_log.append(f"SKIP {entry['_label_path']}: only {len(notes)} notes (<10)")
                            continue
                        durations = [n['offset'] - n['onset'] for n in notes]
                        avg_dur = sum(durations) / len(durations)
                        if avg_dur < 0.08:
                            filter_log.append(f"SKIP {entry['_label_path']}: avg duration {avg_dur:.3f}s (<0.08s)")
                            continue
                        total_time = notes[-1]['offset'] - notes[0]['onset']
                        density = len(notes) / total_time if total_time > 0 else 0
                        if density > 15:
                            filter_log.append(f"SKIP {entry['_label_path']}: density {density:.1f} notes/s (>15)")
                            continue
                    except Exception as e:
                        filter_log.append(f"SKIP {entry.get('_label_path', '?')}: error — {e}")
                        continue
                quality_filtered.append(entry)
            self.manifest = quality_filtered
            filtered = before - len(self.manifest)
            if filtered > 0:
                print(f"[{split}] DALI quality filter: removed {filtered} noisy tracks ({before} → {len(self.manifest)})")
                log_path = os.path.join(data_root, '..', 'debugs', 'dali_filter.log')
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                with open(log_path, 'w') as f:
                    f.write(f"DALI quality filter: {filtered} tracks removed\n\n")
                    for line in filter_log:
                        f.write(line + '\n')
                print(f"[{split}] Filter details written to {log_path}")

        print(f"[{split}] Loaded {len(self.manifest)} entries")

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        entry = self.manifest[idx]
        audio_path = entry['_audio_path']
        label_path = entry['_label_path']

        # Load audio
        audio, _ = librosa.load(audio_path, sr=self.sr, mono=True)
        notes = load_notes(label_path)

        # Segment crop — random for train, deterministic (from start) for eval
        if len(audio) > self.segment_samples:
            if self.split == 'train':
                max_start = len(audio) - self.segment_samples
                start_sample = random.randint(0, max_start)
            else:
                start_sample = 0  # deterministic crop for eval
            end_sample = start_sample + self.segment_samples
            start_sec = start_sample / self.sr

            audio = audio[start_sample:end_sample]

            # Adjust note times relative to segment
            segment_notes = []
            for n in notes:
                n_onset = n['onset'] - start_sec
                n_offset = n['offset'] - start_sec
                if n_offset > 0 and n_onset < self.segment_sec:
                    segment_notes.append({
                        'onset': max(0, n_onset),
                        'offset': min(self.segment_sec, n_offset),
                        'pitch_midi': n['pitch_midi']
                    })
            notes = segment_notes
            num_frames = self.segment_frames
        else:
            num_frames = int(len(audio) / self.sr * self.fps)
            target_len = num_frames * self.hop
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]

        # On-the-fly augmentation (train only, after cropping)
        if self.augmentor is not None:
            audio, notes = self.augmentor(audio, notes, self.min_pitch, self.max_pitch)
            # Re-normalize peak after augmentation
            peak = np.max(np.abs(audio))
            if peak > 1e-6:
                audio = audio * (10 ** (-1.0 / 20) / peak)
            audio = np.clip(audio, -1.0, 1.0)

        # Create frame targets
        onset_frames, frame_active, pitch_frames = notes_to_frames(
            notes, num_frames, self.fps, self.min_pitch, self.max_pitch
        )

        # To tensors
        audio_tensor = torch.from_numpy(audio).float()
        onset_tensor = torch.from_numpy(onset_frames).float()
        frame_tensor = torch.from_numpy(frame_active).float()
        pitch_tensor = torch.from_numpy(pitch_frames).long()

        return {
            'audio': audio_tensor,
            'onset': onset_tensor,
            'frame': frame_tensor,
            'pitch': pitch_tensor,
            'name': entry['name'],
            'source': entry.get('source', 'unknown'),
        }


def collate_fn(batch):
    """Custom collate for variable-length sequences."""
    # Find max length in batch
    max_audio_len = max(b['audio'].shape[0] for b in batch)
    max_frame_len = max(b['onset'].shape[0] for b in batch)

    audios, onsets, frames, pitches, lengths, names, sources = [], [], [], [], [], [], []

    for b in batch:
        audio_len = b['audio'].shape[0]
        frame_len = b['onset'].shape[0]

        # Pad audio
        audio_pad = torch.zeros(max_audio_len)
        audio_pad[:audio_len] = b['audio']
        audios.append(audio_pad)

        # Pad frame targets
        onset_pad = torch.zeros(max_frame_len)
        onset_pad[:frame_len] = b['onset']
        onsets.append(onset_pad)

        frame_pad = torch.zeros(max_frame_len)
        frame_pad[:frame_len] = b['frame']
        frames.append(frame_pad)

        pitch_pad = torch.zeros(max_frame_len, dtype=torch.long)
        pitch_pad[:frame_len] = b['pitch']
        pitches.append(pitch_pad)

        lengths.append(frame_len)
        names.append(b['name'])
        sources.append(b.get('source', 'unknown'))

    return {
        'audio': torch.stack(audios),
        'onset': torch.stack(onsets),
        'frame': torch.stack(frames),
        'pitch': torch.stack(pitches),
        'lengths': torch.tensor(lengths),
        'names': names,
        'sources': sources,
    }
