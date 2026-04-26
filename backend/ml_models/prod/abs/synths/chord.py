"""Chord DDSP synth — voicing-aware, multi-tone, with bass harmonic subtraction.

Solves the voicing mismatch problem (Gemini audit #1, GPT audit #8):
  1. Detect actual voicing from audio CQT (which octave each chord tone sits in)
  2. Subtract bass harmonic energy before searching (prevents fake-fundamental confusion)
  3. Extract per-tone amplitude from the CQT peak (not global loudness)
  4. Synthesize each chord tone via the shared monophonic DDSP synth
  5. Sum per-tone audio, weighted by detected amplitudes

This IS genuine AbS: synthesis step present, comparison via MSS loss.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import librosa

from ..ddsp_ops import harmonic_synthesis, filtered_noise_synthesis
from .base import Synth


# ─── Music theory helpers ────────────────────────────────────────────────

_NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
_NOTE_TO_PC = {n: i for i, n in enumerate(_NOTE_NAMES)}
_NOTE_TO_PC.update({'Db': 1, 'Eb': 3, 'Fb': 4, 'Gb': 6, 'Ab': 8, 'Bb': 10, 'Cb': 11})

_CHORD_INTERVALS = {
    'maj': [0, 4, 7],
    'min': [0, 3, 7],
    '7': [0, 4, 7, 10],
    'maj7': [0, 4, 7, 11],
    'min7': [0, 3, 7, 10],
    'dim': [0, 3, 6],
    'aug': [0, 4, 8],
    'sus2': [0, 2, 7],
    'sus4': [0, 5, 7],
}


def parse_chord_label(label: str) -> Optional[Tuple[int, List[int]]]:
    """Parse 'C#:min7' → (root_pc=1, intervals=[0,3,7,10]) or None for 'N'."""
    if not label or label.upper() == 'N':
        return None
    if ':' in label:
        root_str, quality = label.split(':', 1)
    else:
        root_str, quality = label, 'maj'
    root_pc = _NOTE_TO_PC.get(root_str.strip())
    if root_pc is None:
        return None
    intervals = _CHORD_INTERVALS.get(quality.strip(), _CHORD_INTERVALS.get('maj'))
    return root_pc, intervals


def chord_to_pitch_classes(label: str) -> Optional[List[int]]:
    """Return list of pitch classes (0-11) for a chord label."""
    parsed = parse_chord_label(label)
    if parsed is None:
        return None
    root_pc, intervals = parsed
    return [(root_pc + iv) % 12 for iv in intervals]


# ─── CQT voicing detection ──────────────────────────────────────────────

def detect_voicing(
    pitch_classes: List[int],
    audio: np.ndarray,
    sr: int = 22050,
    bass_notes: Optional[List] = None,
    octave_range: Tuple[int, int] = (2, 6),
    bins_per_octave: int = 36,
) -> List[Tuple[int, float]]:
    """Detect which octave each chord tone sits in from the audio CQT.

    Returns [(midi_pitch, amplitude), ...] for each pitch class.

    Implements Gemini audit mitigations:
      #1: Subtract bass harmonic energy before searching
      #3: Extract per-tone amplitude from CQT peak
    """
    # Compute CQT
    fmin = librosa.note_to_hz('C2')
    n_octaves = octave_range[1] - octave_range[0]
    n_bins = bins_per_octave * n_octaves
    C = np.abs(librosa.cqt(
        y=audio, sr=sr, fmin=fmin,
        n_bins=n_bins, bins_per_octave=bins_per_octave,
    ))
    # Time-average to get a single spectral profile
    cqt_profile = C.mean(axis=1)  # [n_bins]

    # Gemini #1: Subtract bass harmonic energy
    if bass_notes:
        for bn in bass_notes:
            bass_hz = 440.0 * (2.0 ** ((bn.pitch - 69) / 12.0))
            for k in range(1, 8):
                harmonic_hz = bass_hz * k
                if harmonic_hz < fmin or harmonic_hz > fmin * (2 ** n_octaves):
                    continue
                harmonic_bin = int(round(
                    bins_per_octave * np.log2(harmonic_hz / fmin)
                ))
                if 0 <= harmonic_bin < len(cqt_profile):
                    # Suppress ±1 bin around the harmonic
                    for offset in range(-1, 2):
                        b = harmonic_bin + offset
                        if 0 <= b < len(cqt_profile):
                            cqt_profile[b] *= 0.1

    # For each pitch class, find the octave with the most energy
    voicing = []
    for pc in pitch_classes:
        best_midi = None
        best_amp = 0.0
        for octave in range(octave_range[0], octave_range[1] + 1):
            midi = pc + 12 * (octave + 1)  # MIDI = pc + 12*(octave+1) for standard mapping
            if midi < 24 or midi > 96:
                continue
            hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            if hz < fmin or hz > fmin * (2 ** n_octaves):
                continue
            cqt_bin = int(round(bins_per_octave * np.log2(hz / fmin)))
            if 0 <= cqt_bin < len(cqt_profile):
                amp = float(cqt_profile[cqt_bin])
                if amp > best_amp:
                    best_amp = amp
                    best_midi = midi
        if best_midi is not None:
            voicing.append((best_midi, best_amp))
        else:
            # Fallback: middle register
            fallback_midi = pc + 60  # octave 4
            voicing.append((fallback_midi, 0.01))

    return voicing


# ─── Chord DDSP Synth ───────────────────────────────────────────────────

class ChordSynth(Synth):
    """Chord DDSP synth — sum of monophonic DDSP synths with detected voicing.

    Reuses the bass synth architecture (harmonic + noise) per chord tone.
    All tones share weights (single NN, applied per tone).
    Per-tone amplitude from CQT detection (Gemini #3).
    """
    def __init__(
        self,
        sr: int = 22050,
        frame_rate: float = 100.0,
        K: int = 20,
        F_filter: int = 16,
        hidden: int = 64,
        gru_hidden: int = 256,
    ):
        super().__init__()
        self.sr = sr
        self.frame_rate = frame_rate
        self.K = K
        self.F_filter = F_filter

        # Shared per-tone decoder (same architecture as BassSynth)
        self.in_mlp = nn.Sequential(
            nn.Linear(2, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.gru = nn.GRU(
            input_size=hidden, hidden_size=gru_hidden, batch_first=True,
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(gru_hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, K + F_filter),
        )

    def forward_single_tone(
        self,
        f0: torch.Tensor,       # [1, T_frames]
        loudness: torch.Tensor,  # [1, T_frames]
        n_samples: int,
    ) -> torch.Tensor:
        """Synthesize a single chord tone."""
        f0_norm = torch.log(f0 + 1.0) / 10.0
        x = torch.stack([f0_norm, loudness], dim=-1)
        x = self.in_mlp(x)
        x, _ = self.gru(x)
        out = self.out_mlp(x)

        harmonic_amps = out[..., :self.K]
        noise_coeffs = torch.sigmoid(out[..., self.K:])

        x_harm = harmonic_synthesis(f0, harmonic_amps, n_samples=n_samples, sr=self.sr)
        x_noise = filtered_noise_synthesis(noise_coeffs, n_samples=n_samples, sr=self.sr)
        return x_harm + x_noise

    def forward(
        self,
        conditioning: Dict[str, torch.Tensor],
        n_samples: int,
    ) -> torch.Tensor:
        """Synthesize a chord from per-tone conditioning.

        conditioning must have:
          - "tone_f0s": list of [1, T_frames] tensors (one per chord tone)
          - "tone_loudnesses": list of [1, T_frames] tensors
        """
        tone_f0s = conditioning["tone_f0s"]
        tone_loudnesses = conditioning["tone_loudnesses"]

        audio = torch.zeros(1, n_samples, device=tone_f0s[0].device)
        for f0, loud in zip(tone_f0s, tone_loudnesses):
            audio = audio + self.forward_single_tone(f0, loud, n_samples)

        return audio
