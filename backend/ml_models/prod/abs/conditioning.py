"""Build DDSP conditioning from a candidate note list.

Key spec invariants (§5.1.1):
  - Loudness is extracted from the real stem audio, then MASKED by
    note-active regions from the candidate note list. Empty regions get
    zero loudness.
  - f0 is built from the note list (piecewise-constant with 10 ms linear
    ramps at boundaries).
  - Overlapping notes: last-writer-wins (monophonic conflict resolution).
"""
from typing import Dict, List

import numpy as np
import torch

from ..models.base import NoteEvent


def midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def notes_to_conditioning(
    notes: List[NoteEvent],
    audio_loudness: np.ndarray,   # [T_frames] loudness from the real stem
    instrument: str,
    sr: int,
    frame_rate: float = 100.0,
) -> Dict[str, torch.Tensor]:
    """Return {"f0": [T_frames], "loudness": [T_frames]} torch tensors."""
    T = len(audio_loudness)
    f0 = np.zeros(T, dtype=np.float32)
    mask = np.zeros(T, dtype=np.float32)

    ramp_frames = max(1, int(0.010 * frame_rate))  # 10 ms linear ramp

    # Sort by start time so "last writer" is deterministic (later notes overwrite)
    sorted_notes = sorted(notes, key=lambda n: n.start_time)
    for note in sorted_notes:
        t_start = max(0, min(int(note.start_time * frame_rate), T))
        t_end = max(0, min(int(note.end_time * frame_rate), T))
        if t_end <= t_start:
            continue
        hz = midi_to_hz(note.pitch)
        note_len = t_end - t_start
        for i in range(t_start, t_end):
            from_start = i - t_start
            to_end = t_end - i - 1
            if note_len > 2 * ramp_frames:
                if from_start < ramp_frames:
                    mask_val = (from_start + 1) / ramp_frames
                elif to_end < ramp_frames:
                    mask_val = (to_end + 1) / ramp_frames
                else:
                    mask_val = 1.0
            else:
                # Short note — triangular envelope
                mid = note_len / 2
                dist = abs(from_start - mid)
                mask_val = max(0.0, 1.0 - dist / max(1.0, mid))
            f0[i] = hz
            mask[i] = mask_val  # last-writer-wins (not +=)

    loudness = audio_loudness.astype(np.float32) * mask
    return {
        "f0": torch.from_numpy(f0),
        "loudness": torch.from_numpy(loudness),
    }
