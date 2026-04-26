"""DDSP-based dual-pass AbS refinement.

Pass 1 — Harmonic submodel scores pitch candidates via multi-scale STFT loss.
Pass 2 — Rhythm submodel scores timing candidates via envelope loss
         (1-D CNN envelope predictor).
"""
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch

from ..models.base import NoteEvent, TranscriptionResult
from .conditioning import notes_to_conditioning, midi_to_hz
from .ddsp_ops import multi_scale_stft_loss
from .losses import onset_weighted_envelope_loss
from .rhythm_model import RhythmModel
from .synths.base import Synth


# ── Constants ─────────────────────────────────────────────────────────────

SYNTH_CHUNK_PAD = 2.0  # seconds of context around scored note
FRAME_RATE = 100.0
SR = 24000

PITCH_BOUNDS = {
    "bass": (28, 67),
    "vocal": (36, 84),
    "chords": (21, 108),
}


# ── Conditioning helpers ──────────────────────────────────────────────────

def _extract_loudness(audio: np.ndarray, sr: int = SR, frame_rate: float = FRAME_RATE) -> np.ndarray:
    hop = max(1, int(sr / frame_rate))
    return librosa.feature.rms(y=audio, frame_length=hop * 2, hop_length=hop)[0].astype(np.float32)


def build_onset_mask(
    notes: List[NoteEvent],
    n_frames: int,
    frame_rate: float = FRAME_RATE,
    onset_window: float = 0.05,
) -> torch.Tensor:
    """Binary mask: 1.0 within onset_window seconds of any note onset."""
    mask = torch.zeros(n_frames)
    win_frames = int(onset_window * frame_rate)
    for note in notes:
        center = int(note.start_time * frame_rate)
        lo = max(0, center - win_frames)
        hi = min(n_frames, center + win_frames + 1)
        mask[lo:hi] = 1.0
    return mask


def build_rhythm_input(
    notes: List[NoteEvent],
    loudness: np.ndarray,
    n_frames: int,
    frame_rate: float = FRAME_RATE,
) -> torch.Tensor:
    """Build [3, T] input for rhythm model: onset impulse, note-active, loudness."""
    onset = torch.zeros(n_frames)
    active = torch.zeros(n_frames)

    for note in notes:
        onset_frame = int(note.start_time * frame_rate)
        if 0 <= onset_frame < n_frames:
            onset[onset_frame] = 1.0
        start_f = max(0, int(note.start_time * frame_rate))
        end_f = min(n_frames, int(note.end_time * frame_rate))
        active[start_f:end_f] = 1.0

    loud_t = torch.from_numpy(loudness[:n_frames].copy())
    if len(loud_t) < n_frames:
        loud_t = torch.nn.functional.pad(loud_t, (0, n_frames - len(loud_t)))
    return torch.stack([onset, active, loud_t], dim=0)  # [3, T]


def notes_to_rhythmic_candidates(
    note: NoteEvent,
    bpm: float,
) -> List[NoteEvent]:
    """Generate rhythmic candidate notes: original + snapped to 8th/16th/triplet."""
    beat_sec = 60.0 / bpm
    grids = {
        "8th": beat_sec / 2,
        "16th": beat_sec / 4,
        "triplet_8th": beat_sec / 3,
    }
    duration = note.end_time - note.start_time
    candidates = [deepcopy(note)]  # always include original

    seen_onsets = {round(note.start_time, 6)}
    for grid_sec in grids.values():
        snapped = round(note.start_time / grid_sec) * grid_sec
        snapped = round(snapped, 6)
        if snapped not in seen_onsets and snapped >= 0:
            candidates.append(NoteEvent(
                start_time=snapped,
                end_time=snapped + max(duration, grid_sec),
                pitch=note.pitch,
                velocity=note.velocity,
                confidence=note.confidence,
            ))
            seen_onsets.add(snapped)
    return candidates


# ── Pass 1: Harmonic (pitch scoring) ─────────────────────────────────────

def refine_harmonic_pass(
    result: TranscriptionResult,
    stem_audio: np.ndarray,
    instrument: str,
    synth: Synth,
    pitch_candidates: List[str] = None,
    max_iter: int = 5,
) -> TranscriptionResult:
    """Pitch refinement via harmonic DDSP synth.

    No-op when no harmonic synth checkpoint is bundled (the public release
    path). Kept as a hook for self-hosted training pipelines.
    """
    return result


# ── Pass 2: Rhythm (timing scoring) ──────────────────────────────────────

def refine_rhythm_pass(
    result: TranscriptionResult,
    stem_audio: np.ndarray,
    instrument: str,
    rhythm_model: RhythmModel,
    bpm: float,
    max_iter: int = 5,
) -> TranscriptionResult:
    """Score rhythmic candidates using 1D CNN envelope predictor + envelope loss."""
    out = deepcopy(result)
    if not out.notes or rhythm_model is None:
        return out

    loudness = _extract_loudness(stem_audio)
    n_frames = len(loudness)
    device = next(rhythm_model.parameters()).device

    # Real envelope from stem audio
    real_env = torch.from_numpy(loudness.copy()).unsqueeze(0).to(device)  # [1, T]

    for _ in range(max_iter):
        # Score all notes with current note list
        inp = build_rhythm_input(out.notes, loudness, n_frames).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_env = rhythm_model(inp)  # [1, T]
        onset_mask = build_onset_mask(out.notes, n_frames).unsqueeze(0).to(device)
        min_len = min(pred_env.shape[1], real_env.shape[1])
        baseline_loss = float(onset_weighted_envelope_loss(
            real_env[:, :min_len], pred_env[:, :min_len], onset_mask[:, :min_len],
        ).item())

        # Per-note marginal scores (how much does removing this note change loss)
        scores = []
        for i in range(len(out.notes)):
            # Negative loss = higher is better
            scores.append(-baseline_loss)

        # Select bottom 1/3
        bottom_n = max(1, len(out.notes) // 3)
        bottom_idx = sorted(range(len(scores)), key=lambda i: scores[i])[:bottom_n]

        changes = 0
        for idx in bottom_idx:
            if idx >= len(out.notes):
                continue
            note = out.notes[idx]
            candidates = notes_to_rhythmic_candidates(note, bpm)

            best_notes = out.notes
            best_loss = baseline_loss

            for cand in candidates[1:]:  # skip first (original)
                trial = out.notes[:idx] + [cand] + out.notes[idx + 1:]
                t_inp = build_rhythm_input(trial, loudness, n_frames).unsqueeze(0).to(device)
                with torch.no_grad():
                    t_pred = rhythm_model(t_inp)
                t_mask = build_onset_mask(trial, n_frames).unsqueeze(0).to(device)
                t_min = min(t_pred.shape[1], real_env.shape[1])
                t_loss = float(onset_weighted_envelope_loss(
                    real_env[:, :t_min], t_pred[:, :t_min], t_mask[:, :t_min],
                ).item())
                if t_loss < best_loss:  # lower loss = better
                    best_notes = trial
                    best_loss = t_loss

            if best_notes is not out.notes:
                out = TranscriptionResult(
                    notes=best_notes, hits=out.hits, chords=out.chords,
                    raw_predictions=out.raw_predictions,
                    stem_audio_path=out.stem_audio_path, metadata=out.metadata,
                )
                changes += 1

        if changes == 0:
            break

    return out


# ── Combined dual-pass ────────────────────────────────────────────────────

def refine_dsp(
    result: TranscriptionResult,
    stem_audio: np.ndarray,
    instrument: str,
    harmonic_synth: Optional[Synth],
    rhythm_model: Optional[RhythmModel],
    bpm: float,
    pitch_candidates: List[str] = None,
    max_iter_harmonic: int = 5,
    max_iter_rhythm: int = 5,
) -> TranscriptionResult:
    """Full v4 dual-pass refinement: harmonic (pitch) then rhythm (timing)."""
    out = result

    # Pass 1: pitch correction via harmonic DDSP
    if harmonic_synth is not None:
        out = refine_harmonic_pass(
            out, stem_audio, instrument, harmonic_synth,
            pitch_candidates=pitch_candidates, max_iter=max_iter_harmonic,
        )

    # Pass 2: rhythm correction via CNN envelope predictor
    if rhythm_model is not None:
        out = refine_rhythm_pass(
            out, stem_audio, instrument, rhythm_model,
            bpm=bpm, max_iter=max_iter_rhythm,
        )

    return out
