"""Prediction array -> note/hit/chord event conversion utilities."""
import numpy as np
from typing import List, Optional, Dict
from .models.base import NoteEvent, DrumHit, ChordSegment


def merge_overlapping_chunks(
    chunks: List[np.ndarray],
    chunk_hop_frames: int,
    blend_frames: int = 20,
) -> np.ndarray:
    """Merge overlapping prediction chunks with linear blending in overlap region.

    Args:
        chunks: List of (T_i, ...) arrays from overlapping inference chunks.
        chunk_hop_frames: Hop between chunk starts in frames.
        blend_frames: Number of frames for linear blending at chunk edges.

    Returns:
        Merged array (T_total, ...).
    """
    if len(chunks) == 0:
        return np.array([])
    if len(chunks) == 1:
        return chunks[0]

    # Normalise to 2-D for uniform processing
    first = chunks[0]
    is_1d = first.ndim == 1
    if is_1d:
        chunks = [c.reshape(-1, 1) if c.ndim == 1 else c for c in chunks]

    # Calculate total output length
    last_start = (len(chunks) - 1) * chunk_hop_frames
    total_len = last_start + chunks[-1].shape[0]
    n_feats = chunks[0].shape[1]

    merged = np.zeros((total_len, n_feats))
    weights = np.zeros(total_len)

    for i, chunk in enumerate(chunks):
        start = i * chunk_hop_frames
        end = start + chunk.shape[0]

        # Build per-frame weight with linear ramps at edges.
        # First chunk: ramp only at the trailing edge.
        # Last chunk: ramp only at the leading edge.
        # Middle chunks: ramp at both edges.
        chunk_w = np.ones(chunk.shape[0])
        if blend_frames > 0 and chunk.shape[0] > blend_frames:
            if i > 0:
                chunk_w[:blend_frames] = np.linspace(0, 1, blend_frames)
            if i < len(chunks) - 1:
                chunk_w[-blend_frames:] = np.linspace(1, 0, blend_frames)

        # Clip to output bounds
        if end > total_len:
            end = total_len
            chunk = chunk[: end - start]
            chunk_w = chunk_w[: end - start]

        merged[start:end] += chunk * chunk_w[:, np.newaxis]
        weights[start:end] += chunk_w

    weights = np.maximum(weights, 1e-8)
    merged /= weights[:, np.newaxis]

    if is_1d:
        merged = merged.squeeze(-1)

    return merged


def onset_frame_to_notes(
    onset_probs: np.ndarray,
    frame_probs: np.ndarray,
    pitch_probs: np.ndarray,
    hop_length: int,
    sr: int,
    midi_offset: int,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.25,
    min_duration: float = 0.05,
    max_midi: Optional[int] = None,
) -> List[NoteEvent]:
    """Generic melodic note extraction: onset peaks + pitch argmax + frame gating.

    Works for any monophonic-ish melodic instrument (vocal, bass melody lines).

    Args:
        onset_probs: (T,) onset probability per frame.
        frame_probs: (T,) frame / voicing probability per frame.
        pitch_probs: (T, num_pitches) pitch-class probabilities.
        hop_length, sr: for time conversion (frame_time = frame_idx * hop_length / sr).
        midi_offset: lowest MIDI note (pitch_bin 0 = this MIDI note).
        onset_threshold, frame_threshold: detection thresholds.
        min_duration: minimum note duration in seconds.
        max_midi: optional upper MIDI bound.

    Returns:
        List of NoteEvent sorted by start_time.
    """
    frame_dur = hop_length / sr
    T = len(onset_probs)
    pitch_bins = pitch_probs.argmax(axis=1)  # (T,)

    notes: List[NoteEvent] = []
    in_note = False
    start_frame = 0
    current_pitch = 0

    for t in range(T):
        is_voiced = frame_probs[t] > frame_threshold

        # Onset: above threshold AND local maximum
        is_onset = (
            onset_probs[t] > onset_threshold
            and (t == 0 or onset_probs[t] > onset_probs[t - 1])
            and (t == T - 1 or onset_probs[t] > onset_probs[t + 1])
        )

        pitch = pitch_bins[t] + midi_offset

        if is_voiced and not in_note:
            # Start a new note
            in_note = True
            start_frame = t
            current_pitch = pitch

        elif is_voiced and in_note:
            # Check for pitch jump > 2 semitones or new onset -> close old note, open new
            if is_onset or abs(pitch - current_pitch) > 2:
                dur = (t - start_frame) * frame_dur
                if dur >= min_duration:
                    notes.append(NoteEvent(
                        start_time=start_frame * frame_dur,
                        end_time=t * frame_dur,
                        pitch=current_pitch,
                        velocity=int(min(127, frame_probs[start_frame:t].mean() * 127)),
                        confidence=float(frame_probs[start_frame:t].mean()),
                    ))
                start_frame = t
                current_pitch = pitch

        elif not is_voiced and in_note:
            # Close current note
            dur = (t - start_frame) * frame_dur
            if dur >= min_duration:
                notes.append(NoteEvent(
                    start_time=start_frame * frame_dur,
                    end_time=t * frame_dur,
                    pitch=current_pitch,
                    velocity=int(min(127, frame_probs[start_frame:t].mean() * 127)),
                    confidence=float(frame_probs[start_frame:t].mean()),
                ))
            in_note = False

    # Close trailing note
    if in_note:
        dur = (T - start_frame) * frame_dur
        if dur >= min_duration:
            notes.append(NoteEvent(
                start_time=start_frame * frame_dur,
                end_time=T * frame_dur,
                pitch=current_pitch,
                velocity=int(min(127, frame_probs[start_frame:].mean() * 127)),
                confidence=float(frame_probs[start_frame:].mean()),
            ))

    # Filter by MIDI range
    if max_midi is not None:
        notes = [n for n in notes if n.pitch <= max_midi]

    return sorted(notes, key=lambda n: (n.start_time, n.pitch))


def monophonic_decode(
    onset_probs: np.ndarray,
    frame_logits: np.ndarray,
    hop_length: int,
    sr: int,
    midi_offset: int,
    onset_threshold: float = 0.3,
    min_duration: float = 0.05,
) -> List[NoteEvent]:
    """Bass-specific monophonic decoding: softmax frame classes (0=silence, 1..N=pitches).

    Args:
        onset_probs: (T, 1) binary onset probability.
        frame_logits: (T, num_classes) logits where class 0 = silence, 1..N = pitches.
        hop_length, sr: for time conversion.
        midi_offset: MIDI note for class 1.
        onset_threshold: onset detection threshold.
        min_duration: minimum note duration in seconds.

    Returns:
        List of NoteEvent (monophonic -- at most one note per time).
    """
    frame_dur = hop_length / sr
    T = frame_logits.shape[0]

    # Squeeze onset to 1-D
    onset_1d = onset_probs.squeeze()
    frame_classes = frame_logits.argmax(axis=1)  # 0=silence, 1..N=pitches

    # Find onset peaks
    onset_frames = []
    for t in range(T):
        if onset_1d[t] <= onset_threshold:
            continue
        # Local maximum check
        left = onset_1d[t - 1] if t > 0 else 0.0
        right = onset_1d[t + 1] if t < T - 1 else 0.0
        if onset_1d[t] >= left and onset_1d[t] >= right:
            onset_frames.append(t)

    notes: List[NoteEvent] = []

    for onset_t in onset_frames:
        if frame_classes[onset_t] == 0:
            # Onset landed on a silence frame -- skip
            continue

        # Extend forward while frame_class != 0
        end_t = onset_t + 1
        while end_t < T and frame_classes[end_t] != 0:
            end_t += 1

        # Determine pitch via mode of frame classes in the region
        region_classes = frame_classes[onset_t:end_t]
        # Only consider non-zero classes
        active = region_classes[region_classes > 0]
        if len(active) == 0:
            continue
        pitch_class = int(np.bincount(active).argmax())
        midi_pitch = midi_offset + pitch_class - 1

        dur = (end_t - onset_t) * frame_dur
        if dur < min_duration:
            continue

        # Confidence from softmax probabilities at the predicted class
        softmax_probs = _softmax(frame_logits[onset_t:end_t], axis=1)
        conf = float(softmax_probs[np.arange(end_t - onset_t), region_classes].mean())

        notes.append(NoteEvent(
            start_time=onset_t * frame_dur,
            end_time=end_t * frame_dur,
            pitch=midi_pitch,
            velocity=int(min(127, conf * 127)),
            confidence=conf,
        ))

    return sorted(notes, key=lambda n: n.start_time)


# ── IOB2 onset decoding  ────────────────────────────────

_B_IDX = 2  # IOB2: O=0, I=1, B=2


def iob2_to_onset_times(
    logits: np.ndarray,
    fps: float,
    b_threshold: float = 0.6,
    min_separation_ms: float = 50.0,
) -> List[float]:
    """Convert IOB2 logits to onset times in seconds.

    Args:
        logits: (T, 3) raw logits from OnsetResNet.
        fps: frame rate (172.27 for the bass detector).
        b_threshold: minimum softmax(B) probability to fire onset.
        min_separation_ms: minimum ms between consecutive onsets.

    Returns:
        Sorted list of onset times in seconds.
    """
    probs = _softmax(logits)
    b_probs = probs[:, _B_IDX]

    if b_threshold > 0:
        is_b = (b_probs > b_threshold) & (logits.argmax(axis=-1) == _B_IDX)
    else:
        is_b = logits.argmax(axis=-1) == _B_IDX

    onset_frames = np.where(is_b)[0]
    onset_times = onset_frames / fps

    if min_separation_ms > 0 and len(onset_times) > 1:
        min_sep = min_separation_ms / 1000.0
        filtered = [onset_times[0]]
        for t in onset_times[1:]:
            if t - filtered[-1] >= min_sep:
                filtered.append(t)
        onset_times = np.array(filtered)

    return onset_times.tolist() if len(onset_times) > 0 else []


def monophonic_decode_from_onsets(
    onset_times: List[float],
    frame_logits: np.ndarray,
    hop_length: int,
    sr: int,
    midi_offset: int,
    min_duration: float = 0.05,
    audio_duration: float = None,
) -> List[NoteEvent]:
    """Decode notes using onset-to-onset boundaries + frame pitch predictions.

    Each note spans from one onset to the next (or end of audio). Pitch is
    determined by the mode of non-zero frame classes in that region.

    Args:
        onset_times: onset times in seconds (from IOB2 detector).
        frame_logits: (T, 41) logits from pitch model (class 0=silence, 1-40=pitches).
        hop_length, sr: for frame-to-time conversion (256, 22050).
        midi_offset: MIDI note for class 1 (28 = E1).
        min_duration: minimum note duration in seconds.
        audio_duration: total audio duration (for last note offset).

    Returns:
        List of NoteEvent (monophonic).
    """
    frame_dur = hop_length / sr
    T = frame_logits.shape[0]
    frame_classes = frame_logits.argmax(axis=1)  # 0=silence, 1..40=pitches

    if audio_duration is None:
        audio_duration = T * frame_dur

    notes: List[NoteEvent] = []
    sorted_onsets = sorted(onset_times)

    for i, onset_sec in enumerate(sorted_onsets):
        # Note region: this onset to next onset (or end of audio)
        offset_sec = sorted_onsets[i + 1] if i + 1 < len(sorted_onsets) else audio_duration

        if offset_sec - onset_sec < min_duration:
            continue

        onset_frame = int(round(onset_sec / frame_dur))
        end_frame = min(int(round(offset_sec / frame_dur)), T)

        if onset_frame >= T:
            continue

        # Pitch via mode of non-zero classes in region
        region = frame_classes[onset_frame:end_frame]
        active = region[region > 0]
        if len(active) == 0:
            continue
        pitch_class = int(np.bincount(active).argmax())
        midi_pitch = midi_offset + pitch_class - 1

        # Confidence from softmax probs
        softmax_probs = _softmax(frame_logits[onset_frame:end_frame], axis=1)
        conf = float(softmax_probs[np.arange(end_frame - onset_frame), region].mean())

        notes.append(NoteEvent(
            start_time=onset_sec,
            end_time=offset_sec,
            pitch=midi_pitch,
            velocity=int(min(127, conf * 127)),
            confidence=conf,
        ))

    return sorted(notes, key=lambda n: n.start_time)


def drum_onset_to_hits(
    onset_probs: np.ndarray,
    hop_length: int,
    sr: int,
    class_names: Optional[List[str]] = None,
    per_class_thresholds: Optional[Dict[str, float]] = None,
    per_class_nms: Optional[Dict[str, int]] = None,
    per_class_cooldown_ms: Optional[Dict[str, float]] = None,
) -> List[DrumHit]:
    """Per-class peak detection + NMS + decay suppression for drum onsets.

    Args:
        onset_probs: (T, num_classes) onset probabilities.
        hop_length, sr: for time conversion.
        class_names: drum class names. Default: kick/snare/hihat/tom/cymbal.
        per_class_thresholds: detection threshold per class.
        per_class_nms: NMS window (frames) per class.
        per_class_cooldown_ms: minimum ms between consecutive hits of the
            same class.  Acoustic drums have decay tails that cause
            re-triggering — this suppresses hits within the cooldown window.

    Returns:
        List of DrumHit sorted by time.
    """
    if class_names is None:
        class_names = ["kick", "snare", "hihat", "tom", "cymbal"]
    if per_class_thresholds is None:
        per_class_thresholds = {
            "kick": 0.50, "snare": 0.50, "hihat": 0.20,
            "tom": 0.35, "cymbal": 0.55,
        }
    if per_class_nms is None:
        per_class_nms = {
            "kick": 15, "snare": 15, "hihat": 8,
            "tom": 15, "cymbal": 20,
        }
    if per_class_cooldown_ms is None:
        # Acoustic decay suppression:
        # - cymbal/crash: long sustain, suppress re-triggers for 500ms
        # - tom: moderate ring, 200ms
        # - kick/snare: short, 80ms (allow fast doubles)
        # - hihat: very short, 60ms (allow fast 16ths at 150 BPM = 100ms apart)
        per_class_cooldown_ms = {
            "kick": 80, "snare": 80, "hihat": 60,
            "tom": 200, "cymbal": 500,
        }

    frame_dur = hop_length / sr
    n_frames, n_classes = onset_probs.shape
    hits: List[DrumHit] = []

    for drum_idx in range(n_classes):
        drum_name = class_names[drum_idx]
        threshold = per_class_thresholds.get(drum_name, 0.50)
        nms_win = per_class_nms.get(drum_name, 5)
        cooldown_s = per_class_cooldown_ms.get(drum_name, 80) / 1000.0
        probs = onset_probs[:, drum_idx]

        last_hit_time = -999.0  # track last accepted hit for cooldown

        for t in range(n_frames):
            if probs[t] < threshold:
                continue

            # NMS: keep only if this frame is the max in its window
            win_start = max(0, t - nms_win // 2)
            win_end = min(n_frames, t + nms_win // 2 + 1)
            if probs[t] < probs[win_start:win_end].max():
                continue

            hit_time = t * frame_dur

            # Decay suppression: reject if within cooldown of last hit
            if (hit_time - last_hit_time) < cooldown_s:
                continue

            hits.append(DrumHit(
                time=hit_time,
                drum_class=drum_name,
                velocity=int(min(127, probs[t] * 200)),
                confidence=float(probs[t]),
            ))
            last_hit_time = hit_time

    return sorted(hits, key=lambda h: h.time)


def chord_frames_to_segments(
    chord_probs: np.ndarray,
    hop_length: int,
    sr: int,
    vocab: List[str],
    min_duration: float = 0.1,
) -> List[ChordSegment]:
    """Group consecutive same-chord frames into ChordSegments.

    Args:
        chord_probs: (T, num_classes) softmax probabilities.
        hop_length, sr: for time conversion.
        vocab: chord label vocabulary (e.g. ["N", "C:maj", "C:min", ...]).
        min_duration: minimum segment duration in seconds.

    Returns:
        List of ChordSegment (excluding "N" / no-chord segments).
    """
    frame_dur = hop_length / sr
    T = chord_probs.shape[0]
    chord_indices = chord_probs.argmax(axis=1)  # (T,)

    segments: List[ChordSegment] = []
    if T == 0:
        return segments

    # Group consecutive identical chord indices
    seg_start = 0
    current_idx = chord_indices[0]

    for t in range(1, T):
        if chord_indices[t] != current_idx:
            # Close current segment
            _maybe_add_segment(
                segments, seg_start, t, current_idx,
                chord_probs, frame_dur, vocab, min_duration,
            )
            seg_start = t
            current_idx = chord_indices[t]

    # Close last segment
    _maybe_add_segment(
        segments, seg_start, T, current_idx,
        chord_probs, frame_dur, vocab, min_duration,
    )

    return segments


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _maybe_add_segment(
    segments: List[ChordSegment],
    start_frame: int,
    end_frame: int,
    class_idx: int,
    chord_probs: np.ndarray,
    frame_dur: float,
    vocab: List[str],
    min_duration: float,
) -> None:
    """Append a ChordSegment if it passes duration and label filters."""
    label = vocab[class_idx]
    if label == "N":
        return
    dur = (end_frame - start_frame) * frame_dur
    if dur < min_duration:
        return
    conf = float(chord_probs[start_frame:end_frame, class_idx].mean())
    segments.append(ChordSegment(
        start_time=start_frame * frame_dur,
        end_time=end_frame * frame_dur,
        label=label,
        confidence=conf,
    ))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
