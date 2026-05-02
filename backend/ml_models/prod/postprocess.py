"""Quantization, MIDI/MusicXML/PDF export for the transcription pipeline."""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pretty_midi

from .models.base import (
    ChordSegment,
    DrumHit,
    NoteEvent,
    TranscriptionResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Key detection (Krumhansl-Schmuckler algorithm)
# ---------------------------------------------------------------------------

# Krumhansl-Kessler key profiles (from Krumhansl 1990)
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                           2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                           2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# For enharmonic spelling in flat keys
_KEY_NAMES_FLAT = ["C", "D-", "D", "E-", "E", "F", "G-", "G", "A-", "A", "B-", "B"]

# Keys that conventionally use flats (negative fifths on the circle of fifths)
_FLAT_KEYS = {"F", "B-", "E-", "A-", "D-", "G-",
              "d", "g", "c", "f", "b-", "e-"}


def detect_key_from_midi_pitches(
    midi_pitches: List[int],
    durations: Optional[List[float]] = None,
) -> Optional[Tuple[str, str]]:
    """Detect musical key from MIDI pitch numbers using Krumhansl-Schmuckler.

    Args:
        midi_pitches: list of MIDI pitch numbers (0-127).
        durations: optional list of note durations (seconds) for weighting.
            If provided, must have the same length as *midi_pitches*.

    Returns:
        (tonic_name, mode) e.g. ("G", "major") or ("A", "minor"),
        or None if there are too few notes.
    """
    if len(midi_pitches) < 4:
        return None

    # Build pitch-class histogram (optionally weighted by duration)
    histogram = np.zeros(12, dtype=np.float64)
    if durations and len(durations) == len(midi_pitches):
        for p, d in zip(midi_pitches, durations):
            histogram[p % 12] += d
    else:
        for p in midi_pitches:
            histogram[p % 12] += 1.0

    if histogram.sum() < 1e-9:
        return None

    # Correlate histogram against all 24 keys (12 major + 12 minor)
    best_corr = -2.0
    best_root = 0
    best_mode = "major"

    for root in range(12):
        rotated = np.roll(histogram, -root)
        for profile, mode in [(_MAJOR_PROFILE, "major"), (_MINOR_PROFILE, "minor")]:
            corr = np.corrcoef(rotated, profile)[0, 1]
            if corr > best_corr:
                best_corr = corr
                best_root = root
                best_mode = mode

    # Use flat spelling for conventional flat keys
    tonic = _KEY_NAMES[best_root]
    # Check if this key conventionally uses flats
    test_key = tonic if best_mode == "major" else tonic.lower()
    if test_key in _FLAT_KEYS or _KEY_NAMES_FLAT[best_root] in _FLAT_KEYS:
        tonic = _KEY_NAMES_FLAT[best_root]

    logger.info("Key detection: %s %s (corr=%.3f, %d notes)",
                tonic, best_mode, best_corr, len(midi_pitches))
    return (tonic, best_mode)


def detect_key_from_chords(
    chords: List["ChordSegment"],
) -> Optional[Tuple[str, str]]:
    """Detect key from chord labels using duration-weighted root pitch classes.

    More reliable than per-stem Krumhansl-Schmuckler because chord labels
    directly encode root + quality information.
    """
    if not chords:
        return None

    # Weight each chord root by its duration
    histogram = np.zeros(12, dtype=np.float64)
    for seg in chords:
        label = seg.label.strip()
        if not label or label.upper() == "N":
            continue
        root_str = label.split(":")[0] if ":" in label else label
        pc = _NOTE_TO_PC.get(root_str.strip())
        if pc is None:
            continue
        dur = max(seg.end_time - seg.start_time, 0.05)
        histogram[pc] += dur

    if histogram.sum() < 1e-9:
        return None

    return detect_key_from_midi_pitches(
        [pc for pc in range(12) for _ in range(int(histogram[pc] * 100))],
        None,
    )


def _insert_key_signature(part, midi_pitches=None, durations=None, key_override=None):
    """Insert a key signature into a Part at offset 0.

    If key_override is provided as (tonic, mode), use it directly.
    Otherwise detect from midi_pitches.
    """
    from music21 import key as m21key

    if key_override:
        tonic, mode = key_override
    else:
        result = detect_key_from_midi_pitches(midi_pitches or [], durations)
        if result is None:
            return
        tonic, mode = result

    ks = m21key.Key(tonic, mode)
    part.insert(0, ks)
    logger.info("Inserted key signature: %s %s", tonic, mode)


# ---------------------------------------------------------------------------
# Tempo & beat detection
# ---------------------------------------------------------------------------

def detect_tempo_and_beats(audio_path: str) -> Dict:
    """Detect tempo and beat grid from audio using librosa."""
    import librosa

    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
    logger.info("Detected tempo: %.1f BPM, %d beats", tempo, len(beats))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    pulse = librosa.beat.plp(onset_envelope=onset_env, sr=sr)

    beats_samples = librosa.time_to_samples(beats, sr=sr)
    # Clip to valid range for pulse array
    beats_samples = np.clip(beats_samples, 0, len(pulse) - 1)

    downbeat_indices = np.arange(0, len(beats), 4)
    downbeats = beats[downbeat_indices]

    return {
        'tempo': float(np.atleast_1d(tempo)[0]),
        'beats': beats,
        'downbeats': downbeats,
        'time_signature': (4, 4),
        'sr': sr,
        'audio': y,
    }


# ---------------------------------------------------------------------------
# Drum class -> GM MIDI pitch mapping (5-class production model)
# ---------------------------------------------------------------------------
DRUM_GM_MAP: Dict[str, int] = {
    "kick": 36,
    "snare": 38,
    "hihat": 42,
    "tom": 45,
    "cymbal": 49,
}

# music21 instrument name → percussion staff display position and notehead
_DRUM_DISPLAY_BY_NAME: Dict[str, Tuple[str, int, str]] = {
    "Bass Drum":      ("F", 4, "normal"),   # kick  → bottom space
    "Snare Drum":     ("C", 5, "normal"),   # snare → 3rd line
    "Hi-Hat Cymbal":  ("G", 5, "x"),        # hihat → top, x notehead
    "Low-Mid Tom":    ("A", 4, "normal"),   # tom   → 2nd space
    "Low Tom":        ("A", 4, "normal"),   # tom variant
    "Tom-Tom":        ("A", 4, "normal"),   # tom variant
    "High Tom":       ("E", 5, "normal"),   # high tom → 4th space
    "Crash Cymbals":  ("A", 5, "x"),        # cymbal → above staff, x notehead
    "Ride Cymbal":    ("F", 5, "x"),        # ride → above 3rd line, x notehead
}


def _build_drum_part(hits: List[DrumHit], bpm: float, song_title: str = None):
    """Build a music21 drum Part directly from DrumHit objects.

    Two rendering rules for standard drum notation:
      1. Simultaneous hits in the same stem-direction group are combined into
         a ``PercussionChord`` (emits ``<chord/>`` in MusicXML) — without this
         a kick + crash on beat 1 collapses to a single notehead.
      2. Hihat/cymbal (up-stem, x notehead) and kick/snare/tom (down-stem)
         are inserted at the same offsets; ``Measure.makeVoices`` splits them
         into two voices so the score shows parallel cymbal / drum lines.
    """
    from music21 import (
        clef, duration, instrument, meter, note, percussion, stream, tempo,
    )

    _CLASS_TO_DISPLAY_NAME: Dict[str, str] = {
        "kick": "Bass Drum",
        "snare": "Snare Drum",
        "hihat": "Hi-Hat Cymbal",
        "tom": "Tom-Tom",
        "cymbal": "Crash Cymbals",
    }
    UP_CLASSES = {"hihat", "cymbal"}
    DOWN_CLASSES = {"kick", "snare", "tom"}

    part = stream.Part()
    part.partName = "Drums"
    part.partAbbreviation = ""
    perc = instrument.Percussion()
    perc.partAbbreviation = ""
    perc.instrumentAbbreviation = ""
    part.insert(0, perc)
    part.insert(0, clef.PercussionClef())
    part.insert(0, meter.TimeSignature("4/4"))
    part.insert(0, tempo.MetronomeMark(number=int(round(bpm))))

    if not hits:
        return part

    sorted_hits = sorted(hits, key=lambda h: h.time)
    sec_per_beat = 60.0 / bpm
    # 5ms is tighter than a 32nd at any plausible tempo (32nd @ 300 BPM = 25ms)
    GROUP_EPS_SEC = 0.005

    # Collapse hits that share (near-)identical onset times into one group
    groups: List[Tuple[float, List[DrumHit]]] = []
    for h in sorted_hits:
        if groups and abs(h.time - groups[-1][0]) <= GROUP_EPS_SEC:
            groups[-1][1].append(h)
        else:
            groups.append((h.time, [h]))

    def _make_unpitched(hit: DrumHit, stem_dir: str):
        step, octave, head = _DRUM_DISPLAY_BY_NAME.get(
            _CLASS_TO_DISPLAY_NAME.get(hit.drum_class, ""),
            ("C", 5, "normal"),
        )
        u = note.Unpitched()
        u.displayStep = step
        u.displayOctave = octave
        if head == "x":
            u.notehead = "x"
        u.stemDirection = stem_dir
        u.volume.velocity = hit.velocity
        return u

    # Power-of-2 durations only — no dotted values. Mixing dotted (0.375,
    # 0.75, 1.5) with straight (0.25, 0.5, 1.0) fragments the beam groups
    # music21 produces, so drum lines render as isolated flagged notes
    # instead of the beamed groups of 4 that readers expect. Staying on
    # clean 16th/8th/quarter values lets makeBeams emit the same
    # groups-of-4 pattern used on bass/vocal staves.
    _NOTE_VALUES = (4.0, 2.0, 1.0, 0.5, 0.25, 0.125)

    def _quantize_duration(gap_beats: float) -> float:
        """Pick the largest power-of-2 note value that fits within gap_beats.

        Using ``gap * 0.9`` tolerance so hits that are a hair early/late still
        snap up to the intended 8th/quarter rather than dropping to 16th.
        """
        target = max(gap_beats, 0.125)
        for v in _NOTE_VALUES:
            if target >= v * 0.9:
                return v
        return 0.125  # 32nd floor

    # Build per-voice event sequences so we can pick durations from same-voice gaps
    up_events: List[Tuple[float, List[DrumHit]]] = []
    down_events: List[Tuple[float, List[DrumHit]]] = []
    for group_time, group_hits in groups:
        up_h = [h for h in group_hits if h.drum_class in UP_CLASSES]
        dn_h = [h for h in group_hits if h.drum_class in DOWN_CLASSES]
        if up_h:
            up_events.append((group_time, up_h))
        if dn_h:
            down_events.append((group_time, dn_h))

    bar_sec = 4.0 * sec_per_beat

    def _snap_first_in_bar(events):
        """Demo fudge: nudge each bar's first hit to its downbeat so the
        rendered drum bar never starts with a leading 16th/8th rest."""
        if not events:
            return events
        seen: set = set()
        out = []
        for t, hits in events:
            bar_idx = int((t + 1e-9) // bar_sec)
            if bar_idx not in seen:
                seen.add(bar_idx)
                bar_start = bar_idx * bar_sec
                if t > bar_start + 1e-6:
                    t = bar_start
            out.append((t, hits))
        return out

    up_events = _snap_first_in_bar(up_events)
    down_events = _snap_first_in_bar(down_events)

    def _snap16(val: float) -> float:
        """Snap a quarter-length to the 1/16 grid. Removes float drift that
        accumulates across many hits and produces inexpressible residuals
        after makeMeasures / makeVoices."""
        return round(val * 4) / 4

    def _insert_voice(events: List[Tuple[float, List[DrumHit]]], stem_dir: str):
        for i, (t_sec, hit_list) in enumerate(events):
            offset_beats = _snap16(t_sec / sec_per_beat)
            # Gap-based duration for every class: each note's duration
            # extends to the next hit in the same voice, so consecutive hits
            # leave no intervening rest. _beam_through_rests still handles
            # any remaining rests within a beat, so beaming survives.
            if i + 1 < len(events):
                next_off = _snap16(events[i + 1][0] / sec_per_beat)
                gap_beats = max(0.25, next_off - offset_beats)
            else:
                gap_beats = 1.0  # trailing: default to a quarter
            dur_beats = min(_quantize_duration(gap_beats), 1.0)

            # Clamp so the note can't overflow its bar — an overflowing
            # note leaves the rest of the bar uncountable, which is how
            # bars end up summing to 3.5 / 3.75 instead of 4.
            bar_end = (int(offset_beats // 4.0) + 1) * 4.0
            if offset_beats + dur_beats > bar_end - 1e-6:
                dur_beats = max(0.125, _quantize_duration(bar_end - offset_beats))

            unpitcheds = [_make_unpitched(h, stem_dir) for h in hit_list]
            if len(unpitcheds) == 1:
                elt = unpitcheds[0]
            else:
                elt = percussion.PercussionChord(unpitcheds)
                elt.stemDirection = stem_dir
            elt.duration = duration.Duration(dur_beats)
            part.insert(offset_beats, elt)

    _insert_voice(up_events, "up")
    _insert_voice(down_events, "down")

    from music21 import beam as m21beam

    _BEAM_LEVELS = {0.5: 1, 0.25: 2, 0.125: 3}  # 8th=1 beam, 16th=2, 32nd=3

    def _beam_through_rests(measure, beat_size_ql: float = 1.0):
        """Manually set beam markers on note/chord elements within each beat,
        ignoring intervening rests.

        music21's default ``makeBeams`` breaks beam groups at rests, so a
        drum bar with hihats at positions 0.0, 0.5, 0.75 (but gap at 0.25)
        becomes three individually-flagged 16ths instead of a 4-note beam
        group with a rest in the middle. This pass walks each beat, collects
        beamable notes regardless of rests between them, and writes the
        start/continue/stop markers directly onto ``note.beams``.
        """
        import math
        from music21 import note as m21note, percussion as m21percussion
        measure_ql = measure.duration.quarterLength
        n_beats = max(1, int(round(measure_ql / beat_size_ql)))
        for voice in list(measure.voices) + [measure]:
            for b in range(n_beats):
                beat_start = b * beat_size_ql
                beat_end = beat_start + beat_size_ql
                beamables = []
                for el in voice.notesAndRests:
                    if isinstance(el, m21note.Rest):
                        continue
                    if not isinstance(el, (m21note.Note, m21note.Unpitched,
                                            m21percussion.PercussionChord)):
                        continue
                    ql = float(el.duration.quarterLength)
                    if ql not in _BEAM_LEVELS:
                        continue
                    if el.offset + 1e-6 < beat_start or el.offset + 1e-6 >= beat_end:
                        continue
                    beamables.append(el)
                if len(beamables) < 2:
                    continue
                for i, el in enumerate(beamables):
                    levels = _BEAM_LEVELS[float(el.duration.quarterLength)]
                    if i == 0:
                        btype = "start"
                    elif i == len(beamables) - 1:
                        btype = "stop"
                    else:
                        btype = "continue"
                    beams = m21beam.Beams()
                    for lvl in range(1, levels + 1):
                        beams.append(btype, number=lvl)
                    el.beams = beams

    part.makeMeasures(inPlace=True)
    # Order matters: beaming must happen BEFORE makeVoices. Once notes are
    # wrapped in Voice objects, Voice.makeBeams fails with
    # "cannot process a stream that is neither a Measure nor has no Measures",
    # and Part.makeBeams silently skips voice-wrapped content. We also use
    # our own _beam_through_rests pass — music21's default breaks beam
    # groups at rests, which fragments dense drum lines.
    for m in part.getElementsByClass(stream.Measure):
        try:
            m.makeBeams(inPlace=True)
        except Exception:
            pass
        try:
            m.makeVoices(inPlace=True, fillGaps=True)
        except Exception:
            pass
        try:
            _beam_through_rests(m)
        except Exception:
            pass
        # makeVoices(fillGaps=True) can create rests with inexpressible
        # durations (float drift → Fraction(2333, 1000)) or with multi-dot
        # durations (1.75, 3.5, 3.75, 0.875, ...) that render as visually
        # noisy doubly/triply-dotted rests. Split any such rest into a
        # sequence of 0- or 1-dot rests from _RENDER_SNAP_QL.
        _STANDARD_SET = {v for v in _RENDER_SNAP_QL}
        for v in list(m.voices):
            for r in list(v.getElementsByClass(note.Rest)):
                ql = float(r.duration.quarterLength)
                has_inexpr = r.duration.type == "inexpressible" or any(
                    c.type == "inexpressible" for c in r.duration.components
                )
                not_standard = not any(abs(ql - s) < 1e-6 for s in _STANDARD_SET)
                if not (has_inexpr or not_standard):
                    continue
                start_off = r.offset
                v.remove(r)
                for frag in _split_into_standard_durations(ql):
                    nr = note.Rest()
                    nr.duration = duration.Duration(frag)
                    v.insert(start_off, nr)
                    start_off += frag

    _enforce_full_bars(part)
    return part

# ---------------------------------------------------------------------------
# Note name -> pitch class (semitones above C)
# ---------------------------------------------------------------------------
_NOTE_TO_PC: Dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

# Chord quality -> intervals (semitones above root)
_CHORD_INTERVALS: Dict[str, List[int]] = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "minmaj7": [0, 3, 7, 11],
    "dim7": [0, 3, 6, 9],
    "hdim7": [0, 3, 6, 10],
    "min6": [0, 3, 7, 9],
    "maj6": [0, 4, 7, 9],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
}

# MIDI programs for melodic instruments
_PROGRAMS: Dict[str, int] = {
    "vocal": 0,    # Acoustic Grand Piano (placeholder)
    "bass": 33,    # Electric Bass (finger)
    "chords": 25,  # Acoustic Guitar (nylon)
}


# ===================================================================
# BPM Detection
# ===================================================================

def detect_bpm(audio: np.ndarray, sr: int = 22050) -> float:
    """Estimate BPM from audio using librosa beat tracking.

    Uses ``librosa.beat.beat_track`` and clamps the result to [60, 200].
    Returns 120.0 as a safe default if detection fails.
    """
    try:
        import librosa

        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr, units="time")
        # librosa >= 0.10 may return an ndarray; extract scalar
        if hasattr(tempo, "__len__"):
            tempo = float(tempo[0]) if len(tempo) > 0 else 120.0
        else:
            tempo = float(tempo)

        # Clamp to musically reasonable range and round to whole number
        tempo = round(max(60.0, min(200.0, tempo)))
        return float(tempo)
    except Exception as exc:
        logger.warning("BPM detection failed (%s), defaulting to 120", exc)
        return 120.0


# ===================================================================
# Note Quantization
# ===================================================================

def quantize_notes(
    notes: List[NoteEvent],
    bpm: float,
    grid: str = "16th",
) -> List[NoteEvent]:
    """Snap note onsets/offsets to the nearest musical grid position.

    Supported *grid* values: ``'4th'``, ``'8th'``, ``'16th'``, ``'32nd'``.

    Returns a **new** list of :class:`NoteEvent` instances (originals are not
    mutated).
    """
    beat = 60.0 / bpm
    grid_sizes = {
        "4th": beat,
        "8th": beat / 2,
        "12th": beat / 3,      # triplet 8ths
        "16th": beat / 4,
        "24th": beat / 6,      # triplet 16ths
        "32nd": beat / 8,
    }
    gs = grid_sizes.get(grid)
    if gs is None:
        raise ValueError(f"Unknown grid '{grid}', choose from {list(grid_sizes)}")

    quantized: List[NoteEvent] = []
    for n in notes:
        q_onset = round(n.start_time / gs) * gs
        raw_dur = n.end_time - n.start_time
        q_dur = max(round(raw_dur / gs) * gs, gs)  # minimum 1 grid unit
        quantized.append(
            NoteEvent(
                start_time=q_onset,
                end_time=q_onset + q_dur,
                pitch=n.pitch,
                velocity=n.velocity,
                confidence=n.confidence,
            )
        )
    return quantized


def enforce_monophonic(
    notes: List[NoteEvent],
    merge_gap: float = 0.05,
) -> List[NoteEvent]:
    """Enforce monophonic constraint: no overlapping notes.

    1. Sort by onset time.
    2. If a note overlaps with the next, truncate its offset to the next onset.
    3. Merge consecutive notes of the same pitch separated by < merge_gap seconds.
    4. Remove zero-duration notes.

    Returns a new list of NoteEvent instances.
    """
    if not notes:
        return []

    sorted_notes = sorted(notes, key=lambda n: n.start_time)
    result: List[NoteEvent] = []

    for n in sorted_notes:
        if result and result[-1].end_time > n.start_time:
            # Truncate previous note to start of current
            prev = result[-1]
            result[-1] = NoteEvent(
                start_time=prev.start_time,
                end_time=n.start_time,
                pitch=prev.pitch,
                velocity=prev.velocity,
                confidence=prev.confidence,
            )

        # Merge with previous if same pitch and small gap
        if (result
                and result[-1].pitch == n.pitch
                and n.start_time - result[-1].end_time < merge_gap):
            prev = result[-1]
            result[-1] = NoteEvent(
                start_time=prev.start_time,
                end_time=n.end_time,
                pitch=n.pitch,
                velocity=max(prev.velocity, n.velocity),
                confidence=max(prev.confidence, n.confidence),
            )
        else:
            result.append(n)

    # Remove zero/negative duration
    return [n for n in result if n.end_time > n.start_time]


_RENDER_SNAP_QL: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
# Largest-first ordering so a greedy decomposition can consume big values first.
_RENDER_SNAP_QL_DESC: Tuple[float, ...] = tuple(sorted(_RENDER_SNAP_QL, reverse=True))


def _snap_ql_down(value: float) -> float:
    """Snap a quarter-length to the largest expressible duration <= value."""
    fit = [v for v in _RENDER_SNAP_QL if v <= value + 1e-6]
    return fit[-1] if fit else _RENDER_SNAP_QL[0]


def _split_into_standard_durations(total_ql: float) -> List[float]:
    """Greedily decompose a bar-confined duration into standard note values.

    Avoids multi-dotted artefacts: e.g. 2.75 -> [2.0, 0.75] (half + dotted 8th),
    not a single 2.75-QL note that music21 would render as a doubly-dotted half.
    """
    result: List[float] = []
    remaining = total_ql
    for v in _RENDER_SNAP_QL_DESC:
        while remaining >= v - 1e-6:
            result.append(v)
            remaining -= v
    return result


def _expand_note_across_bars(
    offset_ql: float,
    duration_ql: float,
    bar_length_ql: float = 4.0,
) -> List[Tuple[float, float, Optional[str]]]:
    """Expand a single (offset, duration) into a sequence of tied fragments.

    Every fragment fits within a single bar and is an expressible standard
    duration. Fragments are annotated with ``tie_state``:
      - ``None`` — single fragment, no tie
      - ``"start"`` — first of a tied group
      - ``"continue"`` — interior of a tied group
      - ``"stop"`` — last of a tied group

    Multi-bar durations are split at bar lines so a "whole tied to whole"
    held note renders correctly rather than collapsing to a multi-dotted
    irregular note.
    """
    fragments: List[Tuple[float, float]] = []
    cur_off = offset_ql
    remaining = duration_ql
    while remaining > 1e-6:
        bar_end = (int(cur_off // bar_length_ql) + 1) * bar_length_ql
        in_bar = min(remaining, bar_end - cur_off)
        for dur in _split_into_standard_durations(in_bar):
            fragments.append((cur_off, dur))
            cur_off += dur
        remaining -= in_bar

    total = len(fragments)
    result: List[Tuple[float, float, Optional[str]]] = []
    for i, (off, dur) in enumerate(fragments):
        if total == 1:
            tie = None
        elif i == 0:
            tie = "start"
        elif i == total - 1:
            tie = "stop"
        else:
            tie = "continue"
        result.append((off, dur, tie))
    return result


def _enforce_full_bars(part, ts_ql: float = 4.0):
    """Pad every measure in *part* with rests so it spans exactly *ts_ql* beats.

    music21's ``makeMeasures`` honors raw note offsets, so a bar whose last
    note ends before the bar line (or that has internal offset gaps between
    notes) is rendered short by LilyPond. This walks every measure, and
    every voice within each measure, and inserts standard-duration rests
    to fill internal gaps and the trailing gap up to *ts_ql*.
    """
    from music21 import duration as m21dur, note as m21note, stream as m21stream

    for m in part.getElementsByClass(m21stream.Measure):
        voices = list(m.voices)
        targets = voices if voices else [m]
        for tgt in targets:
            elements = sorted(
                ((float(el.offset), float(el.duration.quarterLength))
                 for el in tgt.notesAndRests),
                key=lambda x: x[0],
            )
            additions: List[Tuple[float, float]] = []
            cursor = 0.0
            for off, dur in elements:
                if off > cursor + 1e-6:
                    additions.append((cursor, off - cursor))
                cursor = max(cursor, off + dur)
            if cursor < ts_ql - 1e-6:
                additions.append((cursor, ts_ql - cursor))
            for off, gap in additions:
                cur_off = off
                for d in _split_into_standard_durations(gap):
                    r = m21note.Rest()
                    r.duration = m21dur.Duration(d)
                    tgt.insert(cur_off, r)
                    cur_off += d


def sanitize_monophonic_for_render(
    raw_notes: List[Tuple[float, float, int, int]],
    sec_per_beat: float,
) -> List[Tuple[float, float, int, int, Optional[str]]]:
    """Prepare raw (start_s, end_s, pitch, velocity) notes for clean
    monophonic score rendering.

    Snapping each onset to a 1/16 grid and each duration to the *nearest*
    expressible value produces two failure modes on monophonic stems
    (vocals, bass):

    * Two onsets within ~125 ms snap to the same 1/16 cell and both get
      inserted at that offset. ``part.insert`` stacks them, and the PDF
      shows implausible simultaneous noteheads on a single voice.
    * A duration that crosses a bar line gets split by ``makeMeasures``
      into irregular residuals (e.g. 3.75 QL), which music21 renders as
      triply-dotted notes rather than clean tied standard values.

    Returns a list of ``(offset_ql, duration_ql, pitch, velocity,
    tie_state)`` tuples where every onset lives on its own 1/16 cell, every
    duration is an expressible standard value that fits inside a single
    bar, and multi-bar held notes are represented as tied sequences.
    """
    if not raw_notes:
        return []

    # Snap every onset to the 1/16 grid first so the collision-resolution
    # step operates on the actual rendered cells rather than raw onsets.
    snapped = [
        (round(start / sec_per_beat * 4) / 4,
         max(0.05, end - start) / sec_per_beat,
         pitch, vel)
        for start, end, pitch, vel in raw_notes
    ]
    # Sort by cell; ties broken by louder then higher pitch so any
    # (offset, pitch) duplicate keeps the prominent one.
    snapped.sort(key=lambda n: (n[0], -n[3], -n[2]))

    # Keep every note — any dedup here was losing real data. Two notes
    # sharing the same 1/16 cell (even same pitch) render as overlapping
    # noteheads in music21; that's visually odd but strictly better than
    # silently dropping a note the transcriber actually detected.
    cells: List[List[float]] = [list(n) for n in snapped]

    # Clip each duration to the next STRICTLY-LATER onset, then expand
    # across bars with ties. "Strictly later" means two notes sharing the
    # same cell don't compute gap=0 for each other (which would drop both).
    # Any note shorter than a 1/16 is still rendered as a 16th — dropping
    # them was losing fast-passage notes from the transcriber.
    result: List[Tuple[float, float, int, int, Optional[str]]] = []
    for i, (off_ql, raw_dur_ql, pitch, vel) in enumerate(cells):
        next_off = None
        for j in range(i + 1, len(cells)):
            if cells[j][0] > off_ql + 1e-6:
                next_off = cells[j][0]
                break
        gap = next_off - off_ql if next_off is not None else raw_dur_ql
        usable = max(0.25, min(raw_dur_ql, gap))
        for frag_off, frag_dur, tie in _expand_note_across_bars(off_ql, usable):
            result.append((frag_off, frag_dur, pitch, vel, tie))
    return result


def refine_bass_pitches(
    notes: List[NoteEvent],
    audio_path: str,
    sr: int = 22050,
    midi_low: int = 28,
    midi_high: int = 67,
) -> List[NoteEvent]:
    """Correct octave errors using CQT energy comparison against the bass stem.

    For each note, compute CQT magnitude over the note's time span and compare
    energy at the predicted pitch bin vs ±12 semitones.  CQT gives good
    low-frequency resolution (unlike FFT), making it reliable for bass.
    """
    import librosa

    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
    except Exception as e:
        logger.warning("refine_bass_pitches: could not load audio: %s", e)
        return notes

    # Compute CQT over full audio once (bins cover MIDI 16-79 = 64 bins)
    # Extra octave on each side so ±12 candidates are always in range
    cqt_midi_low = max(12, midi_low - 12)
    n_bins = (midi_high + 12) - cqt_midi_low + 1
    fmin = 440.0 * (2.0 ** ((cqt_midi_low - 69) / 12.0))
    hop = 512

    try:
        C = np.abs(librosa.cqt(
            y=y, sr=sr, hop_length=hop,
            fmin=fmin, n_bins=n_bins, bins_per_octave=12,
        ))  # shape: (n_bins, T)
    except Exception as e:
        logger.warning("refine_bass_pitches: CQT failed: %s", e)
        return notes

    fps = sr / hop
    refined: List[NoteEvent] = []

    for n in notes:
        # Time range in CQT frames
        t_start = int(n.start_time * fps)
        t_end = max(t_start + 1, int(n.end_time * fps))
        t_end = min(t_end, C.shape[1])

        if t_start >= C.shape[1]:
            refined.append(n)
            continue

        best_pitch = n.pitch
        best_energy = -1.0

        for candidate in [n.pitch, n.pitch - 12, n.pitch + 12]:
            if candidate < midi_low or candidate > midi_high:
                continue
            cqt_bin = candidate - cqt_midi_low
            if cqt_bin < 0 or cqt_bin >= C.shape[0]:
                continue

            # Mean CQT energy at this pitch over the note duration
            energy = float(C[cqt_bin, t_start:t_end].mean())

            if energy > best_energy:
                best_energy = energy
                best_pitch = candidate

        refined.append(NoteEvent(
            start_time=n.start_time,
            end_time=n.end_time,
            pitch=best_pitch,
            velocity=n.velocity,
            confidence=n.confidence,
        ))

    n_changed = sum(1 for o, r in zip(notes, refined) if o.pitch != r.pitch)
    logger.info("  refine_bass_pitches: corrected %d/%d notes (CQT)", n_changed, len(notes))
    return refined


def quantize_drum_hits(
    hits: List[DrumHit],
    bpm: float,
    grid: str = "16th",
) -> List[DrumHit]:
    """Snap drum hits to the nearest grid position and merge duplicates.

    Hits of the same class that land on the same grid position are merged
    (keep the one with highest velocity). This cleans up timing jitter and
    removes near-duplicate detections.
    """
    if not hits:
        return hits

    beat = 60.0 / bpm
    grid_sizes = {
        "4th": beat, "8th": beat / 2, "12th": beat / 3,
        "16th": beat / 4, "24th": beat / 6, "32nd": beat / 8,
    }
    gs = grid_sizes.get(grid)
    if gs is None:
        raise ValueError(f"Unknown grid '{grid}', choose from {list(grid_sizes)}")

    # Snap each hit to grid
    snapped: List[DrumHit] = []
    for h in hits:
        q_time = round(h.time / gs) * gs
        snapped.append(DrumHit(
            time=q_time,
            drum_class=h.drum_class,
            velocity=h.velocity,
            confidence=h.confidence,
        ))

    # Merge duplicates: same class + same grid position → keep strongest
    seen: Dict[tuple, DrumHit] = {}
    for h in snapped:
        key = (h.drum_class, round(h.time / gs))
        if key not in seen or h.velocity > seen[key].velocity:
            seen[key] = h

    return sorted(seen.values(), key=lambda h: h.time)


# ===================================================================
# Chord -> MIDI helpers
# ===================================================================

def chord_to_midi_notes(segment: ChordSegment) -> List[Tuple[int, float, float]]:
    """Convert a :class:`ChordSegment` to ``(pitch, start, end)`` tuples.

    Parses labels such as ``"C:maj"``, ``"A:min"``, ``"D:7"``, ``"N"``
    (no-chord).  Roots are placed in octave 4 (MIDI 60-71).
    """
    label = segment.label.strip()
    if not label or label.upper() == "N":
        return []

    # Split "Root:Quality" – default to major if no quality given
    if ":" in label:
        root_str, quality = label.split(":", 1)
    else:
        root_str = label
        quality = "maj"

    root_str = root_str.strip()
    quality = quality.strip()

    pc = _NOTE_TO_PC.get(root_str)
    if pc is None:
        logger.warning("Unknown root note '%s' in chord label '%s'", root_str, label)
        return []

    intervals = _CHORD_INTERVALS.get(quality, _CHORD_INTERVALS["maj"])
    root_midi = 60 + pc  # octave 4

    return [
        (root_midi + iv, segment.start_time, segment.end_time)
        for iv in intervals
    ]


def _build_chord_score(
    chords: List[ChordSegment],
    bpm: float,
    song_title: str = None,
    key_override: Optional[Tuple[str, str]] = None,
):
    """Build a music21 Score with chord symbols + piano grand staff voicing.

    Chord symbols (Bb, Gm, C7) appear above the treble staff.
    Piano voicing: RH (treble) + LH (bass) on a grand staff.
    """
    from music21 import (
        chord as m21chord, clef, duration, harmony, instrument,
        metadata, meter, note, stream, tempo, tie as m21tie,
    )

    rh_part = stream.Part()
    rh_part.partName = "Piano"
    rh_part.partAbbreviation = ""
    rh_piano = instrument.Piano()
    rh_piano.partAbbreviation = ""
    rh_piano.instrumentAbbreviation = ""
    rh_part.insert(0, rh_piano)
    rh_part.insert(0, clef.TrebleClef())
    rh_part.insert(0, meter.TimeSignature("4/4"))
    rh_part.insert(0, tempo.MetronomeMark(number=int(round(bpm))))

    lh_part = stream.Part()
    lh_part.partName = "Piano"
    lh_part.partAbbreviation = ""
    lh_piano = instrument.Piano()
    lh_piano.partAbbreviation = ""
    lh_piano.instrumentAbbreviation = ""
    lh_part.insert(0, lh_piano)
    lh_part.insert(0, clef.BassClef())
    lh_part.insert(0, meter.TimeSignature("4/4"))

    # Insert key signature on BOTH hands
    if key_override:
        _insert_key_signature(rh_part, key_override=key_override)
        _insert_key_signature(lh_part, key_override=key_override)
    else:
        all_pitches = []
        all_durs = []
        for seg in chords:
            lh_notes, rh_notes = chord_to_piano_voicing(seg)
            for midi_p, _, _ in lh_notes + rh_notes:
                all_pitches.append(midi_p)
                all_durs.append(max(seg.end_time - seg.start_time, 0.05))
        _insert_key_signature(rh_part, all_pitches, all_durs)
        _insert_key_signature(lh_part, all_pitches, all_durs)

    beat_dur = 60.0 / bpm  # seconds per beat

    for seg in chords:
        offset_beats = round(seg.start_time / beat_dur * 4) / 4  # snap to 16th
        dur_beats = max(0.25, (seg.end_time - seg.start_time) / beat_dur)

        # Expand across bars with ties so multi-bar chords don't leave empty
        # measures. Each fragment fits within a single bar as a standard
        # (0- or 1-dot) duration; consecutive fragments carry tie_state so
        # a chord held for 2+ bars renders as tied whole-notes instead of
        # collapsing to one bar + silence.
        fragments = _expand_note_across_bars(offset_beats, dur_beats)

        label = seg.label.strip()
        if not label or label.upper() == "N":
            for frag_off, frag_dur, _ in fragments:
                d = duration.Duration(quarterLength=frag_dur)
                rh_part.insert(frag_off, note.Rest(duration=d))
                lh_part.insert(frag_off, note.Rest(duration=d))
            continue

        # Chord symbol above staff — insert once at the start only
        if ":" in label:
            root_str, quality = label.split(":", 1)
        else:
            root_str, quality = label, "maj"

        # Convert to music21 chord symbol (use root + kind API, not string)
        # music21 uses '-' for flat: Bb → B-, Eb → E-
        m21_root = root_str.replace('b', '-').replace('♭', '-')
        kind_map = {
            "maj": "major", "min": "minor", "7": "dominant-seventh",
            "maj7": "major-seventh", "min7": "minor-seventh",
            "minmaj7": "major-minor", "min6": "minor-sixth",
            "maj6": "major-sixth", "dim": "diminished", "aug": "augmented",
            "dim7": "diminished-seventh", "hdim7": "half-diminished-seventh",
            "sus2": "suspended-second", "sus4": "suspended-fourth",
        }
        m21_kind = kind_map.get(quality, "major")
        try:
            cs = harmony.ChordSymbol(root=m21_root, kind=m21_kind)
            # Use the first fragment's duration — ChordSymbol only marks the
            # label position; longer durations can confuse measure alignment.
            cs.duration = duration.Duration(quarterLength=fragments[0][1])
            rh_part.insert(offset_beats, cs)
        except Exception:
            pass  # skip invalid chord symbols

        # Piano voicing — emit tied chord fragments across each bar span
        lh_notes, rh_notes = chord_to_piano_voicing(seg)

        for frag_off, frag_dur, tie_state in fragments:
            d = duration.Duration(quarterLength=frag_dur)
            if rh_notes:
                ch = m21chord.Chord([p for p, _, _ in rh_notes], duration=d)
                if tie_state is not None:
                    ch.tie = m21tie.Tie(tie_state)
                rh_part.insert(frag_off, ch)
            else:
                rh_part.insert(frag_off, note.Rest(duration=d))
            if lh_notes:
                ch = m21chord.Chord([p for p, _, _ in lh_notes], duration=d)
                if tie_state is not None:
                    ch.tie = m21tie.Tie(tie_state)
                lh_part.insert(frag_off, ch)
            else:
                lh_part.insert(frag_off, note.Rest(duration=d))

    # Quantize into proper measures and beam note groups
    rh_part.makeMeasures(inPlace=True)
    lh_part.makeMeasures(inPlace=True)
    _enforce_full_bars(rh_part)
    _enforce_full_bars(lh_part)
    try:
        rh_part.makeBeams(inPlace=True)
        lh_part.makeBeams(inPlace=True)
    except Exception:
        pass  # beaming can fail on sparse parts

    # Create score with grand staff
    score = stream.Score()
    md = metadata.Metadata()
    md.title = f"{song_title} - Chords" if song_title else "Chords"
    md.movementName = None
    md.composer = None
    score.metadata = md

    # StaffGroup for grand staff brace
    from music21 import layout
    sg = layout.StaffGroup([rh_part, lh_part], symbol='brace')
    score.insert(0, rh_part)
    score.insert(0, lh_part)
    score.insert(0, sg)

    return score


def chord_to_piano_voicing(
    segment: ChordSegment,
) -> Tuple[List[Tuple[int, float, float]], List[Tuple[int, float, float]]]:
    """Convert a ChordSegment to piano grand staff voicing.

    Returns (left_hand_notes, right_hand_notes) where each note is
    (midi_pitch, start_time, end_time).

    Left hand (bass clef): root + 5th in octave 3 (MIDI 48-59)
    Right hand (treble clef): 3rd + 5th + 7th in octave 4-5 (MIDI 60-71)
    """
    label = segment.label.strip()
    if not label or label.upper() == "N":
        return [], []

    if ":" in label:
        root_str, quality = label.split(":", 1)
    else:
        root_str, quality = label, "maj"

    pc = _NOTE_TO_PC.get(root_str.strip())
    if pc is None:
        return [], []

    quality = quality.strip()
    intervals = _CHORD_INTERVALS.get(quality, _CHORD_INTERVALS["maj"])
    s, e = segment.start_time, segment.end_time

    # Left hand: root in octave 3, fifth in octave 3
    lh = [(48 + pc, s, e)]  # root
    if 7 in intervals:
        lh.append((48 + (pc + 7) % 12, s, e))  # fifth

    # Right hand: remaining chord tones in octave 4
    rh = []
    for iv in intervals:
        if iv == 0:
            continue  # root already in LH
        midi = 60 + (pc + iv) % 12
        # Push 7th up to avoid clash
        if iv == 10 or iv == 11:
            midi = 72 + (pc + iv) % 12  # octave 5
        rh.append((midi, s, e))

    return lh, rh


# ===================================================================
# MIDI Export
# ===================================================================

def _stem_to_midi(stem: str, tr: TranscriptionResult, bpm: float) -> pretty_midi.PrettyMIDI:
    """Create a PrettyMIDI object for a single instrument stem."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)

    if stem in ("vocals", "bass"):
        program_key = "vocal" if stem == "vocals" else "bass"
        inst = pretty_midi.Instrument(
            program=_PROGRAMS[program_key],
            name=stem.capitalize(),
        )
        for n in (tr.notes or []):
            inst.notes.append(
                pretty_midi.Note(
                    velocity=n.velocity, pitch=n.pitch,
                    start=n.start_time, end=n.end_time,
                )
            )
        midi.instruments.append(inst)

    elif stem == "drums":
        drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        for hit in (tr.hits or []):
            gm_pitch = DRUM_GM_MAP.get(hit.drum_class, 36)
            drum_inst.notes.append(
                pretty_midi.Note(
                    velocity=hit.velocity, pitch=gm_pitch,
                    start=hit.time, end=hit.time + 0.05,
                )
            )
        midi.instruments.append(drum_inst)

    elif stem in ("chords", "other"):
        # Grand staff: two piano tracks (RH treble + LH bass)
        rh_inst = pretty_midi.Instrument(program=0, name="Piano RH")
        lh_inst = pretty_midi.Instrument(program=0, name="Piano LH")
        for seg in (tr.chords or []):
            lh_notes, rh_notes = chord_to_piano_voicing(seg)
            for pitch, start, end in lh_notes:
                lh_inst.notes.append(
                    pretty_midi.Note(velocity=70, pitch=pitch, start=start, end=end)
                )
            for pitch, start, end in rh_notes:
                rh_inst.notes.append(
                    pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end)
                )
        midi.instruments.append(rh_inst)
        midi.instruments.append(lh_inst)

    return midi


def export_per_stem(
    results: Dict[str, TranscriptionResult],
    bpm: float,
    output_dir: str,
    formats: List[str] = None,
    song_title: str = None,
) -> Dict[str, Dict[str, str]]:
    """Export per-stem files: {stem}.mid, {stem}.musicxml, {stem}.pdf.

    Returns a dict of ``{stem: {format: filepath}}`` for files that were
    successfully created.
    """
    formats = formats or ["midi", "musicxml", "pdf"]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Dict[str, str]] = {}

    # Derive a global key from chord data if available — much more reliable
    # than per-stem Krumhansl-Schmuckler on separated stems.
    global_key = None
    for tr in results.values():
        if tr.chords:
            global_key = detect_key_from_chords(tr.chords)
            if global_key:
                logger.info("Global key from chords: %s %s", *global_key)
                break

    for stem, tr in results.items():
        try:
            stem_files: Dict[str, str] = {}

            # MIDI
            if "midi" in formats:
                midi_path = str(out_dir / f"{stem}.mid")
                midi_obj = _stem_to_midi(stem, tr, bpm)
                if midi_obj.instruments:
                    midi_obj.write(midi_path)
                    stem_files["midi"] = midi_path
                    logger.info("MIDI written: %s", midi_path)

            # MusicXML (requires MIDI first, except drums which build directly)
            if "musicxml" in formats and (stem == "drums" or stem in ("chords", "other") or "midi" in stem_files):
                xml_path = str(out_dir / f"{stem}.musicxml")
                try:
                    if stem == "drums" and tr.hits:
                        from music21 import stream as m21stream, metadata as m21meta
                        drum_part = _build_drum_part(tr.hits, bpm, song_title)
                        score = m21stream.Score()
                        score.insert(0, drum_part)
                        md = m21meta.Metadata()
                        md.title = f"{song_title} - drums" if song_title else "Drums"
                        md.movementName = None
                        md.composer = None
                        score.metadata = md
                    elif stem in ("chords", "other") and tr.chords:
                        # Build chord score with symbols + piano grand staff
                        score = _build_chord_score(tr.chords, bpm, song_title, key_override=global_key)
                    else:
                        # Build score from pretty_midi directly to avoid
                        # music21 midiFileToStream mis-quantization and
                        # spurious Piano parts.
                        from music21 import (
                            clef as m21clef, duration as m21dur,
                            instrument as m21inst, metadata as m21meta,
                            meter as m21meter, note as m21note,
                            stream as m21stream, tempo as m21tempo2,
                        )
                        pm = pretty_midi.PrettyMIDI(stem_files["midi"])
                        score = m21stream.Score()
                        md = m21meta.Metadata()
                        md.title = f"{song_title} - {stem.capitalize()}" if song_title else stem.capitalize()
                        md.movementName = None
                        md.composer = None
                        score.metadata = md

                        _INST_CLS = {
                            "vocals": m21inst.Vocalist,
                            "bass": m21inst.ElectricBass,
                        }
                        _CLEF_CLS = {
                            "vocals": m21clef.TrebleClef,
                            "bass": m21clef.BassClef,
                        }
                        sec_per_beat = 60.0 / bpm
                        _SNAP_QL = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
                        def _snap_ql(val):
                            return min(_SNAP_QL, key=lambda g: abs(g - val))
                        from music21 import tie as m21tie
                        for pm_inst in pm.instruments:
                            part = m21stream.Part()
                            part.partName = stem.capitalize()
                            part.partAbbreviation = ""
                            inst_obj = _INST_CLS.get(stem, m21inst.Piano)()
                            inst_obj.partAbbreviation = ""
                            inst_obj.instrumentAbbreviation = ""
                            part.insert(0, inst_obj)
                            part.insert(0, _CLEF_CLS.get(stem, m21clef.TrebleClef)())
                            part.insert(0, m21meter.TimeSignature("4/4"))
                            part.insert(0, m21tempo2.MetronomeMark(number=int(round(bpm))))
                            # Use global key from chords if available, else detect per-stem
                            if global_key:
                                _insert_key_signature(part, key_override=global_key)
                            else:
                                all_pitches = [n.pitch for n in pm_inst.notes]
                                all_durs = [max(n.end - n.start, 0.05) for n in pm_inst.notes]
                                _insert_key_signature(part, all_pitches, all_durs)
                            if stem in ("vocals", "bass"):
                                cleaned = sanitize_monophonic_for_render(
                                    [(n.start, n.end, n.pitch, n.velocity) for n in pm_inst.notes],
                                    sec_per_beat,
                                )
                                for off_ql, dur_ql, pitch, vel, tie_state in cleaned:
                                    mn = m21note.Note(pitch)
                                    mn.duration = m21dur.Duration(quarterLength=dur_ql)
                                    mn.volume.velocity = vel
                                    if tie_state is not None:
                                        mn.tie = m21tie.Tie(tie_state)
                                    part.insert(off_ql, mn)
                            else:
                                for n in pm_inst.notes:
                                    offset_beats = round(n.start / sec_per_beat * 4) / 4
                                    dur_beats = _snap_ql(max(n.end - n.start, 0.05) / sec_per_beat)
                                    mn = m21note.Note(n.pitch)
                                    mn.duration = m21dur.Duration(quarterLength=dur_beats)
                                    mn.volume.velocity = n.velocity
                                    part.insert(offset_beats, mn)
                            part.makeMeasures(inPlace=True)
                            _enforce_full_bars(part)
                            try:
                                part.makeBeams(inPlace=True)
                            except Exception:
                                pass
                            score.insert(0, part)
                    score.write("musicxml", fp=xml_path)
                    stem_files["musicxml"] = xml_path
                    logger.info("MusicXML written: %s", xml_path)
                except Exception as exc:
                    logger.warning("MusicXML export failed for %s: %s", stem, exc)

            # PDF (requires MusicXML first)
            if "pdf" in formats and "musicxml" in stem_files:
                pdf_path = str(out_dir / f"{stem}.pdf")
                pdf_result = musicxml_to_pdf(stem_files["musicxml"], pdf_path)
                if pdf_result:
                    stem_files["pdf"] = pdf_result

            if stem_files:
                exported[stem] = stem_files
        except Exception as exc:
            logger.warning("Export failed for stem %s: %s", stem, exc)
            continue

    return exported


# Conductor-score ordering: top to bottom
_CONDUCTOR_ORDER = ["vocals", "other", "chords", "bass", "drums"]


def merge_full_score(
    output_dir: str,
    song_title: Optional[str] = None,
) -> Dict[str, str]:
    """Merge per-stem MusicXML files into a combined full score.

    Reads ``{stem}.musicxml`` (or ``{stem}_corrected.musicxml`` if present)
    from *output_dir*, merges them into a single conductor score ordered
    top-to-bottom: vocals, chords/other, bass, drums.

    Returns a dict of ``{format: filepath}`` for successfully created files
    (keys: ``"musicxml"``, ``"midi"``, ``"pdf"``).  Returns ``{}`` if no
    stem MusicXML files are found.
    """
    from music21 import converter, metadata as m21meta, stream as m21stream

    out_dir = Path(output_dir)
    stems_found: List[Tuple[str, str]] = []  # (stem_name, xml_path)

    for stem in _CONDUCTOR_ORDER:
        corrected = out_dir / f"{stem}_corrected.musicxml"
        original = out_dir / f"{stem}.musicxml"
        if corrected.exists():
            stems_found.append((stem, str(corrected)))
        elif original.exists():
            stems_found.append((stem, str(original)))

    if not stems_found:
        return {}

    score = m21stream.Score()
    md = m21meta.Metadata()
    md.title = song_title or "Full Score"
    md.movementName = None
    md.composer = None
    score.metadata = md

    for stem_name, xml_path in stems_found:
        try:
            part_score = converter.parse(xml_path)
            for part in part_score.parts:
                part.partName = stem_name.capitalize()
                part.partAbbreviation = ""
                for inst in part.getInstruments(recurse=True):
                    inst.partAbbreviation = ""
                    inst.instrumentAbbreviation = ""
                score.insert(0, part)
        except Exception as exc:
            logger.warning("Could not merge %s into full score: %s", stem_name, exc)

    if not score.parts:
        return {}

    # Reverse insertion order: parts were insert(0, ...) so last-inserted
    # is first.  We iterated in conductor order, so the list is already
    # correct after the insert(0, ...) reversal only if we reverse our
    # iteration.  Simpler: just sort parts by conductor order.
    order_map = {name: i for i, name in enumerate(_CONDUCTOR_ORDER)}
    score_parts = list(score.parts)
    score_parts.sort(key=lambda p: order_map.get(p.partName.lower(), 99))
    # Rebuild score with sorted parts
    sorted_score = m21stream.Score()
    sorted_score.metadata = score.metadata
    for part in score_parts:
        sorted_score.append(part)

    result: Dict[str, str] = {}

    # MusicXML
    xml_out_path = str(out_dir / "full_score.musicxml")
    try:
        sorted_score.write("musicxml", fp=xml_out_path)
        result["musicxml"] = xml_out_path
        logger.info("Full score MusicXML written: %s", xml_out_path)
    except Exception as exc:
        logger.warning("Full score MusicXML export failed: %s", exc)
        return result

    # MIDI
    midi_path = str(out_dir / "full_score.mid")
    try:
        sorted_score.write("midi", fp=midi_path)
        result["midi"] = midi_path
        logger.info("Full score MIDI written: %s", midi_path)
    except Exception as exc:
        logger.warning("Full score MIDI export failed: %s", exc)

    # PDF
    pdf_path = str(out_dir / "full_score.pdf")
    try:
        pdf_result = musicxml_to_pdf(xml_out_path, pdf_path)
        if pdf_result:
            result["pdf"] = pdf_result
    except Exception as exc:
        logger.warning("Full score PDF export failed: %s", exc)

    return result


def notes_to_midi(
    results: Dict[str, TranscriptionResult],
    bpm: float,
    output_path: str,
) -> str:
    """Export all instruments to a single combined MIDI file.

    Returns *output_path*.
    """
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)

    for stem, tr in results.items():
        stem_midi = _stem_to_midi(stem, tr, bpm)
        for inst in stem_midi.instruments:
            midi.instruments.append(inst)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    midi.write(output_path)
    logger.info("MIDI written to %s", output_path)
    return output_path


def notes_to_musicxml(
    results: Dict[str, TranscriptionResult],
    bpm: float,
    output_path: str,
    song_title: str = None,
) -> str:
    """Export all instruments to a single combined MusicXML.

    Uses ``export_per_stem`` to build each part correctly, then merges
    them into a single score.  Returns *output_path*.
    """
    from music21 import metadata as m21meta, stream as m21stream

    # Build individual parts via export_per_stem (avoids midiFileToStream)
    with tempfile.TemporaryDirectory() as tmpdir:
        stem_exports = export_per_stem(
            results, bpm, tmpdir, formats=["musicxml"], song_title=song_title,
        )

    # Merge all parts into one score
    score = m21stream.Score()
    md = m21meta.Metadata()
    md.title = song_title or "Score"
    md.movementName = None
    md.composer = None
    score.metadata = md

    from music21 import converter
    for stem, files in stem_exports.items():
        xml_file = files.get("musicxml")
        if xml_file and os.path.exists(xml_file):
            try:
                part_score = converter.parse(xml_file)
                for part in part_score.parts:
                    score.insert(0, part)
            except Exception as exc:
                logger.warning("Could not merge %s into combined score: %s", stem, exc)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=output_path)

    logger.info("MusicXML written to %s", output_path)
    return output_path


# ===================================================================
# PDF Export
# ===================================================================

def musicxml_to_pdf(xml_path: str, output_path: str) -> str:
    """Convert MusicXML to PDF via ``musicxml2ly`` + ``lilypond``.

    Falls back to music21 + MuseScore if LilyPond is not available.

    Returns *output_path* on success or an **empty string** if conversion
    fails entirely.
    """
    # --- Try LilyPond pipeline ---
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ly_path = os.path.join(tmpdir, "score.ly")

            # Step 1: MusicXML -> LilyPond
            result = subprocess.run(
                ["musicxml2ly", "-o", ly_path, xml_path],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode != 0:
                logger.warning("musicxml2ly failed: %s", result.stderr)
                raise RuntimeError("musicxml2ly failed")

            # Step 1.5: Patch .ly to remove duplicate subtitle,
            # "Music21" composer credit, and LilyPond tagline
            import re
            with open(ly_path, 'r') as f:
                ly_content = f.read()
            ly_content = re.sub(r'^\s*subtitle\s*=\s*".*".*$', '', ly_content, flags=re.MULTILINE)
            ly_content = re.sub(r'^\s*subsubtitle\s*=\s*".*".*$', '', ly_content, flags=re.MULTILINE)
            ly_content = re.sub(r'^\s*composer\s*=\s*"Music21".*$', '', ly_content, flags=re.MULTILINE)
            # Remove per-staff instrument labels so PDF matches the live player (no staff labels).
            # Handles both line-anchored assignments and inline ones inside \with { ... } blocks.
            ly_content = re.sub(r'instrumentName\s*=\s*"[^"]*"', '', ly_content)
            ly_content = re.sub(r'shortInstrumentName\s*=\s*"[^"]*"', '', ly_content)
            ly_content = re.sub(r'\\set\s+Staff\.instrumentName\s*=\s*[^\n]+', '', ly_content)
            ly_content = re.sub(r'\\set\s+Staff\.shortInstrumentName\s*=\s*[^\n]+', '', ly_content)
            # musicxml2ly emits "root:5" for a major triad and "root:m5" for minor,
            # which LilyPond's ChordNames then renders as "D5", "Dm5" (power-chord
            # style).  Rewrite back to the plain triad form so the PDF matches the
            # "D", "Dm" symbols OSMD shows from the same MusicXML.
            ly_content = re.sub(r':m5\b', ':m', ly_content)
            ly_content = re.sub(r':5\b', '', ly_content)
            ly_content = re.sub(
                r'(\\header\s*\{)',
                r'\1\n  tagline = ##f',
                ly_content,
                count=1,
            )
            with open(ly_path, 'w') as f:
                f.write(ly_content)

            # Step 2: LilyPond -> PDF
            # lilypond adds .pdf to the -o argument automatically
            out_stem = output_path
            if out_stem.endswith(".pdf"):
                out_stem = out_stem[:-4]

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                ["lilypond", "--pdf", "-o", out_stem, ly_path],
                capture_output=True, text=True, timeout=120,
            )

            if os.path.exists(output_path):
                logger.info("PDF written to %s", output_path)
                return output_path
            else:
                logger.warning("lilypond ran but PDF not found at %s", output_path)
                raise RuntimeError("PDF not generated")

    except FileNotFoundError:
        logger.info("LilyPond not installed, trying MuseScore fallback")
    except subprocess.TimeoutExpired:
        logger.warning("LilyPond timed out")
    except Exception as exc:
        logger.warning("LilyPond pipeline failed: %s", exc)

    # --- Fallback: music21 + MuseScore ---
    try:
        from music21 import converter, environment

        us = environment.UserSettings()
        musescore_paths = [
            "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
            "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
            "/usr/bin/musescore",
            "/usr/local/bin/musescore",
        ]
        for ms_path in musescore_paths:
            if os.path.exists(ms_path):
                us["musicxmlPath"] = ms_path
                us["musescoreDirectPNGPath"] = ms_path
                break

        score = converter.parse(xml_path)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        score.write("pdf", fp=output_path)

        if os.path.exists(output_path):
            logger.info("PDF written via MuseScore to %s", output_path)
            return output_path
    except Exception as exc:
        logger.warning("MuseScore fallback failed: %s", exc)

    return ""
