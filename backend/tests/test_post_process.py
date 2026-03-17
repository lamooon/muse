"""
Tests for post-processing utilities (ml_models/prod/post_process.py).

Covers:
  - Note extraction from model predictions
  - Quantization to musical grids
  - Drum hit extraction & mapping
  - Feature extraction and comparison metrics

Run:
    cd backend
    python -m pytest tests/test_post_process.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

BACKEND_DIR = Path(__file__).parent.parent.resolve()
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml_models.prod.post_process import (
    extract_notes_from_predictions,
    quantize_notes,
    extract_drum_hits,
    quantize_drum_hits,
    map_drum_class_to_midi,
    extract_midi_features,
    compare_features_directly,
)


# ===========================================================================
# Note extraction
# ===========================================================================

class TestExtractNotes:

    def test_single_clear_onset(self):
        """A single strong onset should produce exactly one note."""
        T, P = 50, 5
        onset_probs = np.zeros((T, P))
        frame_probs = np.zeros((T, P))

        # Create a clear onset peak at frame 10, pitch 2
        onset_probs[9, 2] = 0.1
        onset_probs[10, 2] = 0.8  # peak
        onset_probs[11, 2] = 0.1
        frame_probs[10:20, 2] = 0.6  # sustain for 10 frames

        times = np.linspace(0, 5, T)

        notes = extract_notes_from_predictions(
            onset_probs, frame_probs, times,
            pitch_offset=28, onset_threshold=0.3, frame_threshold=0.4
        )

        assert len(notes) == 1
        pitch, start, end, velocity = notes[0]
        assert pitch == 28 + 2  # pitch_offset + pitch_idx
        assert start == pytest.approx(times[10], abs=0.01)
        assert end > start
        assert 40 <= velocity <= 127

    def test_no_onsets_returns_empty(self):
        """All-zero predictions should produce no notes."""
        T, P = 50, 10
        onset_probs = np.zeros((T, P))
        frame_probs = np.zeros((T, P))
        times = np.linspace(0, 5, T)

        notes = extract_notes_from_predictions(
            onset_probs, frame_probs, times,
            pitch_offset=28, onset_threshold=0.3
        )
        assert len(notes) == 0

    def test_multiple_pitches(self):
        """Multiple simultaneous onsets at different pitches."""
        T, P = 50, 40
        onset_probs = np.zeros((T, P))
        frame_probs = np.zeros((T, P))
        times = np.linspace(0, 5, T)

        # Two onsets at different pitches
        for pitch_idx in [5, 15]:
            onset_probs[19, pitch_idx] = 0.1
            onset_probs[20, pitch_idx] = 0.9
            onset_probs[21, pitch_idx] = 0.1
            frame_probs[20:30, pitch_idx] = 0.7

        notes = extract_notes_from_predictions(
            onset_probs, frame_probs, times, pitch_offset=28
        )
        assert len(notes) == 2
        pitches = {n[0] for n in notes}
        assert pitches == {28 + 5, 28 + 15}


# ===========================================================================
# Quantization
# ===========================================================================

class TestQuantizeNotes:

    def test_snap_to_grid(self):
        """Notes should snap to the nearest grid position."""
        grid_size = 0.5  # half second grid
        notes = [(60, 0.27, 0.85, 100)]  # pitch, start, end, velocity

        quantized = quantize_notes(notes, grid_size)
        assert len(quantized) == 1

        pitch, q_start, q_end, vel = quantized[0]
        assert q_start == pytest.approx(0.5, abs=0.01)  # 0.27 rounds to 0.5
        assert (q_end - q_start) % grid_size == pytest.approx(0.0, abs=0.01)

    def test_minimum_duration(self):
        """Quantized notes should have at least one grid unit duration."""
        grid_size = 0.25
        notes = [(60, 1.0, 1.01, 80)]  # very short note

        quantized = quantize_notes(notes, grid_size)
        _, start, end, _ = quantized[0]
        assert end - start >= grid_size - 1e-6

    def test_preserves_pitch_and_velocity(self):
        """Pitch and velocity should be unchanged by quantization."""
        notes = [(42, 0.5, 1.5, 95)]
        quantized = quantize_notes(notes, 0.125)
        assert quantized[0][0] == 42
        assert quantized[0][3] == 95


# ===========================================================================
# Drum hits
# ===========================================================================

class TestDrumHits:

    def test_extract_clear_hit(self):
        """A clear onset peak should produce a drum hit."""
        T, C = 50, 9
        onset_probs = np.zeros((T, C))
        times = np.linspace(0, 5, T)

        # Kick drum at frame 15
        onset_probs[14, 0] = 0.2
        onset_probs[15, 0] = 0.9
        onset_probs[16, 0] = 0.2

        hits = extract_drum_hits(onset_probs, times, threshold=0.4)
        assert len(hits) == 1
        drum_class, time, velocity = hits[0]
        assert drum_class == 0  # kick
        assert time == pytest.approx(times[15], abs=0.01)

    def test_no_hits_below_threshold(self):
        """Weak activations below threshold should not produce hits."""
        T, C = 50, 9
        onset_probs = np.full((T, C), 0.2)  # all below 0.4
        times = np.linspace(0, 5, T)

        hits = extract_drum_hits(onset_probs, times, threshold=0.4)
        assert len(hits) == 0

    def test_quantize_drum_hits(self):
        """Drum hits should snap to grid."""
        hits = [(0, 0.37, 100), (1, 0.63, 80)]  # class, time, vel
        grid_size = 0.25

        quantized = quantize_drum_hits(hits, grid_size)
        assert quantized[0][1] == pytest.approx(0.25, abs=0.01)  # 0.37 → 0.25
        assert quantized[1][1] == pytest.approx(0.75, abs=0.01)  # 0.63 → 0.75


class TestDrumMidiMapping:

    def test_known_mappings(self):
        """All 9 drum classes should map to valid GM MIDI pitches."""
        expected = {
            0: 36, 1: 38, 2: 42, 3: 46,
            4: 41, 5: 45, 6: 48, 7: 49, 8: 51,
        }
        for cls, midi in expected.items():
            assert map_drum_class_to_midi(cls) == midi

    def test_unknown_class_defaults_to_kick(self):
        """Unknown drum class should default to 36 (kick)."""
        assert map_drum_class_to_midi(99) == 36


# ===========================================================================
# Feature extraction from MIDI
# ===========================================================================

class TestMidiFeatures:

    def _make_midi(self, notes):
        """Create a PrettyMIDI object with given notes [(pitch, start, end)]."""
        midi = pretty_midi.PrettyMIDI(initial_tempo=120)
        inst = pretty_midi.Instrument(program=0)
        for pitch, start, end in notes:
            inst.notes.append(pretty_midi.Note(
                velocity=100, pitch=pitch, start=start, end=end
            ))
        midi.instruments.append(inst)
        return midi

    def test_note_count(self):
        """Should correctly count total notes."""
        midi = self._make_midi([(60, 0.0, 0.5), (62, 0.5, 1.0), (64, 1.0, 1.5)])
        features = extract_midi_features(midi)
        assert features["note_count"] == 3

    def test_onsets_sorted(self):
        """Onsets should be returned in sorted order."""
        midi = self._make_midi([(60, 1.0, 1.5), (62, 0.0, 0.5), (64, 0.5, 1.0)])
        features = extract_midi_features(midi)
        onsets = features["onsets"]
        assert list(onsets) == sorted(onsets)

    def test_empty_midi(self):
        """Empty MIDI should return zero counts."""
        midi = pretty_midi.PrettyMIDI()
        midi.instruments.append(pretty_midi.Instrument(program=0))
        features = extract_midi_features(midi)
        assert features["note_count"] == 0
        assert len(features["onsets"]) == 0


# ===========================================================================
# Feature comparison
# ===========================================================================

class TestCompareFeatures:

    def test_perfect_match(self):
        """Identical features should produce high scores."""
        onsets = np.array([0.0, 0.5, 1.0, 1.5])
        pitches = [(0.0, 60), (0.5, 62), (1.0, 64), (1.5, 65)]
        onset_env = np.random.rand(100)

        audio_features = {
            "onsets": onsets,
            "pitches": pitches,
            "onset_envelope": onset_env,
            "sr": 22050,
        }
        midi_features = {
            "onsets": onsets,
            "pitches": pitches,
            "note_count": 4,
        }

        metrics = compare_features_directly(audio_features, midi_features)
        assert metrics["onset_precision"] == 1.0
        assert metrics["onset_recall"] == 1.0
        assert metrics["onset_f1"] == 1.0
        assert metrics["pitch_accuracy"] == 1.0

    def test_no_overlap(self):
        """Completely different onsets should produce zero scores."""
        audio_features = {
            "onsets": np.array([0.0, 1.0, 2.0]),
            "pitches": [(0.0, 60)],
            "onset_envelope": np.random.rand(100),
            "sr": 22050,
        }
        midi_features = {
            "onsets": np.array([10.0, 11.0, 12.0]),
            "pitches": [(10.0, 90)],
            "note_count": 1,
        }

        metrics = compare_features_directly(audio_features, midi_features)
        assert metrics["onset_precision"] == 0.0
        assert metrics["onset_recall"] == 0.0

    def test_empty_midi_onsets(self):
        """Empty MIDI should produce zero scores without crashing."""
        audio_features = {
            "onsets": np.array([0.0, 0.5]),
            "pitches": [(0.0, 60)],
            "onset_envelope": np.random.rand(50),
            "sr": 22050,
        }
        midi_features = {
            "onsets": np.array([]),
            "pitches": [],
            "note_count": 0,
        }

        metrics = compare_features_directly(audio_features, midi_features)
        assert metrics["onset_f1"] == 0.0
        assert metrics["overall_score"] >= 0.0
