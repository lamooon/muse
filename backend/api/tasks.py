# backend/api/tasks.py
"""
Audio processing pipeline: Separation → Transcription → Export
FIXED VERSION with better error handling and validation.
"""

import os
import sys
import zipfile
import json
import traceback
import warnings
import subprocess
import tempfile

import torch
import numpy as np
import soundfile
import librosa

from django.conf import settings
from pathlib import Path

from demucs.pretrained import get_model
from demucs.apply import apply_model

warnings.filterwarnings("ignore")

# ============================================================
# PATH SETUP
# ============================================================
BACKEND_DIR = Path(__file__).parent.parent.resolve()
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Import custom transcription engine
try:
    from ml_models import TranscriptionEngine, WEIGHTS_DIR

    HAS_CUSTOM_MODELS = True
    print(f"✓ Custom transcription models loaded from: {WEIGHTS_DIR}")
except ImportError as e:
    HAS_CUSTOM_MODELS = False
    WEIGHTS_DIR = None
    print(f"✗ Custom transcription models not available: {e}")

# Check for BasicPitch as fallback
try:
    from basic_pitch.inference import predict as basic_pitch_predict

    HAS_BASIC_PITCH = True
    print(f"✓ BasicPitch available as fallback")
except ImportError:
    HAS_BASIC_PITCH = False
    print(f"✗ BasicPitch not available")

# Global transcription engine
_transcription_engine = None


def get_transcription_engine(device='cpu'):
    """Get or create the transcription engine singleton."""
    global _transcription_engine

    if _transcription_engine is None and HAS_CUSTOM_MODELS:
        try:
            _transcription_engine = TranscriptionEngine(
                weights_dir=str(WEIGHTS_DIR),
                device=device
            )
            print(f"✓ TranscriptionEngine initialized on {device}")
        except Exception as e:
            print(f"✗ Failed to initialize TranscriptionEngine: {e}")
            traceback.print_exc()

    return _transcription_engine


# ============================================================
# AUDIO VALIDATION
# ============================================================

def validate_audio_file(audio_path: str) -> bool:
    """
    Validate audio file before processing.

    Returns:
        True if valid, False otherwise
    """
    try:
        # Check if file exists
        if not os.path.exists(audio_path):
            print(f"✗ File not found: {audio_path}")
            return False

        # Check file size (reject files > 500MB)
        size_mb = os.path.getsize(audio_path) / (1024 * 1024)
        if size_mb > 500:
            print(f"✗ File too large: {size_mb:.1f} MB (max 500 MB)")
            return False

        # Try to load audio metadata
        info = soundfile.info(audio_path)

        # Check duration (reject files > 30 minutes)
        duration = info.frames / info.samplerate
        if duration > 30 * 60:
            print(f"✗ File too long: {duration / 60:.1f} minutes (max 30 minutes)")
            return False

        # Check if silent
        y, sr = librosa.load(audio_path, sr=16000, duration=10)
        rms = np.sqrt(np.mean(y ** 2))

        if rms < 1e-6:
            print(f"⚠ Warning: Audio appears to be silent (RMS={rms:.2e})")
            # Don't reject, just warn

        print(f"✓ Audio valid: {duration:.1f}s, {info.samplerate} Hz, {size_mb:.1f} MB")
        return True

    except Exception as e:
        print(f"✗ Audio validation failed: {e}")
        return False


# ============================================================
# AUDIO SEPARATION (Demucs)
# ============================================================

def run_demucs(input_path, output_dir, device='cpu'):
    """Separate audio into stems using Demucs."""
    print(f"\n{'=' * 60}")
    print(f"Audio Separation (Demucs)")
    print(f"{'=' * 60}")
    print(f"Input: {input_path}")
    print(f"Device: {device}")

    # Validate input
    if not validate_audio_file(input_path):
        raise ValueError(f"Invalid audio file: {input_path}")

    model = get_model("htdemucs")
    model.to(device)

    wav_np, sr = soundfile.read(input_path)
    wav = torch.from_numpy(wav_np).float()

    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    else:
        wav = wav.t()

    # Normalize
    wav = (wav - wav.mean()) / (wav.std() + 1e-5)
    wav = wav.to(device)

    print(f"Processing {wav.shape[1] / sr:.1f}s of audio...")

    with torch.no_grad():
        stems_tensor = apply_model(
            model, wav[None], device=device,
            overlap=0.25, shifts=1, split=True, progress=True
        )[0]

    stem_paths = {}
    for name, audio in zip(model.sources, stems_tensor):
        path = os.path.join(output_dir, f"{name}.wav")
        wav_cpu = audio.cpu().numpy().T
        soundfile.write(path, wav_cpu, sr)
        stem_paths[name] = path

        # Validate stem
        stem_rms = np.sqrt(np.mean(wav_cpu ** 2))
        print(f"  ✓ {name}: {path} (RMS={stem_rms:.4f})")

    print(f"{'=' * 60}\n")
    return stem_paths


# ============================================================
# CUSTOM MODEL TRANSCRIPTION (FIXED)
# ============================================================

def transcribe_with_custom_model(audio_path, output_dir, stem_name, device='cpu',
                                  original_audio_path=None, detected_tempo=None,
                                  hybrid=False):
    """
    Transcribe using custom trained models.
    If hybrid=True, uses Basic Pitch onsets + MERT pitch for vocals.
    """
    engine = get_transcription_engine(device)

    if engine is None:
        print(f"[Custom] ✗ Engine not available for {stem_name}")
        return None

    # Map Demucs stem names to model types
    stem_mapping = {
        'bass': 'bass',
        'drums': 'drums',
        'vocals': 'vocals',
        'other': 'chords',
    }

    model_type = stem_mapping.get(stem_name)

    if model_type is None:
        print(f"[Custom] ✗ No model available for stem type: {stem_name}")
        return None

    # Check if weights available
    if not engine.is_model_available(model_type):
        print(f"[Custom] ✗ No weights found for {model_type}")
        return None

    # Validate stem audio
    if not validate_audio_file(audio_path):
        print(f"[Custom] ✗ Invalid stem audio: {audio_path}")
        return None

    try:
        print(f"\n{'=' * 60}")
        print(f"[Custom Model] Transcribing {stem_name}")
        print(f"{'=' * 60}")

        result = engine.transcribe(
            audio_path=audio_path,
            stem_type=model_type,
            output_dir=output_dir,
            original_audio_path=original_audio_path,
            tempo_bpm=detected_tempo,
            hybrid=hybrid,
        )

        midi_path = result.get('midi_path')
        metadata = result.get('metadata', {})

        # Fix naming mismatch: engine exports as {model_type}.mid (e.g. "chords.mid")
        # but the pipeline expects {stem_name}.mid (e.g. "other.mid")
        if midi_path and model_type != stem_name and os.path.exists(midi_path):
            expected_path = os.path.join(output_dir, f"{stem_name}.mid")
            os.rename(midi_path, expected_path)
            midi_path = expected_path

        # Validate MIDI output
        if midi_path and os.path.exists(midi_path):
            # Check if MIDI is not empty
            try:
                import pretty_midi
                midi_data = pretty_midi.PrettyMIDI(midi_path)
                note_count = sum(len(inst.notes) for inst in midi_data.instruments)

                if note_count == 0:
                    print(f"[Custom] ⚠ Warning: Generated MIDI is empty")
                else:
                    print(f"[Custom] ✓ Generated MIDI with {note_count} events")

                print(f"[Custom] ✓ Metadata: {metadata}")

            except Exception as e:
                print(f"[Custom] ⚠ Warning: Could not validate MIDI: {e}")

            print(f"{'=' * 60}\n")
            # Return (midi_path, chords) tuple for chord stems
            chords = result.get('chords', [])
            if chords:
                return midi_path, chords
            return midi_path
        else:
            print(f"[Custom] ✗ No MIDI generated")
            print(f"{'=' * 60}\n")
            return None

    except Exception as e:
        print(f"[Custom] ✗ Transcription failed for {stem_name}: {e}")
        traceback.print_exc()
        print(f"{'=' * 60}\n")
        return None


# ============================================================
# BASIC PITCH TRANSCRIPTION (FALLBACK)
# ============================================================

def transcribe_with_basic_pitch(audio_path, output_dir, stem_name):
    """Transcribe using BasicPitch as fallback."""
    if not HAS_BASIC_PITCH:
        print(f"[BasicPitch] ✗ Not installed")
        return None

    try:
        # Shim for scipy 1.13+ (gaussian moved to scipy.signal.windows)
        import scipy.signal
        if not hasattr(scipy.signal, 'gaussian'):
            from scipy.signal.windows import gaussian
            scipy.signal.gaussian = gaussian

        from basic_pitch.inference import predict
        import site

        print(f"\n{'=' * 60}")
        print(f"[BasicPitch] Transcribing {stem_name} (fallback)")
        print(f"{'=' * 60}")

        # Find ONNX model
        site_packages = site.getsitepackages()[0]
        onnx_model_path = os.path.join(
            site_packages, "basic_pitch", "saved_models", "icassp_2022", "nmp.onnx"
        )

        if not os.path.exists(onnx_model_path):
            import basic_pitch
            bp_dir = Path(basic_pitch.__file__).parent
            onnx_model_path = bp_dir / "saved_models" / "icassp_2022" / "nmp.onnx"

            if not onnx_model_path.exists():
                raise FileNotFoundError(f"ONNX model not found")

        model_output, midi_data, note_events = predict(audio_path, str(onnx_model_path))

        midi_path = os.path.join(output_dir, f"{stem_name}.mid")
        midi_data.write(midi_path)

        # Count notes
        try:
            import pretty_midi
            midi_obj = pretty_midi.PrettyMIDI(midi_path)
            note_count = sum(len(inst.notes) for inst in midi_obj.instruments)
            print(f"[BasicPitch] ✓ Generated MIDI with {note_count} notes")
        except:
            pass

        print(f"{'=' * 60}\n")
        return midi_path

    except Exception as e:
        print(f"[BasicPitch] ✗ Failed for {stem_name}: {e}")
        traceback.print_exc()
        print(f"{'=' * 60}\n")
        return None


# ============================================================
# TRANSCRIPTION DISPATCH
# ============================================================

def transcribe_stem(stem_path: str, stem_name: str, output_dir: str, device='cpu',
                    original_audio_path: str = None, detected_tempo: int = None) -> dict:
    """
    Transcribe a single stem with fallback chain.
    """
    result = {
        "midi": None,
        "xml": None,
        "pdf": None,
        "method": None,
        "error": None
    }

    # Vocals: RMVPE pitch contour + note segmentation (no custom training needed)
    if stem_name == "vocals":
        try:
            from ml_models.prod.models.vocal_crepe import transcribe_vocal
            print(f"\n{'=' * 60}")
            print(f"[RMVPE] Transcribing vocals (pretrained pitch + note segmentation)")
            print(f"{'=' * 60}")

            tr = transcribe_vocal(stem_path, device=device)

            if tr.notes:
                # Export to MIDI
                import pretty_midi
                midi = pretty_midi.PrettyMIDI(initial_tempo=detected_tempo or 120)
                inst = pretty_midi.Instrument(program=0, name="Vocals")
                for n in tr.notes:
                    inst.notes.append(pretty_midi.Note(
                        velocity=n.velocity, pitch=n.pitch,
                        start=n.start_time, end=n.end_time,
                    ))
                midi.instruments.append(inst)
                midi_path = os.path.join(output_dir, f"{stem_name}.mid")
                midi.write(midi_path)

                print(f"[RMVPE] ✓ Generated MIDI with {len(tr.notes)} notes")
                print(f"{'=' * 60}\n")
                result["midi"] = midi_path
                result["method"] = "rmvpe"
                return result
            else:
                print(f"[RMVPE] ⚠ No notes detected — skipping vocals (no fallback)")
                print(f"{'=' * 60}\n")
                result["method"] = "skipped"
                result["error"] = "rmvpe: no notes detected"
                return result
        except Exception as e:
            print(f"[RMVPE] ✗ Failed: {e}")
            traceback.print_exc()
            print(f"[RMVPE] ⚠ Skipping vocals (no fallback)")
            print(f"{'=' * 60}\n")
            result["method"] = "skipped"
            result["error"] = f"rmvpe: {str(e)}"
            return result

    # Custom model (bass, drums, chords). No BasicPitch fallback —
    # if the production model has no weights or detects nothing, the stem
    # is skipped entirely.
    if HAS_CUSTOM_MODELS:
        try:
            midi_result = transcribe_with_custom_model(
                stem_path, output_dir, stem_name, device,
                original_audio_path=original_audio_path,
                detected_tempo=detected_tempo
            )
            # Handle (midi_path, chords) tuple from chord stems
            if isinstance(midi_result, tuple):
                midi_result, chords = midi_result
                result["chords"] = chords
            if midi_result and os.path.exists(midi_result):
                result["midi"] = midi_result
                result["method"] = "custom_model"
                return result
        except Exception as e:
            print(f"Custom model failed: {e}")
            result["error"] = f"custom_model: {str(e)}"

    print(f"[Transcription] ⚠ Skipping {stem_name} — production model produced no output (no fallback)")
    result["method"] = "skipped"
    if not result["error"]:
        result["error"] = "production_model: no notes detected"
    return result


# ============================================================
# EXPORT UTILITIES
# ============================================================

def midi_to_musicxml(midi_path, output_dir, stem_name, song_title=None, tempo_bpm=None):
    """Convert MIDI to MusicXML using music21."""
    try:
        from music21 import (
            clef, instrument as m21inst, metadata as m21meta,
            midi as m21midi, meter, stream, tempo as m21tempo,
        )

        print(f"  Converting {stem_name} to MusicXML...")

        # --- Build score from pretty_midi instead of midiFileToStream ---
        # music21's midiFileToStream mis-quantizes notes and creates
        # spurious Piano parts.  Reading via pretty_midi + constructing
        # the music21 score directly avoids all of those issues.
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(midi_path)
        bpm = tempo_bpm or 120

        score = stream.Score()

        # Metadata: single title, no "Music21" composer
        md = m21meta.Metadata()
        title = f"{song_title} - {stem_name.capitalize()}" if song_title else stem_name.capitalize()
        md.title = title
        md.movementName = None        # prevent duplicate subtitle
        md.composer = None             # suppress "Music21" credit
        score.metadata = md

        # Tempo
        score.insert(0, m21tempo.MetronomeMark(number=bpm))

        # Instrument mapping
        _STEM_INSTRUMENT = {
            "vocals": m21inst.Vocalist,
            "bass":   m21inst.ElectricBass,
            "drums":  m21inst.Percussion,
            "other":  m21inst.AcousticGuitar,
        }
        _STEM_CLEF = {
            "vocals": clef.TrebleClef,
            "bass":   clef.BassClef,
            "drums":  clef.PercussionClef,
            "other":  clef.TrebleClef,
        }
        _STEM_LABEL = {
            "vocals": "Vocals",
            "bass": "Bass",
            "drums": "Drums",
            "other": "Chords",
        }

        from music21 import note, duration, tie as m21tie

        sec_per_beat = 60.0 / bpm

        # Expressible quarter-lengths (<= 4.0 so no single note crosses a bar).
        _SNAP_QL = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]

        def _snap_ql(val):
            """Snap a quarterLength to the nearest expressible duration."""
            return min(_SNAP_QL, key=lambda g: abs(g - val))

        def _snap_offset(val):
            """Snap offset to nearest 16th-note grid (0.25 QL)."""
            return round(val * 4) / 4

        for pm_inst in pm.instruments:
            if pm_inst.is_drum or stem_name == "drums":
                # Delegate to _build_drum_part: PercussionChord for
                # simultaneous hits, up/down voices, makeBeams.
                # Stem-name fallback: corrected MIDI written without the
                # is_drum flag still routes here so we don't render GM
                # drum pitches as pitched Notes on a percussion clef.
                from ml_models.prod.postprocess import _build_drum_part, DRUM_GM_MAP
                from ml_models.prod.models.base import DrumHit
                _GM_TO_CLASS = {v: k for k, v in DRUM_GM_MAP.items()}
                hits = [
                    DrumHit(
                        time=n.start,
                        drum_class=_GM_TO_CLASS.get(n.pitch, "kick"),
                        velocity=n.velocity,
                        confidence=n.velocity / 127.0,
                    )
                    for n in pm_inst.notes
                ]
                drum_part = _build_drum_part(hits, bpm, song_title=song_title)
                score.insert(0, drum_part)
                continue

            if stem_name in ("chords", "other"):
                # Grand staff (RH treble + LH bass). Without this, chord
                # tones — which span ~MIDI 48–72 — pile onto a single
                # treble staff with ledger lines and overlapping noteheads
                # that LilyPond renders as a wall of multi-dotted ties.
                from collections import defaultdict
                from music21 import chord as m21chord, layout
                from ml_models.prod.postprocess import _enforce_full_bars

                def _make_grand_part(clef_cls):
                    p = stream.Part()
                    p.partName = "Piano"
                    p.partAbbreviation = ""
                    inst = m21inst.Piano()
                    inst.partAbbreviation = ""
                    inst.instrumentAbbreviation = ""
                    p.insert(0, inst)
                    p.insert(0, clef_cls())
                    p.insert(0, meter.TimeSignature("4/4"))
                    p.insert(0, m21tempo.MetronomeMark(number=int(round(bpm))))
                    return p

                rh_part = _make_grand_part(clef.TrebleClef)
                lh_part = _make_grand_part(clef.BassClef)

                # Group notes by snapped onset cell so simultaneous chord
                # tones render as a single Chord notehead instead of
                # stacked overlapping notes.
                groups: "defaultdict[float, list]" = defaultdict(list)
                for n in pm_inst.notes:
                    off = _snap_offset(n.start / sec_per_beat)
                    groups[off].append(n)

                for off in sorted(groups.keys()):
                    ns = groups[off]
                    rh_pitches = sorted({n.pitch for n in ns if n.pitch >= 60})
                    lh_pitches = sorted({n.pitch for n in ns if n.pitch < 60})
                    dur_sec = max((max(n.end - n.start, 0.05) for n in ns), default=0.5)
                    dur_beats = _snap_ql(dur_sec / sec_per_beat)
                    d = duration.Duration(quarterLength=dur_beats)
                    if rh_pitches:
                        ch = m21chord.Chord(rh_pitches)
                        ch.duration = d
                        rh_part.insert(off, ch)
                    if lh_pitches:
                        ch = m21chord.Chord(lh_pitches)
                        ch.duration = d
                        lh_part.insert(off, ch)

                rh_part.makeMeasures(inPlace=True)
                lh_part.makeMeasures(inPlace=True)
                _enforce_full_bars(rh_part)
                _enforce_full_bars(lh_part)
                try:
                    rh_part.makeBeams(inPlace=True)
                    lh_part.makeBeams(inPlace=True)
                except Exception:
                    pass

                sg = layout.StaffGroup([rh_part, lh_part], symbol="brace")
                score.insert(0, rh_part)
                score.insert(0, lh_part)
                score.insert(0, sg)
                continue

            part = stream.Part()
            part.partName = _STEM_LABEL.get(stem_name, stem_name.capitalize())
            part.partAbbreviation = ""

            inst_cls = _STEM_INSTRUMENT.get(stem_name, m21inst.Piano)
            inst_obj = inst_cls()
            inst_obj.partAbbreviation = ""
            inst_obj.instrumentAbbreviation = ""
            part.insert(0, inst_obj)
            part.insert(0, _STEM_CLEF.get(stem_name, clef.TrebleClef)())
            part.insert(0, meter.TimeSignature("4/4"))
            # Tempo on the part itself, matching the drum and chord paths —
            # without this, bass/vocal scores render without a tempo marking
            # even though the score-level MetronomeMark is present.
            part.insert(0, m21tempo.MetronomeMark(number=bpm))

            # Pitched notes — detect key and insert signature
            from ml_models.prod.postprocess import (
                _insert_key_signature,
                sanitize_monophonic_for_render,
            )
            all_pitches = [n.pitch for n in pm_inst.notes]
            all_durs = [max(n.end - n.start, 0.05) for n in pm_inst.notes]
            _insert_key_signature(part, all_pitches, all_durs)

            if stem_name in ("vocals", "bass"):
                # sanitize_monophonic_for_render now only dedupes exact
                # (offset, pitch) duplicates instead of dropping every
                # cell-collision — fast-passage bass notes with distinct
                # pitches are preserved, and the tied-expansion helper
                # below keeps cross-bar held notes out of the multi-dot
                # renderer.
                cleaned = sanitize_monophonic_for_render(
                    [(n.start, n.end, n.pitch, n.velocity) for n in pm_inst.notes],
                    sec_per_beat,
                )
                for off_ql, dur_ql, pitch, vel, tie_state in cleaned:
                    mn = note.Note(pitch)
                    mn.duration = duration.Duration(quarterLength=dur_ql)
                    mn.volume.velocity = vel
                    if tie_state is not None:
                        mn.tie = m21tie.Tie(tie_state)
                    part.insert(off_ql, mn)
            else:
                for n in pm_inst.notes:
                    offset_beats = _snap_offset(n.start / sec_per_beat)
                    dur_sec = max(n.end - n.start, 0.05)
                    dur_beats = _snap_ql(dur_sec / sec_per_beat)
                    mn = note.Note(n.pitch)
                    mn.duration = duration.Duration(quarterLength=dur_beats)
                    mn.volume.velocity = n.velocity
                    part.insert(offset_beats, mn)

            part.makeMeasures(inPlace=True)
            from ml_models.prod.postprocess import _enforce_full_bars
            _enforce_full_bars(part)
            try:
                part.makeBeams(inPlace=True)
            except Exception as beam_err:
                print(f"  ⚠ makeBeams failed for {stem_name}: {beam_err}")
            score.insert(0, part)

        xml_path = os.path.join(output_dir, f"{stem_name}.musicxml")
        score.write("musicxml", fp=xml_path)

        print(f"  ✓ MusicXML: {xml_path}")
        return xml_path

    except Exception as e:
        print(f"  ✗ MusicXML export failed for {stem_name}: {e}")
        traceback.print_exc()
        return None


def _fix_drum_score(score):
    """Convert a MIDI-derived score to percussion notation."""
    from music21 import clef, instrument, note

    # GM pitch → display position + notehead
    GM_DRUM_DISPLAY = {
        36: ("F", 4, "normal"),   # kick
        38: ("C", 5, "normal"),   # snare
        42: ("G", 5, "x"),        # closed hihat
        44: ("G", 5, "x"),        # pedal hihat
        46: ("G", 5, "x"),        # open hihat
        45: ("A", 4, "normal"),   # low tom
        47: ("B", 4, "normal"),   # mid tom
        48: ("E", 5, "normal"),   # high tom
        49: ("A", 5, "x"),        # crash
        51: ("F", 5, "x"),        # ride
        57: ("A", 5, "x"),        # crash 2
    }

    for part in score.parts:
        # Replace instrument and clef
        part.insert(0, instrument.Percussion())
        for el in part.recurse().getElementsByClass(clef.Clef):
            el.activeSite.replace(el, clef.PercussionClef())

        # Convert pitched notes to unpitched
        for n in list(part.recurse().getElementsByClass(note.Note)):
            midi_pitch = n.pitch.midi
            display = GM_DRUM_DISPLAY.get(midi_pitch, ("C", 5, "normal"))

            unpitched = note.Unpitched()
            unpitched.displayStep = display[0]
            unpitched.displayOctave = display[1]
            unpitched.duration = n.duration
            unpitched.storedInstrument = None
            if display[2] == "x":
                unpitched.notehead = "x"

            n.activeSite.replace(n, unpitched)

        # Fix existing Unpitched notes (from MIDI channel 10 auto-translation)
        # Map instrument name → display position before clearing storedInstrument
        INSTRUMENT_DISPLAY = {
            "Bass Drum": ("F", 4, "normal"),
            "Acoustic Bass Drum": ("F", 4, "normal"),
            "Snare Drum": ("C", 5, "normal"),
            "Acoustic Snare": ("C", 5, "normal"),
            "Electric Snare": ("C", 5, "normal"),
            "Hi-Hat Cymbal": ("G", 5, "x"),
            "Closed Hi-Hat": ("G", 5, "x"),
            "Open Hi-Hat": ("G", 5, "x"),
            "Pedal Hi-Hat": ("G", 5, "x"),
            "Low Tom": ("A", 4, "normal"),
            "Low-Mid Tom": ("A", 4, "normal"),
            "Hi-Mid Tom": ("B", 4, "normal"),
            "High Tom": ("E", 5, "normal"),
            "Crash Cymbals": ("A", 5, "x"),
            "Crash Cymbal 1": ("A", 5, "x"),
            "Crash Cymbal 2": ("A", 5, "x"),
            "Ride Cymbal 1": ("F", 5, "x"),
            "Ride Cymbal 2": ("F", 5, "x"),
        }
        for u in list(part.recurse().getElementsByClass(note.Unpitched)):
            inst_name = str(getattr(u, '_storedInstrument', '') or '')
            display = INSTRUMENT_DISPLAY.get(inst_name)
            if display:
                u.displayStep = display[0]
                u.displayOctave = display[1]
                if display[2] == "x":
                    u.notehead = "x"
            u.storedInstrument = None


def musicxml_to_pdf(xml_path, output_dir, stem_name):
    """Convert MusicXML to PDF using LilyPond."""
    try:
        pdf_path = os.path.join(output_dir, f"{stem_name}.pdf")

        with tempfile.TemporaryDirectory() as tmpdir:
            ly_path = os.path.join(tmpdir, f"{stem_name}.ly")

            # Convert XML to LilyPond
            result = subprocess.run(
                ["musicxml2ly", "-o", ly_path, xml_path],
                capture_output=True, text=True, timeout=60
            )

            if result.returncode != 0:
                print(f"  ✗ musicxml2ly failed: {result.stderr}")
                return None

            # Patch the .ly file:
            #  1. Remove duplicate subtitle (movementTitle)
            #  2. Remove "Music21" composer credit
            #  3. Remove LilyPond tagline footer
            import re
            with open(ly_path, 'r') as f:
                ly_content = f.read()

            # Remove subtitle / movementTitle lines
            ly_content = re.sub(r'^\s*subtitle\s*=\s*".*".*$', '', ly_content, flags=re.MULTILINE)
            ly_content = re.sub(r'^\s*subsubtitle\s*=\s*".*".*$', '', ly_content, flags=re.MULTILINE)
            # Remove composer = "Music21" or any auto-generated composer
            ly_content = re.sub(r'^\s*composer\s*=\s*"Music21".*$', '', ly_content, flags=re.MULTILINE)
            # Remove LilyPond tagline at bottom of page
            # Insert tagline = ##f into the \header block
            ly_content = re.sub(
                r'(\\header\s*\{)',
                r'\1\n  tagline = ##f',
                ly_content,
                count=1,
            )

            with open(ly_path, 'w') as f:
                f.write(ly_content)

            # Render PDF
            result = subprocess.run(
                ["lilypond", "--pdf", "-o", os.path.join(output_dir, stem_name), ly_path],
                capture_output=True, text=True, timeout=120, cwd=output_dir
            )

            if os.path.exists(pdf_path):
                print(f"  ✓ PDF: {pdf_path}")
                return pdf_path
            else:
                print(f"  ✗ PDF not generated")
                return None

    except FileNotFoundError:
        print("  ⚠ LilyPond not installed (brew install lilypond)")
        return None
    except subprocess.TimeoutExpired:
        print(f"  ✗ PDF generation timed out")
        return None
    except Exception as e:
        print(f"  ✗ PDF generation failed: {e}")
        return None


def generate_pdf_from_midi_direct(midi_path, output_dir, stem_name):
    """Generate PDF directly from MIDI using music21 + MuseScore."""
    try:
        from music21 import converter, environment

        print(f"  Generating PDF for {stem_name} (MuseScore)...")

        us = environment.UserSettings()
        musescore_paths = [
            '/Applications/MuseScore 4.app/Contents/MacOS/mscore',
            '/Applications/MuseScore 3.app/Contents/MacOS/mscore',
            '/usr/bin/musescore',
            '/usr/local/bin/musescore',
        ]

        for ms_path in musescore_paths:
            if os.path.exists(ms_path):
                us['musicxmlPath'] = ms_path
                us['musescoreDirectPNGPath'] = ms_path
                break

        score = converter.parse(midi_path)
        pdf_path = os.path.join(output_dir, f"{stem_name}.pdf")
        score.write('pdf', fp=pdf_path)

        if os.path.exists(pdf_path):
            print(f"  ✓ PDF: {pdf_path}")
            return pdf_path

        return None

    except Exception as e:
        print(f"  ✗ PDF generation failed: {e}")
        return None


def generate_pdf_from_musicxml_direct(xml_path, output_dir, stem_name):
    """Generate PDF from MusicXML using music21 + MuseScore.

    Used as the LilyPond fallback so that the PDF is always derived from the
    same MusicXML file that OSMD renders — never from a separate MIDI parse.
    """
    try:
        from music21 import converter, environment

        print(f"  Generating PDF for {stem_name} from MusicXML (MuseScore fallback)...")

        us = environment.UserSettings()
        musescore_paths = [
            '/Applications/MuseScore 4.app/Contents/MacOS/mscore',
            '/Applications/MuseScore 3.app/Contents/MacOS/mscore',
            '/usr/bin/musescore',
            '/usr/local/bin/musescore',
        ]

        for ms_path in musescore_paths:
            if os.path.exists(ms_path):
                us['musicxmlPath'] = ms_path
                us['musescoreDirectPNGPath'] = ms_path
                break

        score = converter.parse(xml_path)
        pdf_path = os.path.join(output_dir, f"{stem_name}.pdf")
        score.write('pdf', fp=pdf_path)

        if os.path.exists(pdf_path):
            print(f"  ✓ PDF: {pdf_path}")
            return pdf_path

        return None

    except Exception as e:
        print(f"  ✗ PDF generation from MusicXML failed: {e}")
        return None


# ============================================================
# MAIN PROCESSING PIPELINE
# ============================================================

def process_audio(upload_path, job_id):
    """
    Main processing pipeline.
    FIXED with better validation and error recovery.
    """
    output_dir = os.path.join(settings.MEDIA_ROOT, "jobs", job_id)
    os.makedirs(output_dir, exist_ok=True)
    status_file = os.path.join(output_dir, "status.json")

    def update_status(status, **kwargs):
        """Update job status file, preserving original_filename."""
        try:
            with open(status_file, 'r') as f:
                existing = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            existing = {}
        orig_fn = existing.get("original_filename")
        status_data = {"status": status, **kwargs}
        if orig_fn:
            status_data.setdefault("original_filename", orig_fn)
        with open(status_file, 'w') as f:
            json.dump(status_data, f, indent=2)
        return status_data

    try:
        update_status("processing", step="initializing")

        # Read original filename for score titles
        song_title = None
        try:
            with open(status_file, 'r') as f:
                status_data = json.load(f)
            orig = status_data.get("original_filename", "")
            if orig:
                song_title = os.path.splitext(orig)[0]
        except Exception:
            pass

        # Determine device
        if torch.backends.mps.is_available():
            device = 'mps'
            print(f"✓ Using Apple MPS acceleration")
        elif torch.cuda.is_available():
            device = 'cuda'
            print(f"✓ Using CUDA acceleration")
        else:
            device = 'cpu'
            print(f"✓ Using CPU")

        # Report available methods
        print(f"\n{'=' * 60}")
        print("Transcription Methods Available:")
        print(f"{'=' * 60}")

        if HAS_CUSTOM_MODELS:
            engine = get_transcription_engine(device)
            if engine:
                for stem in ['bass', 'drums', 'vocals']:
                    available = engine.is_model_available(stem)
                    print(f"  {'✓' if available else '✗'} Custom {stem} model")
        else:
            print(f"  ✗ Custom models (not loaded)")

        print(f"  {'✓' if HAS_BASIC_PITCH else '✗'} BasicPitch (fallback)")
        print(f"{'=' * 60}\n")

        # Validate input
        if not validate_audio_file(upload_path):
            raise ValueError(f"Invalid input audio file")

        # Step 1: Separation
        update_status("processing", step="separating", progress=0.1)
        stems = run_demucs(upload_path, output_dir, device=device)
        generated_files = list(stems.values())

        # Step 1.5: Detect tempo from ORIGINAL audio (not separated stems)
        # Full mix has drums + bass + everything → much more reliable tempo detection
        detected_tempo = 120  # fallback
        try:
            from ml_models.prod.postprocess import detect_tempo_and_beats
            tempo_info = detect_tempo_and_beats(upload_path)
            detected_tempo = int(round(tempo_info['tempo']))
            print(f"✓ Detected tempo from original audio: {detected_tempo} BPM")
        except Exception as e:
            print(f"⚠ Tempo detection failed on original audio: {e}, using 120 BPM fallback")

        # Step 2: Transcription
        update_status("processing", step="transcribing", progress=0.3)

        transcription_results = {}
        total_stems = len(stems)

        for idx, (stem_name, wav_path) in enumerate(stems.items(), 1):
            progress = 0.3 + (0.5 * idx / total_stems)
            update_status("processing", step=f"transcribing_{stem_name}", progress=progress)

            print(f"\n{'=' * 60}")
            print(f"Processing: {stem_name} ({idx}/{total_stems})")
            print(f"{'=' * 60}")

            result = transcribe_stem(wav_path, stem_name, output_dir, device=device,
                                     original_audio_path=upload_path,
                                     detected_tempo=detected_tempo)
            transcription_results[stem_name] = result

            if result["midi"] and os.path.exists(result["midi"]):
                generated_files.append(result["midi"])
                print(f"  ✓ MIDI: {result['midi']} (via {result['method']})")

                # Drum AbS: refine hits before MusicXML export
                if stem_name == "drums" and result["method"] == "custom_model":
                    try:
                        from ml_models.prod.abs import refine_drum_hits
                        from ml_models.prod.features import load_audio
                        from ml_models.prod.models.base import DrumHit
                        from ml_models.prod.note_utils import drum_onset_to_hits
                        from ml_models.prod.postprocess import quantize_drum_hits

                        DRUM_GM_REVERSE = {36: "kick", 38: "snare", 42: "hihat", 45: "tom", 49: "cymbal"}
                        DRUM_GM_MAP = {"kick": 36, "snare": 38, "hihat": 42, "tom": 45, "cymbal": 49}

                        # Read hits from MIDI
                        import pretty_midi
                        midi_data = pretty_midi.PrettyMIDI(result["midi"])
                        raw_hits = []
                        for inst in midi_data.instruments:
                            for n in inst.notes:
                                cls = DRUM_GM_REVERSE.get(n.pitch, "kick")
                                raw_hits.append(DrumHit(
                                    time=n.start, drum_class=cls,
                                    velocity=n.velocity, confidence=n.velocity / 127.0,
                                ))
                        raw_hits.sort(key=lambda h: h.time)

                        # Load drum stem
                        drum_wav = load_audio(wav_path, sr=16000)

                        # Pass 1: spectral screening + timing
                        print(f"  AbS (drums, pass 1) — spectral screening + timing...")
                        hits_p1, meta1 = refine_drum_hits(raw_hits, drum_wav, sr=16000, pass_num=1)
                        print(f"    Removed {meta1['n_removed']}, adjusted {meta1['n_adjusted']}")

                        # Quantize
                        bpm = detected_tempo or 120
                        hits_q = quantize_drum_hits(hits_p1, bpm, "16th")

                        # Pass 2: post-quantization verification
                        print(f"  AbS (drums, pass 2) — post-quantization verification...")
                        hits_p2, meta2 = refine_drum_hits(hits_q, drum_wav, sr=16000,
                                                           pass_num=2, bpm=bpm)
                        print(f"    Pass 2: removed {meta2['n_removed']}")
                        print(f"    Final: {len(hits_p2)} hits (was {len(raw_hits)})")

                        # Re-export MIDI with refined hits
                        new_midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
                        drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
                        for h in hits_p2:
                            gm_pitch = DRUM_GM_MAP.get(h.drum_class, 36)
                            drum_inst.notes.append(pretty_midi.Note(
                                velocity=h.velocity, pitch=gm_pitch,
                                start=h.time, end=h.time + 0.05,
                            ))
                        new_midi.instruments.append(drum_inst)
                        new_midi.write(result["midi"])

                    except Exception as e:
                        print(f"  ⚠ Drum AbS failed (keeping original): {e}")
                        import traceback; traceback.print_exc()

                # Generate MusicXML
                chord_segs_raw = result.get("chords", [])
                print(f"  DEBUG: stem={stem_name}, has_chords={bool(chord_segs_raw)}, n_chords={len(chord_segs_raw) if chord_segs_raw else 0}")
                if stem_name == "other" and chord_segs_raw:
                    # Chord stem: build directly with chord symbols + grand staff
                    try:
                        from ml_models.prod.postprocess import _build_chord_score
                        from ml_models.prod.models.base import ChordSegment
                        chord_segs = [ChordSegment(**c) if isinstance(c, dict) else c
                                      for c in result["chords"]]
                        score = _build_chord_score(chord_segs, detected_tempo, song_title)
                        xml_path = os.path.join(output_dir, f"{stem_name}.musicxml")
                        score.write("musicxml", fp=xml_path)
                        print(f"  ✓ MusicXML (chord symbols): {xml_path}")
                    except Exception as e:
                        print(f"  ⚠ Chord MusicXML failed ({e}), falling back to MIDI")
                        xml_path = midi_to_musicxml(result["midi"], output_dir, stem_name,
                                                    song_title=song_title,
                                                    tempo_bpm=detected_tempo)
                else:
                    xml_path = midi_to_musicxml(result["midi"], output_dir, stem_name,
                                                song_title=song_title,
                                                tempo_bpm=detected_tempo)
                if xml_path:
                    generated_files.append(xml_path)
                    result["xml"] = xml_path

                    # Try PDF generation — always from the MusicXML file so that
                    # the PDF matches exactly what OSMD renders from the same file.
                    pdf_path = musicxml_to_pdf(xml_path, output_dir, stem_name)

                    if not pdf_path or not os.path.exists(pdf_path):
                        # LilyPond failed: fall back via MuseScore, still using the
                        # MusicXML (never re-parse MIDI which would lose chord symbols).
                        pdf_path = generate_pdf_from_musicxml_direct(xml_path, output_dir, stem_name)

                    if pdf_path and os.path.exists(pdf_path):
                        generated_files.append(pdf_path)
                        result["pdf"] = pdf_path
            else:
                print(f"  ✗ No MIDI generated for {stem_name}")
                if result["error"]:
                    print(f"  Error: {result['error']}")

        # Step 2b: Generate full score (conductor view)
        full_score_files = {}
        try:
            from ml_models.prod.postprocess import merge_full_score
            full_score_files = merge_full_score(output_dir, song_title=song_title)
            if full_score_files:
                for fmt_path in full_score_files.values():
                    if os.path.exists(fmt_path):
                        generated_files.append(fmt_path)
                print(f"  ✓ Full score: {list(full_score_files.keys())}")
            else:
                print(f"  ⚠ Full score skipped (no stem MusicXML files)")
        except Exception as e:
            print(f"  ⚠ Full score generation failed (non-fatal): {e}")
            full_score_files = {}

        # Step 3: Create ZIP
        update_status("processing", step="packaging", progress=0.9)

        # Save ZIP inside output_dir so it's downloadable via /download/job_id/filename
        zip_path = os.path.join(output_dir, f"{job_id}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for filepath in generated_files:
                if os.path.exists(filepath):
                    arcname = os.path.relpath(filepath, output_dir)
                    zipf.write(filepath, arcname)
                    print(f"  Added to zip: {arcname}")

        # Create summary
        summary = {
            "stems": list(stems.keys()),
            "tempo": detected_tempo,
            "transcriptions": {
                name: {
                    "method": res["method"],
                    "has_midi": res["midi"] is not None,
                    "has_xml": res["xml"] is not None,
                    "has_pdf": res["pdf"] is not None,
                    "error": res["error"]
                }
                for name, res in transcription_results.items()
            }
        }

        # Add full_score to summary if generated
        if full_score_files:
            summary["transcriptions"]["full_score"] = {
                "method": "merged",
                "has_midi": "midi" in full_score_files,
                "has_xml": "musicxml" in full_score_files,
                "has_pdf": "pdf" in full_score_files,
                "error": None,
            }

        # Success
        final_status = update_status(
            "completed",
            zip_file=f"{job_id}.zip",
            files=[os.path.basename(f) for f in generated_files],
            summary=summary,
            progress=1.0
        )

        print(f"\n{'=' * 60}")
        print(f"✓ Job {job_id} completed successfully!")
        print(f"{'=' * 60}")
        print(f"Output: {zip_path}")
        print(f"Files: {len(generated_files)}")
        print(f"{'=' * 60}\n")

        return zip_path

    except Exception as e:
        error_msg = str(e)
        print(f"\n{'=' * 60}")
        print(f"✗ CRITICAL FAILURE in Job {job_id}")
        print(f"{'=' * 60}")
        print(f"Error: {error_msg}")
        traceback.print_exc()
        print(f"{'=' * 60}\n")

        update_status("failed", error=error_msg, progress=0.0)
        return None


def process_audio_sync(upload_path, job_id):
    """Synchronous wrapper."""
    return process_audio(upload_path, job_id)