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

def transcribe_with_custom_model(audio_path, output_dir, stem_name, device='cpu'):
    """
    Transcribe using custom trained models.
    FIXED with proper error handling and validation.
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
        'other': None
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
            output_dir=output_dir
        )

        midi_path = result.get('midi_path')
        metadata = result.get('metadata', {})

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

def transcribe_stem(stem_path: str, stem_name: str, output_dir: str, device='cpu') -> dict:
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

    # Try custom model first
    if HAS_CUSTOM_MODELS:
        try:
            midi_result = transcribe_with_custom_model(stem_path, output_dir, stem_name, device)
            if midi_result and os.path.exists(midi_result):
                result["midi"] = midi_result
                result["method"] = "custom_model"
                return result
        except Exception as e:
            print(f"Custom model failed: {e}")
            result["error"] = f"custom_model: {str(e)}"

    # Fallback to BasicPitch
    if HAS_BASIC_PITCH:
        try:
            midi_result = transcribe_with_basic_pitch(stem_path, output_dir, stem_name)
            if midi_result and os.path.exists(midi_result):
                result["midi"] = midi_result
                result["method"] = "basic_pitch"
                return result
        except Exception as e:
            print(f"BasicPitch failed: {e}")
            if result["error"]:
                result["error"] += f"; basic_pitch: {str(e)}"
            else:
                result["error"] = f"basic_pitch: {str(e)}"

    print(f"[Transcription] ✗ No method succeeded for {stem_name}")
    return result


# ============================================================
# EXPORT UTILITIES
# ============================================================

def midi_to_musicxml(midi_path, output_dir, stem_name):
    """Convert MIDI to MusicXML using music21."""
    try:
        from music21 import midi as m21midi

        print(f"  Converting {stem_name} to MusicXML...")

        mf = m21midi.MidiFile()
        mf.open(midi_path)
        mf.read()
        mf.close()

        score = m21midi.translate.midiFileToStream(mf)
        xml_path = os.path.join(output_dir, f"{stem_name}.musicxml")
        score.write("musicxml", fp=xml_path)

        print(f"  ✓ MusicXML: {xml_path}")
        return xml_path

    except Exception as e:
        print(f"  ✗ MusicXML export failed for {stem_name}: {e}")
        return None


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
        """Update job status file."""
        status_data = {"status": status, **kwargs}
        with open(status_file, 'w') as f:
            json.dump(status_data, f, indent=2)
        return status_data

    try:
        update_status("processing", step="initializing")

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

            result = transcribe_stem(wav_path, stem_name, output_dir, device=device)
            transcription_results[stem_name] = result

            if result["midi"] and os.path.exists(result["midi"]):
                generated_files.append(result["midi"])
                print(f"  ✓ MIDI: {result['midi']} (via {result['method']})")

                # Generate MusicXML
                xml_path = midi_to_musicxml(result["midi"], output_dir, stem_name)
                if xml_path:
                    generated_files.append(xml_path)
                    result["xml"] = xml_path

                    # Try PDF generation
                    pdf_path = musicxml_to_pdf(xml_path, output_dir, stem_name)

                    if not pdf_path or not os.path.exists(pdf_path):
                        pdf_path = generate_pdf_from_midi_direct(result["midi"], output_dir, stem_name)

                    if pdf_path and os.path.exists(pdf_path):
                        generated_files.append(pdf_path)
                        result["pdf"] = pdf_path
            else:
                print(f"  ✗ No MIDI generated for {stem_name}")
                if result["error"]:
                    print(f"  Error: {result['error']}")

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