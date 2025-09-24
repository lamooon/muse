import os
import zipfile
import torch
import torchaudio
import pretty_midi
from music21 import converter

# --- Librosa compatibility patch (for librosa==0.8.1 with newer scipy) ---
import scipy.signal as signal
if not hasattr(signal, "hann"):
    from scipy.signal import windows
    signal.hann = windows.hann

import librosa

from demucs.pretrained import get_model
from demucs.apply import apply_model


# ----------------- Helpers -----------------

def guess_key_and_bpm(path):
    """
    Estimate root pitch and beat duration from audio.
    Returns (root_midi, beat_duration_seconds).
    """
    y, sr = librosa.load(path, sr=None, mono=True)

    # BPM
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    beat_duration = 60.0 / tempo if tempo > 0 else 0.5  # fallback ~120 bpm

    # Key estimation
    if len(y) == 0:
        return 60, 0.5  # fallback to middle C

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    pitch_class = chroma_mean.argmax()
    root_midi = 60 + pitch_class

    return int(root_midi), float(beat_duration)


def fake_transcribe(wav_path):
    """
    Generate a fake transcription matched to the file's key and bpm.
    Returns a list of note dicts for MIDI building.
    """
    root_note, beat = guess_key_and_bpm(wav_path)

    notes = [
        {"pitch": root_note,     "start": 0.0,      "end": beat,       "velocity": 80},
        {"pitch": root_note + 4, "start": beat,     "end": 2 * beat,   "velocity": 90},
        {"pitch": root_note + 7, "start": 2 * beat, "end": 3 * beat,   "velocity": 100},
    ]
    return notes


# ----------------- Main Pipeline -----------------

def process_audio(upload_path, job_id):
    output_dir = os.path.join("media", "outputs", job_id)
    os.makedirs(output_dir, exist_ok=True)

    # 1️⃣ Demucs separation
    model = get_model('htdemucs')
    wav, sr = torchaudio.load(upload_path)      # [channels, time]
    wav = wav.unsqueeze(0)                      # [1, channels, time]
    wav = (wav - wav.mean()) / (wav.std() + 1e-5)

    with torch.no_grad():
        stems_tensor = apply_model(
            model, wav, device='cpu', overlap=0.25, shifts=1,
            split=True, progress=True
        )[0]  # -> [stems, channels, time]

    stem_names = model.sources  # ['drums', 'bass', 'other', 'vocals']
    stem_paths = {}
    for name, audio in zip(stem_names, stems_tensor):
        path = os.path.join(output_dir, f"{name}.wav")
        torchaudio.save(path, audio.cpu(), sr)
        stem_paths[name] = path

    # 2️⃣ Fake transcription
    midi_paths, pdf_paths = {}, {}
    for stem_name, wav_path in stem_paths.items():
        notes = fake_transcribe(wav_path)

        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0, name=stem_name)
        for note in notes:
            instrument.notes.append(pretty_midi.Note(
                velocity=note['velocity'],
                pitch=note['pitch'],
                start=note['start'],
                end=note['end']
            ))
        midi.instruments.append(instrument)

        midi_path = os.path.join(output_dir, f"{stem_name}.mid")
        midi.write(midi_path)
        midi_paths[stem_name] = midi_path

        # Convert MIDI → PDF if MuseScore is available
        try:
            score = converter.parse(midi_path)
            pdf_path = os.path.join(output_dir, f"{stem_name}.pdf")
            score.write('musicxml.pdf', fp=pdf_path)
            pdf_paths[stem_name] = pdf_path
        except Exception as e:
            print(f"Skipping PDF export for {stem_name}: {e}")

    # 3️⃣ Package results
    zip_path = os.path.join("media", "outputs", f"{job_id}.zip")
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for p in list(stem_paths.values()) + list(midi_paths.values()) + list(pdf_paths.values()):
            if os.path.exists(p):
                zipf.write(p, os.path.relpath(p, output_dir))

    return zip_path