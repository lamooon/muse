import os
import zipfile
import torch
import torchaudio
import pretty_midi
from music21 import converter, midi as m21midi

# --- Librosa compatibility patch (for librosa==0.8.1 with new scipy) ---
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
    if len(y) == 0:
        return 60, 0.5  # fallback

    # Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    beat_duration = 60.0 / tempo if tempo > 0 else 0.5

    # Key estimation
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    pitch_class = chroma_mean.argmax()
    root_midi = 60 + pitch_class

    return int(root_midi), float(beat_duration)


def fake_transcribe(wav_path, duration_bars=4):
    """
    Fake transcription for demo – repeated arpeggio pattern.
    Produces a few bars so score looks more realistic.
    """
    root_note, beat = guess_key_and_bpm(wav_path)
    notes = []
    bar_length = 3 * beat
    for bar in range(duration_bars):
        start_time = bar * bar_length
        notes.extend([
            {"pitch": root_note,
             "start": start_time + 0 * beat, "end": start_time + 1 * beat, "velocity": 80},
            {"pitch": root_note + 4,
             "start": start_time + 1 * beat, "end": start_time + 2 * beat, "velocity": 90},
            {"pitch": root_note + 7,
             "start": start_time + 2 * beat, "end": start_time + 3 * beat, "velocity": 100},
        ])
    return notes


def export_midi(notes, out_dir, stem_name):
    """Save fake notes as MIDI file."""
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, name=stem_name)
    for note in notes:
        instrument.notes.append(pretty_midi.Note(
            velocity=note["velocity"],
            pitch=note["pitch"],
            start=note["start"],
            end=note["end"],
        ))
    midi.instruments.append(instrument)
    midi_path = os.path.join(out_dir, f"{stem_name}.mid")
    midi.write(midi_path)
    return midi_path


def midi_to_musicxml(midi_path, out_dir, stem_name):
    """Convert MIDI → MusicXML (works without MuseScore)."""
    try:
        mf = m21midi.MidiFile()
        mf.open(midi_path)
        mf.read()
        mf.close()
        score = m21midi.translate.midiFileToStream(mf)
        xml_path = os.path.join(out_dir, f"{stem_name}.musicxml")
        score.write("musicxml", fp=xml_path)
        return xml_path
    except Exception as e:
        print(f"MusicXML export failed for {stem_name}: {e}")
        return None


def run_demucs(input_path, out_dir):
    """Separate sources with Demucs, save .wav, return dict[name->path]."""
    model = get_model("htdemucs")

    wav, sr = torchaudio.load(input_path)     # [channels, time]
    wav = wav.unsqueeze(0)                    # [1, channels, time]
    wav = (wav - wav.mean()) / (wav.std() + 1e-5)

    with torch.no_grad():
        stems_tensor = apply_model(
            model, wav, device="cpu", overlap=0.25, shifts=1,
            split=True, progress=True
        )[0]  # [stems, channels, time]

    stem_paths = {}
    for name, audio in zip(model.sources, stems_tensor):
        path = os.path.join(out_dir, f"{name}.wav")
        torchaudio.save(path, audio.cpu(), sr)
        stem_paths[name] = path
    return stem_paths


# ----------------- Main Pipeline -----------------

def process_audio(upload_path, job_id):
    output_dir = os.path.join("media", "outputs", job_id)
    os.makedirs(output_dir, exist_ok=True)

    # 1️⃣ Separation
    stems = run_demucs(upload_path, output_dir)

    # 2️⃣ Transcription each stem
    midi_paths, xml_paths = {}, {}
    for stem, wav_path in stems.items():
        notes = fake_transcribe(wav_path)
        midi_path = export_midi(notes, output_dir, stem)
        xml_path = midi_to_musicxml(midi_path, output_dir, stem)
        midi_paths[stem] = midi_path
        if xml_path:
            xml_paths[stem] = xml_path

    # 3️⃣ Package results
    zip_path = os.path.join("media", "outputs", f"{job_id}.zip")
    with zipfile.ZipFile(zip_path, "w") as zipf:
        for p in list(stems.values()) + list(midi_paths.values()) + list(xml_paths.values()):
            if p and os.path.exists(p):
                zipf.write(p, os.path.relpath(p, output_dir))

    return zip_path