"""TranscriptionEngine — pipeline orchestrator."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import os
import traceback
import numpy as np
import soundfile

from .config import PipelineConfig, DEFAULT_CONFIG, STEM_TO_INSTRUMENT
from .registry import ModelRegistry
from .models.base import TranscriptionResult
from . import features, postprocess
from . import abs as abs_pkg


# Engine uses plural instrument names ("vocals", "bass"); AbS synths are
# keyed by singular "vocal" / "bass" to match the HF weight filenames.
_ABS_INST_MAP = {"vocals": "vocal", "bass": "bass"}


@dataclass
class PipelineResult:
    eval_metrics: Optional[Dict[str, Dict[str, float]]] = None
    output_files: Dict[str, str] = field(default_factory=dict)
    per_stem_files: Dict[str, Dict[str, str]] = field(default_factory=dict)  # {stem: {format: path}}
    stem_paths: Dict[str, str] = field(default_factory=dict)
    transcription_results: Dict[str, TranscriptionResult] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)


class TranscriptionEngine:
    def __init__(self, weights_dir: str, config: PipelineConfig = None, device: str = "cpu"):
        self.config = config or DEFAULT_CONFIG
        self.config.device = device
        self.weights_dir = Path(weights_dir)
        self.registry = ModelRegistry(self.weights_dir, device)
        # DDSP synth + rhythm CNN per instrument; either may be None if the
        # checkpoint is absent — the engine then falls back to spectral-only refinement.
        self.abs_harmonic: Dict[str, Any] = {}
        self.abs_rhythm: Dict[str, Any] = {}
        for inst in ("vocal", "bass", "chords"):
            self.abs_harmonic[inst] = abs_pkg.load_harmonic_synth(inst)
            self.abs_rhythm[inst] = abs_pkg.load_rhythm_model(inst)

    def warmup(self):
        """Pre-load all configured models. Call once at startup."""
        self.registry.warmup(self.config)

    def is_model_available(self, instrument: str) -> bool:
        """Check if model weights exist for an instrument."""
        if instrument not in self.config.models:
            return False
        weights_path = self.weights_dir / self.config.models[instrument].weights_file
        return weights_path.exists()

    def transcribe(
        self,
        audio_path: str,
        stem_type: str,
        output_dir: str = ".",
        original_audio_path: str = None,
        tempo_bpm: int = None,
        hybrid: bool = False,
    ) -> dict:
        """Transcribe a single stem. Returns dict with midi_path and metadata."""
        if not self.is_model_available(stem_type):
            raise ValueError(f"No model available for {stem_type}")

        model_cfg = self.config.models[stem_type]
        model = self.registry.get(stem_type, model_cfg)

        # Load and check for silence
        wav = features.load_audio(audio_path, sr=model_cfg.sample_rate)
        rms = float(np.sqrt(np.mean(wav ** 2)))
        if rms < 1e-4:
            raise ValueError(f"Silent stem (RMS={rms:.6f})")

        # Hybrid mode: Basic Pitch onsets + MERT pitch (vocals only)
        if hybrid and hasattr(model, 'transcribe_hybrid'):
            tr = model.transcribe_hybrid(audio_path)
        else:
            tr = model.transcribe(audio_path)

        # Quantize
        bpm = tempo_bpm or 120
        out_dir = Path(output_dir)
        if stem_type == "drums":
            q_hits = postprocess.quantize_drum_hits(tr.hits or [], bpm, "16th")
            tr_q = TranscriptionResult(
                notes=tr.notes, hits=q_hits, chords=tr.chords,
                raw_predictions=tr.raw_predictions,
                stem_audio_path=audio_path, metadata=tr.metadata,
            )
        else:
            q_notes = postprocess.quantize_notes(tr.notes, bpm, self.config.quantize_grid)
            # Bass: octave correction disabled — CQT unreliable on Demucs stems
            # TODO: proper AbS with resynthesis comparison
            tr_q = TranscriptionResult(
                notes=q_notes, hits=tr.hits, chords=tr.chords,
                raw_predictions=tr.raw_predictions,
                stem_audio_path=audio_path, metadata=tr.metadata,
            )

        # Chord AbS: chroma-based refinement
        if stem_type == "chords" and tr_q.chords:
            try:
                stem_wav = features.load_audio(audio_path, sr=22050)
                tr_q.chords = abs_pkg.refine_chords(
                    tr_q.chords, stem_wav, sr=22050,
                )
            except Exception as e:
                print(f"  Chord AbS failed: {e}")

        # Export MIDI
        per_stem = postprocess.export_per_stem(
            {stem_type: tr_q}, bpm, str(out_dir), formats=["midi"],
        )
        midi_path = per_stem.get(stem_type, {}).get("midi")

        return {
            "midi_path": midi_path,
            "chords": tr_q.chords or [],
            "metadata": {
                "notes": len(tr_q.notes) if tr_q.notes else 0,
                "hits": len(tr_q.hits) if tr_q.hits else 0,
                "chords": len(tr_q.chords) if tr_q.chords else 0,
            },
        }

    def transcribe_full(
        self,
        audio_path: str,
        stem_paths: Dict[str, str],
        instruments: List[str] = None,
        output_dir: str = ".",
        output_formats: List[str] = None,
        reference_annotations: Optional[Dict[str, str]] = None,
        on_progress: Any = None,
        song_title: Optional[str] = None,
    ) -> PipelineResult:
        """Full pipeline: transcribe → AbS → quantize → pipeline AbS → export."""
        instruments = instruments or ["vocals", "bass", "drums", "chords"]
        output_formats = output_formats or ["midi", "musicxml", "pdf"]
        result = PipelineResult(stem_paths=stem_paths)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def _progress(step: str, progress: float, **kwargs):
            if on_progress:
                on_progress(step, progress, **kwargs)

        # Map Demucs stems → instruments
        instrument_audio = {}
        for demucs_stem, audio_p in stem_paths.items():
            inst = STEM_TO_INSTRUMENT.get(demucs_stem)
            if inst and inst in instruments:
                instrument_audio[inst] = audio_p



        # 1b. Optional WPE dereverberation (skip drums — percussive content)
        if self.config.dereverb_stems:
            _progress("dereverberation", 0.12)
            for inst, audio_p in instrument_audio.items():
                if inst == "drums":
                    continue
                print(f"  Dereverbing {inst}...")
                wav, file_sr = soundfile.read(audio_p)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                wav = wav.astype(np.float32)
                wav = features.dereverb_wpe(wav, file_sr)
                soundfile.write(audio_p, wav, file_sr)

        # 2. Per-stem transcription (sequential)
        available = [i for i in instrument_audio if self.is_model_available(i)]
        n_available = len(available)
        for idx, inst in enumerate(instrument_audio):
            audio_p = instrument_audio[inst]
            if not self.is_model_available(inst):
                print(f"  Skipping {inst}: weights not available")
                continue
            # Skip silent stems
            inst_sr = self.config.models[inst].sample_rate
            wav = features.load_audio(audio_p, sr=inst_sr)
            rms = np.sqrt(np.mean(wav ** 2))
            if rms < 1e-4:
                print(f"  Skipping {inst}: silent stem (RMS={rms:.6f})")
                continue
            # Progress: transcription spans 0.15 - 0.55
            stem_progress = 0.15 + 0.40 * (idx / max(n_available, 1))
            _progress(f"transcribing_{inst}", stem_progress,
                      instrument=inst, instrument_status="in_progress")
            print(f"  Transcribing {inst}...")
            try:
                model = self.registry.get(inst, self.config.models[inst])
                tr = model.transcribe(audio_p)
                tr.stem_audio_path = audio_p
                result.transcription_results[inst] = tr
                # Report success with counts
                _progress(f"transcribing_{inst}", stem_progress,
                          instrument=inst, instrument_status="completed",
                          notes=len(tr.notes) if tr.notes else 0,
                          hits=len(tr.hits) if tr.hits else 0,
                          chords=len(tr.chords) if tr.chords else 0)
            except Exception as e:
                print(f"  ✗ {inst} transcription failed: {e}")
                traceback.print_exc()
                result.errors[inst] = traceback.format_exc()
                _progress(f"transcribing_{inst}", stem_progress,
                          instrument=inst, instrument_status="failed",
                          error=str(e))
                continue

        # 3. Optional per-instrument AbS
        if self.config.abs_per_instrument:
            _progress("refining", 0.55)
            for inst, tr in list(result.transcription_results.items()):
                if inst == "drums":
                    try:
                        print(f"  AbS (drums) — spectral screening + timing...")
                        drum_wav = features.load_audio(
                            instrument_audio[inst], sr=16000,
                        )
                        refined_hits, meta = abs_pkg.refine_drum_hits(
                            tr.hits or [], drum_wav, sr=16000, pass_num=1,
                        )
                        print(f"    Removed {meta['n_removed']}, adjusted {meta['n_adjusted']}")
                        tr.hits = refined_hits
                        result.transcription_results[inst] = tr
                    except Exception as e:
                        print(f"  ✗ Drum AbS failed: {e}")
                        traceback.print_exc()
                    continue
                try:
                    abs_inst = _ABS_INST_MAP.get(inst)
                    stem_wav = features.load_audio(
                        instrument_audio[inst], sr=24000,
                    )
                    h_synth = self.abs_harmonic.get(abs_inst) if abs_inst else None
                    r_model = self.abs_rhythm.get(abs_inst) if abs_inst else None
                    if h_synth is not None or r_model is not None:
                        print(f"  AbS DSP (dual-pass) for {inst}...")
                        bpm = getattr(result, '_bpm', 120.0)
                        result.transcription_results[inst] = abs_pkg.refine_dsp(
                            tr, stem_wav, instrument=abs_inst,
                            harmonic_synth=h_synth, rhythm_model=r_model,
                            bpm=bpm,
                            max_iter_harmonic=self.config.abs_max_iter_harmonic,
                            max_iter_rhythm=self.config.abs_max_iter_rhythm,
                        )
                    else:
                        print(f"  AbS (spectral fallback) for {inst}...")
                        stem_wav_model_sr = features.load_audio(
                            instrument_audio[inst],
                            sr=self.config.models[inst].sample_rate,
                        )
                        result.transcription_results[inst] = abs_pkg.refine_per_instrument(
                            tr, stem_wav_model_sr,
                            sr=self.config.models[inst].sample_rate,
                            instrument=inst,
                            max_iter=self.config.abs_per_instrument_max_iter,
                        )
                except Exception as e:
                    print(f"  ✗ AbS failed for {inst}: {e}")
                    traceback.print_exc()
                    # Keep the unrefined transcription — don't lose it

                # Spectral post-processing: note-off trimming + octave outlier fix
                # Applied after all AbS passes. No training needed.
                try:
                    abs_inst = _ABS_INST_MAP.get(inst)
                    if abs_inst in ("bass", "vocal"):
                        stem_wav_24k = features.load_audio(
                            instrument_audio[inst], sr=24000,
                        )
                        result.transcription_results[inst] = abs_pkg.refine_spectral(
                            result.transcription_results[inst],
                            stem_wav_24k,
                            sr=24000,
                            instrument=abs_inst,
                        )
                except Exception as e:
                    print(f"  spectral post-processing skipped for {inst}: {e}")

            # 3b. Chord AbS: chroma-based refinement
            if "chords" in result.transcription_results and "chords" in instrument_audio:
                chords_tr = result.transcription_results["chords"]
                if chords_tr.chords:
                    try:
                        print(f"  AbS (chords) — chroma cosine similarity...")
                        stem_wav = features.load_audio(
                            instrument_audio["chords"], sr=22050,
                        )
                        chords_tr.chords = abs_pkg.refine_chords(
                            chords_tr.chords, stem_wav, sr=22050,
                        )
                        result.transcription_results["chords"] = chords_tr
                    except Exception as e:
                        print(f"  ✗ Chord AbS failed: {e}")
                        traceback.print_exc()

            # 3c. Stem-Informed Chord Refinement (SICR): bass + vocal → chord correction
            # Disabled by default — needs tuning (replacement_margin too aggressive)
            if False and "chords" in result.transcription_results:
                chords_tr = result.transcription_results["chords"]
                if chords_tr.chords:
                    try:
                        bass_notes = []
                        vocal_notes = []
                        if "bass" in result.transcription_results:
                            bass_notes = result.transcription_results["bass"].notes or []
                        if "vocals" in result.transcription_results:
                            vocal_notes = result.transcription_results["vocals"].notes or []
                        if bass_notes or vocal_notes:
                            chords_tr.chords = abs_pkg.refine_chords_stem_informed(
                                chords_tr.chords,
                                bass_notes=bass_notes,
                                vocal_notes=vocal_notes,
                            )
                            result.transcription_results["chords"] = chords_tr
                    except Exception as e:
                        print(f"  ✗ SICR failed: {e}")
                        traceback.print_exc()

        # 4a. Eval branch (only with reference annotations)
        if reference_annotations:
            result.eval_metrics = self._compute_eval_metrics(
                result.transcription_results, reference_annotations
            )

        # 4b-7. Output branch
        _progress("detecting_bpm", 0.65)
        original_wav = features.load_audio(audio_path, sr=22050)
        bpm = postprocess.detect_bpm(original_wav, sr=22050)
        print(f"  Detected BPM: {bpm:.0f}")

        # 5. Quantize (melodic notes + drum hits)
        _progress("quantizing", 0.70)
        quantized = {}
        for inst, tr in result.transcription_results.items():
            if inst == "drums":
                q_hits = postprocess.quantize_drum_hits(
                    tr.hits or [], bpm, "16th",
                )
                quantized[inst] = TranscriptionResult(
                    notes=tr.notes, hits=q_hits, chords=tr.chords,
                    raw_predictions=tr.raw_predictions,
                    stem_audio_path=tr.stem_audio_path,
                    metadata=tr.metadata,
                )
            else:
                q_notes = postprocess.quantize_notes(tr.notes, bpm, self.config.quantize_grid)
                # Bass: octave correction disabled — CQT unreliable on Demucs stems
                # TODO: proper AbS with resynthesis comparison
                quantized[inst] = TranscriptionResult(
                    notes=q_notes,
                    hits=tr.hits,
                    chords=tr.chords,
                    raw_predictions=tr.raw_predictions,
                    stem_audio_path=tr.stem_audio_path,
                    metadata=tr.metadata,
                )

        # 5b. Drum AbS Pass 2: post-quantization verification
        if "drums" in quantized and "drums" in instrument_audio:
            try:
                print(f"  AbS (drums, pass 2) — post-quantization verification...")
                drum_wav = features.load_audio(instrument_audio["drums"], sr=16000)
                verified_hits, meta2 = abs_pkg.refine_drum_hits(
                    quantized["drums"].hits or [], drum_wav,
                    sr=16000, pass_num=2, bpm=bpm, grid="16th",
                )
                print(f"    Pass 2: removed {meta2['n_removed']}")
                quantized["drums"] = TranscriptionResult(
                    notes=quantized["drums"].notes,
                    hits=verified_hits,
                    chords=quantized["drums"].chords,
                    raw_predictions=quantized["drums"].raw_predictions,
                    stem_audio_path=quantized["drums"].stem_audio_path,
                    metadata=quantized["drums"].metadata,
                )
            except Exception as e:
                print(f"  ✗ Drum AbS pass 2 failed: {e}")
                traceback.print_exc()

        # 6. Pipeline AbS (mandatory)
        if self.config.abs_pipeline and len(quantized) > 0:
            _progress("pipeline_abs", 0.75)
            original_wav_24k = features.load_audio(audio_path, sr=24000)
            print(f"  AbS (pipeline-level)...")
            quantized = abs_pkg.refine_pipeline(
                quantized, original_wav_24k, sr=24000,
                bpm=bpm, grid=self.config.quantize_grid,
                max_iter=self.config.abs_pipeline_max_iter,
            )

        # 7. Export — per-stem files ({stem}.mid, {stem}.musicxml, {stem}.pdf)
        _progress("exporting", 0.85)
        result.per_stem_files = postprocess.export_per_stem(
            quantized, bpm, str(out_dir), formats=output_formats,
            song_title=song_title,
        )
        for stem, files in result.per_stem_files.items():
            for fmt, fpath in files.items():
                print(f"  Exported {stem}.{fmt}: {fpath}")

        # Also export combined MIDI for convenience
        if "midi" in output_formats and quantized:
            combined_midi = str(out_dir / "transcription.mid")
            postprocess.notes_to_midi(quantized, bpm, combined_midi)
            result.output_files["midi"] = combined_midi

        return result

    def _compute_eval_metrics(self, results, reference_annotations):
        """Compute mir_eval metrics. Only called when reference annotations provided."""
        try:
            import mir_eval
        except ImportError:
            print("  mir_eval not installed, skipping eval")
            return None
        metrics = {}
        for inst, ref_path in reference_annotations.items():
            if inst not in results:
                continue
            # Load reference, compute F1 — implementation deferred to eval-specific code
            metrics[inst] = {"note_f1": 0.0, "onset_f1": 0.0}
        return metrics
