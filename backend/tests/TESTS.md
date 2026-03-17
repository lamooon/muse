# Muse Backend — Test Suite

Standalone test suite for the Muse backend. All tests live in `backend/tests/` and can be run independently from the main application.

## Prerequisites

Tests use the same Python environment as the backend. Make sure you have dependencies installed:

```bash
cd backend
pip install -r requirements.txt
pip install pytest
```

No model weights, audio files, or running server required — tests use synthetic audio and mocked heavy dependencies.

## Running Tests

### Run everything

```bash
cd backend
python -m pytest tests/ -v
```

### Run a single test file

```bash
python -m pytest tests/test_api.py -v          # API endpoint tests
python -m pytest tests/test_pipeline.py -v      # Processing pipeline tests
python -m pytest tests/test_models.py -v        # ML model architecture tests
python -m pytest tests/test_post_process.py -v  # Post-processing utility tests
```

### Run a specific test class or method

```bash
python -m pytest tests/test_api.py::TestUploadEndpoint -v
python -m pytest tests/test_models.py::TestBassModel::test_output_shape -v
```

### Useful flags

| Flag | Purpose |
|------|---------|
| `-v` | Verbose output (show each test name) |
| `-s` | Show print statements (don't capture stdout) |
| `-x` | Stop on first failure |
| `--tb=short` | Shorter traceback |
| `-k "keyword"` | Run only tests matching keyword |

## Test Files

### `conftest.py` — Shared Fixtures

Provides reusable fixtures for all test files:

| Fixture | Description |
|---------|-------------|
| `tmp_dir` | Fresh temp directory, auto-cleaned after test |
| `sine_wav` | 2s mono 440 Hz WAV file |
| `silent_wav` | 2s all-zeros WAV file |
| `stereo_wav` | 2s stereo WAV file |
| `long_sine_wav` | 5s mono 220 Hz WAV file |
| `fake_job_dir` | Pre-populated job directory with status.json and dummy MIDI |
| `dummy_midi_bytes` | Minimal MIDI header bytes |

### `test_api.py` — API Endpoint Tests (15 tests)

Tests the Django REST API endpoints using the DRF test client.

**TestUploadEndpoint**
- `test_upload_no_file_returns_400` — Missing file field
- `test_upload_invalid_extension_returns_400` — Unsupported format (.m4a)
- `test_upload_ogg_rejected` — OGG format blocked
- `test_upload_valid_wav_returns_202` — Successful upload flow
- `test_upload_creates_job_directory` — File saved to disk
- `test_upload_flac_accepted` — FLAC extension allowed

**TestStatusEndpoint**
- `test_status_unknown_job_returns_404` — Nonexistent job
- `test_status_completed_job_returns_json` — Returns status.json contents
- `test_status_processing_job_without_status_file` — Job exists but still processing

**TestDownloadEndpoint**
- `test_download_nonexistent_file_returns_404` — Missing file
- `test_download_existing_file` — Returns file with correct MIME type
- `test_download_directory_traversal_blocked` — Path traversal attack blocked
- `test_download_inline_disposition` — CSP headers set for iframe
- `test_download_nonexistent_job_returns_404` — Missing job directory

### `test_pipeline.py` — Processing Pipeline Tests (9 tests)

Tests the audio processing pipeline from `api/tasks.py`. Heavy dependencies (Demucs, model inference) are mocked.

**TestValidateAudioFile**
- `test_valid_wav` — Normal file passes
- `test_nonexistent_file` — Missing file fails
- `test_silent_wav_still_valid` — Silent audio warns but passes
- `test_stereo_wav_valid` — Stereo accepted
- `test_oversized_file_rejected` — >500 MB rejected
- `test_corrupted_file_rejected` — Garbage bytes rejected

**TestTranscribeStem**
- `test_no_methods_available` — No MIDI when no models available
- `test_custom_model_success` — Custom model path used
- `test_fallback_to_basic_pitch` — Falls back when custom model fails
- `test_both_methods_fail` — Error info preserved

**TestMidiToMusicXml**
- `test_invalid_midi_returns_none` — Garbage file handled gracefully

**TestProcessAudioPipeline**
- `test_pipeline_creates_status_and_zip` — Full pipeline produces outputs
- `test_pipeline_invalid_audio_fails` — Fails gracefully with bad input
- `test_pipeline_handles_transcription_failure` — Completes even if all stems fail

### `test_models.py` — ML Model Architecture Tests (12 tests)

Tests model forward-pass shapes using random tensors. No weights needed.

**TestBassModel**
- `test_output_shape` — Correct (B, T//4, 40) output
- `test_single_frame` — Minimum time dimension
- `test_deterministic_in_eval` — Reproducible in eval mode
- `test_parameter_count` — Reasonable param count

**TestVocalModel**
- `test_output_shapes` — Correct pitch (B, T, 48) and voiced (B, T, 1)
- `test_custom_pitch_bins` — Respects custom config
- `test_deterministic_in_eval` — Reproducible
- `test_parameter_count` — Larger than bass model

**TestConvBlock / TestResidualBlock / TestVocalEncoder**
- Shape preservation, ReLU activation, skip connections

### `test_post_process.py` — Post-Processing Tests (14 tests)

Tests quantization, feature extraction, and comparison utilities.

**TestExtractNotes**
- `test_single_clear_onset` — One peak → one note
- `test_no_onsets_returns_empty` — Zeros → no notes
- `test_multiple_pitches` — Polyphonic detection

**TestQuantizeNotes**
- `test_snap_to_grid` — Times snap to nearest grid
- `test_minimum_duration` — At least one grid unit
- `test_preserves_pitch_and_velocity` — Unchanged by quantization

**TestDrumHits**
- `test_extract_clear_hit` — Single drum hit detected
- `test_no_hits_below_threshold` — Weak signals filtered
- `test_quantize_drum_hits` — Hits snap to grid

**TestDrumMidiMapping**
- `test_known_mappings` — All 9 classes → correct GM MIDI
- `test_unknown_class_defaults_to_kick` — Fallback to 36

**TestMidiFeatures**
- `test_note_count` — Correct count
- `test_onsets_sorted` — Sorted order
- `test_empty_midi` — Handles empty input

**TestCompareFeatures**
- `test_perfect_match` — Identical features → 1.0 scores
- `test_no_overlap` — Disjoint features → 0.0 scores
- `test_empty_midi_onsets` — Empty input handled gracefully

## Architecture

```
backend/tests/
├── __init__.py
├── conftest.py            # Shared fixtures (synthetic audio, temp dirs)
├── test_api.py            # Django REST API endpoint tests
├── test_pipeline.py       # Audio processing pipeline tests
├── test_models.py         # ML model architecture tests
├── test_post_process.py   # Post-processing utility tests
└── TESTS.md               # This file
```

All tests generate synthetic audio on-the-fly (sine waves, silence) and clean up temp files automatically. No real audio samples or model checkpoints are needed.
