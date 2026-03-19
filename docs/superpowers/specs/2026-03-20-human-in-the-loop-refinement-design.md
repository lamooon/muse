# Human-in-the-Loop Refinement System — Design Spec

**Date:** 2026-03-20
**Status:** Approved
**Approach:** Hybrid MIDI-based editor + OSMD read-only display

## Overview

A correction pipeline where users edit transcription results, the system collects corrections, and accumulated corrections feed into offline model fine-tuning. The demo app handles collection; actual fine-tuning runs on the GPU farm for the FYP report.

### Industry Context

This follows established Human-in-the-Loop (HITL) patterns used by Spotify, Google Magenta, and speech-to-text systems (Whisper, Google STT). Corrections are batched (not single-correction retraining) to avoid catastrophic forgetting.

## Architecture

### Data Flow

```
[Upload & Transcribe (existing)]
         │
         ▼
  Original MIDI per stem (source of truth)
         │
    ┌────┴────┐
    ▼         ▼
 OSMD Score   Note List Panel
 (read-only   (editable: pitch,
  display)     time, duration,
               add/delete)
    ▲         │
    └────┬────┘
         │ edit triggers MIDI rebuild
         ▼
  Corrected MIDI (new source of truth)
         │
    ┌────┴─────────────┐
    ▼                  ▼
 Re-render OSMD    Download gives
 (via MusicXML)    corrected version
         │
         ▼
  "Submit Corrections" button
         │
    ┌────┴────┐
    ▼         ▼
 Store original   Store corrected
 notes (JSON)     notes (JSON)
         │
         ▼
  Backend: /api/corrections/
  Accumulates per-instrument
         │
         ▼
  When total >= 10:
  Flag "ready for fine-tuning"
  (actual training done offline on GPU farm)
```

### Key Principle

MIDI is the single source of truth. The in-memory `@tonejs/midi` object is the runtime source of truth. Edits modify the note array → rebuild MIDI blob client-side → POST to backend for MusicXML conversion → re-render OSMD. The score always reflects the current state of the notes.

### MIDI ↔ MusicXML Conversion

MusicXML generation happens on the **backend** via the existing `music21` pipeline (`midi_to_musicxml()` in `tasks.py`). The frontend cannot do this conversion (no JS library available).

**Edit → re-render flow:**
1. User edits note in the note list panel
2. Frontend updates in-memory `@tonejs/midi` object
3. Frontend debounces (300ms after last edit) then POSTs the MIDI blob to `POST /api/convert/midi-to-xml/`
4. Backend converts via `music21`, returns MusicXML string
5. Frontend loads MusicXML into OSMD and re-renders

This round-trip adds ~200-500ms latency per edit batch, acceptable for a correction workflow (not real-time performance).

### Stem Naming Convention

Demucs outputs `vocals`, `bass`, `drums`, `other`. The correction system uses the same names. All API endpoints, storage, and the note list panel use these exact stem names consistently.

### Assumptions

- Single-user system; concurrent writes to correction storage are not handled
- "other" stem is excluded from corrections (no transcription model exists for it)

## Frontend — Editor UI

### Layout

```
┌─────────────────────────────────────────────────────┐
│  Navigation Bar                                      │
├──────────────┬──────────────────────┬───────────────┤
│              │                      │               │
│  Upload &    │   Score Viewer       │  Note List    │
│  Audio       │   (OSMD, read-only)  │  Panel        │
│  Player      │                      │               │
│              │   ┃ ← playhead       │  [note rows   │
│  Stem        │   ♩ ♩ ♩ ♩ ♩ ♩       │   with edit   │
│  Selector    │                      │   controls]   │
│              │                      │               │
│  Tempo:      │                      │  [+ Add]      │
│  [130] BPM   │                      │               │
│  (auto/manual)                      │  [Submit      │
│              │                      │  Corrections] │
│  Audio:      │                      │               │
│  ○ Stem      │                      │               │
│  ○ MIDI synth│                      │               │
├──────────────┴──────────────────────┴───────────────┤
│  Audio waveform / transport controls                 │
└─────────────────────────────────────────────────────┘
```

### Edit Mode

Toggle between view-only and editable state. In edit mode:

- Note list panel becomes interactive
- Clicking on OSMD score adds a note
- Playhead remains functional for reference

### Editing Controls

| Field | Control | Details |
|---|---|---|
| **Pitch** | Drag up/down on note in list | Snaps to semitones, shows note name live (e.g., C4 → D4). Constrained to instrument range (bass: E1–G4, vocal: C2–C6). **Drums:** pitch drag is replaced by a drum class dropdown (Kick, Snare, Hi-Hat, Tom, Cymbal — 5 classes matching drum model v2.2). |
| **Duration** | Dropdown | Whole, half, quarter, 8th, 16th, dotted variants. Frontend converts to/from seconds using tempo before submission. Internally all durations stored in seconds. |
| **Start time** | Beat position + ± nudge | Displayed as "Bar N, Beat M". Nudge buttons shift ± 1 sixteenth note (smallest subdivision). |
| **Add note** | Click on OSMD score (edit mode only) | Uses X-coordinate to determine time position via OSMD `GraphicalStaffEntry` iteration. Default pitch: middle of the instrument's range (bass: B2/MIDI 47, vocal: E3/MIDI 52, drums: Kick). Default duration: 8th note. User adjusts in note list. |
| **Delete** | Trash icon per note | Removes the note from the list and MIDI. |
| **Velocity** | Not editable | Fixed at 80 for all rebuilt MIDI notes. Models don't predict velocity. |

### Playhead

- Green vertical line (`position: absolute`, animated with `requestAnimationFrame`)
- Overlaid on OSMD container, independent of OSMD's built-in cursor
- Synced to audio playback current time
- Replaces the broken OSMD cursor implementation

### Audio Playback Toggle

- **Stem audio** — separated stem from Demucs (what currently plays)
- **MIDI synthesis** — FluidSynth renders the current (possibly corrected) MIDI to WAV on the backend

Toggle lets user compare "what the instrument actually sounds like" vs "what the transcription says". Useful for spotting missed notes and wrong pitches.

### Tempo

- Auto-detection via `librosa.beat.beat_track()` exists but is **unreliable in practice** — often gives wrong BPM
- User manual input is the primary method; auto-detect is shown as a suggestion the user can accept or override
- If neither is provided, falls back to 120 BPM
- Tempo drives musical-value ↔ seconds conversion in the editor (display only — internally all times in seconds)

### OSMD Interaction (Read-Only)

OSMD is strictly a renderer — no editing API exists:
- Pitch is read-only, no add/remove notes API, no drag support
- Click-to-add uses X-coordinate only: iterate `GraphicalStaffEntries` to find nearest time position (not `GetNearestNote()` which is unreliable at non-1.0 zoom). This is a coordinate heuristic with a tolerance threshold.
- Note highlighting: when a note is selected in the list, find matching `GraphicalStaffEntry` by timestamp, then color its SVG element (no re-render needed)
- Structural edits (add/delete/modify) trigger: update `@tonejs/midi` → POST to backend for MusicXML → `osmd.load()` + `osmd.render()`. Debounced at 300ms after last edit to avoid lag.
- Edit mode is a toggle: when off, OSMD click does nothing. When on, clicking the score adds a note.

### Cleanup

- Remove duplicate `ScorePlayer.tsx` (keep `score-player.tsx`)
- Replace broken OSMD cursor with custom CSS playhead

## Backend

### New API Endpoints (3 total)

#### `POST /api/corrections/`

Submit a correction for a stem. Returns correction ID + accumulated counts (eliminates need for a separate status endpoint).

**Request:**
```json
{
  "job_id": "abc123",
  "stem": "bass",   // Demucs names: "bass", "vocals", "drums"
  "tempo_bpm": 130,
  "original_notes": [
    {"pitch": 40, "start": 0.5, "duration": 0.3},
    {"pitch": 43, "start": 1.0, "duration": 0.5}
  ],
  "corrected_notes": [
    {"pitch": 42, "start": 0.5, "duration": 0.3},
    {"pitch": 43, "start": 1.0, "duration": 0.5},
    {"pitch": 45, "start": 1.8, "duration": 0.25}
  ],
  "audio_hash": "sha256..."
}
```

**Response:** `201 Created`
```json
{
  "correction_id": "corr_007",
  "counts": {"bass": 4, "vocals": 2, "drums": 4},
  "total": 10,
  "ready_for_training": true
}
```

#### `POST /api/corrections/export/`

Exports accumulated corrections as a training-ready dataset for GPU farm.

**Response:** ZIP file containing:
```
corrections_export/
├── bass/
│   ├── sample_001/
│   │   ├── audio.wav          ← separated stem from Demucs
│   │   ├── original.json      ← model prediction
│   │   └── corrected.json     ← user correction
│   └── ...
├── vocals/
├── drums/
└── manifest.json              ← metadata, counts, audio hashes
```

#### `POST /api/midi/convert?format=xml|wav`

Unified MIDI conversion endpoint. Accepts a MIDI blob, returns either MusicXML or synthesized WAV depending on the `format` query parameter.

**Request:** MIDI file as binary body (`Content-Type: audio/midi`)

**Response (format=xml):** MusicXML string (`Content-Type: application/xml`)
- Uses existing `music21` pipeline (`midi_to_musicxml()`)
- Called by frontend after each debounced edit batch (300ms)

**Response (format=wav):** WAV audio (`Content-Type: audio/wav`)
- Uses `subprocess.run(["fluidsynth", "-ni", "/usr/share/sounds/sf2/FluidR3_GM.sf2", input.mid, "-F", output.wav])`
- Frontend sends current (possibly corrected) MIDI blob from in-memory `@tonejs/midi`
- Response cached on frontend until next edit; loading indicator shown during rendering (~2-5s for 3-min song)
- No `pyfluidsynth` dependency — uses `fluidsynth` binary already in Docker image

### Storage

File-based JSON, consistent with existing `status.json` approach:

```
media/corrections/
├── correction_001.json
├── correction_002.json
├── ...
└── index.json   ← counts per instrument, timestamps, threshold status
```

Each correction file stores: original notes, corrected notes, stem type, job ID, audio hash (links to source audio for fine-tuning), tempo, and timestamp.

### Threshold

10 total corrections across all instruments triggers "ready for training" flag. Distribution can be uneven (e.g., 4 bass + 2 vocals + 4 drums).

### Edge Cases

- **Empty transcription (0 notes):** Note list shows empty state with "Add note" button only. Submitting corrections on an empty original is valid and valuable (model missed everything).
- **No changes made:** "Submit Corrections" button is disabled until at least one edit/add/delete is made. Frontend compares original vs current note arrays.
- **Long songs (1000+ notes):** Note list panel uses virtualized scrolling (`react-window` or similar) for performance.
- **Tempo override:** Changing tempo only affects the musical-value display in the editor (e.g., "quarter note" label). It does not retroactively change note start times or durations in seconds. The submitted tempo is stored with the correction for the fine-tuning pipeline.
- **Export with missing audio:** If a job's Demucs stem audio has been cleaned up, the export endpoint skips that correction with a warning in `manifest.json`. The audio hash allows the fine-tuning pipeline to detect missing files.

## Fine-Tuning Pipeline (Offline, GPU Farm)

Not in the demo app. For FYP report only.

### Export Format

Corrections exported via `/api/corrections/export/` produce a directory per instrument with paired audio + label files.

### Integration with Existing Training Pipelines

Corrected notes become ground truth labels:

- **Bass** — corrected notes → onset/frame label matrices (same format as Slakh ground truth). Mixed into existing V4 training data.
- **Vocal** — corrected notes → pitch/voiced label sequences. Mixed with MIR-ST500/DALI data.
- **Drums** — corrected hits → onset label matrices per class. Mixed with E-GMD/IDMT/Slakh data.

### Training Strategy

- Fine-tune from current checkpoint, NOT from scratch
- Corrections mixed into existing training data (not used alone — too few samples would cause catastrophic forgetting)
- Corrections oversampled (e.g., 5x) so the model pays attention despite being a tiny fraction of total data
- One fine-tuning run per instrument that has corrections
- Compare metrics before/after on held-out set to demonstrate improvement

### For the FYP Report

Run one fine-tuning cycle per instrument with corrections. Show:
1. Correction collection pipeline works end-to-end
2. Before/after metrics on held-out data
3. Even marginal improvement proves the concept
4. Describe scaling path (more corrections → more improvement)

## Technical Constraints

### OSMD Limitations (confirmed via documentation research)

| Capability | Status |
|---|---|
| Click to identify note | Partial — `GetNearestNote()` with manual coordinate conversion |
| Change note color | Yes — instant via SVG, no re-render |
| Change note pitch | No — `Pitch` is read-only |
| Change note duration | Partial — requires full re-render |
| Add/remove notes | No — no API exists |
| Built-in editing mode | No — explicitly out of scope for OSMD |
| Cursor jump to position | No — sequential only, workaround needed |
| Overlay custom SVG/HTML | Yes — `DrawOverlayLine()` + direct SVG access |
| Note bounding boxes | Yes — `boundingBox.absolutePosition` |

This is why the note list panel is the editing surface, not OSMD itself.

### Existing Issues to Fix

1. Broken OSMD cursor in `score-player.tsx` — timing mismatch, no chord handling
2. Duplicate `ScorePlayer.tsx` file — remove it
3. No MIDI synthesis playback — need FluidSynth endpoint

## Decisions Log

| Decision | Choice | Rationale |
|---|---|---|
| Editing granularity | Note-level (pitch, time, duration) | Maps directly to model outputs |
| Editing surface | Note list panel (not OSMD) | OSMD is read-only renderer |
| Pitch editing | Drag up/down, snap to semitones | More intuitive than dropdown |
| Duration editing | Dropdown (musical note values) | Converted via tempo |
| Add note | Click on OSMD score → 8th note at X position | X-coordinate for time, user drags pitch |
| Delete | Trash icon per note | Clear, direct |
| Download | Corrected version (original stored internally) | Clean UX, original kept for training signal |
| Playhead | CSS-animated green vertical line | Independent of OSMD cursor (which is broken) |
| Audio toggle | Stem audio vs MIDI synthesis | Compare real vs transcribed |
| Tempo | User input primary, auto-detect unreliable | librosa beat_track often wrong in practice; show as suggestion only |
| Correction trigger | 10 total across all instruments | Simple, easy to explain |
| Fine-tuning location | Offline on GPU farm | Not in Docker demo |
| Velocity | Fixed at 80, not editable | Models don't predict it |
| Correction storage | File-based JSON | Consistent with existing approach |
| MIDI conversion | Unified `POST /api/midi/convert?format=xml\|wav` | Consolidates MusicXML (music21) and WAV (FluidSynth) into one endpoint |
| Stem names | Demucs names (vocals, bass, drums) | Consistent across all endpoints |
| "other" stem | Excluded from corrections | No transcription model exists |
| Drum editing | Class dropdown (not pitch drag) | 5 classes: Kick, Snare, Hi-Hat, Tom, Cymbal |
| OSMD re-render | Debounced 300ms | Avoids lag during rapid edits |
| Add-note default pitch | Middle of instrument range | Bass: B2, Vocal: E3, Drums: Kick |
| Nudge subdivision | 16th note | Smallest practical grid |
