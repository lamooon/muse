# Muse API Reference

## Base URL

```
http://localhost:8000
```

Configurable via `NEXT_PUBLIC_API_URL` environment variable.

---

## Endpoints

### 1. Upload Audio File

```
POST /api/upload/
```

Uploads an audio file and starts the transcription pipeline.

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` — audio file (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`)
- Max size: 500MB
- Max duration: 30 minutes

**Response (200):**
```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "task_id": "celery-task-id-or-null",
  "status": "queued"
}
```

**Error (400):**
```json
{
  "error": "No file uploaded"
}
```

---

### 2. Check Job Status

```
GET /api/status/<job_id>/
```

Polls the processing status of a transcription job.

**Response (200 — Processing):**
```json
{
  "status": "processing",
  "step": "Separating audio stems...",
  "progress": 45
}
```

**Response (200 — Completed):**
```json
{
  "status": "completed",
  "summary": {
    "transcriptions": {
      "vocals": {
        "has_midi": true,
        "has_xml": true,
        "has_pdf": true
      },
      "bass": {
        "has_midi": true,
        "has_xml": true,
        "has_pdf": true
      },
      "drums": {
        "has_midi": true,
        "has_xml": false,
        "has_pdf": false
      },
      "other": {
        "has_midi": true,
        "has_xml": true,
        "has_pdf": true
      }
    }
  }
}
```

**Response (200 — Error):**
```json
{
  "status": "error",
  "error": "Processing failed: description of error"
}
```

---

### 3. Download Result File

```
GET /api/download/<job_id>/<filename>
```

Downloads a specific output file from a completed job.

**Path Parameters:**
- `job_id` — UUID of the transcription job
- `filename` — Name of the file to download

**Query Parameters:**
- `disposition` — `inline` (view in browser) or `attachment` (download). Default: `attachment`

**Available files per stem:**
| File | Content-Type | Description |
|------|-------------|-------------|
| `<stem>.wav` | `audio/wav` | Separated audio stem |
| `<stem>.mid` | `audio/midi` | MIDI transcription |
| `<stem>.musicxml` | `application/xml` | MusicXML score |
| `<stem>.pdf` | `application/pdf` | PDF sheet music |
| `<job_id>.zip` | `application/zip` | All results bundled |

**Stems:** `vocals`, `bass`, `drums`, `other`

**Example:**
```
GET /api/download/a1b2c3d4/vocals.mid
GET /api/download/a1b2c3d4/bass.pdf?disposition=inline
GET /api/download/a1b2c3d4/a1b2c3d4.zip
```

---

## Processing Pipeline

1. **Upload** — File saved, job directory created
2. **Separation** — Demucs splits audio into 4 stems (vocals, bass, drums, other)
3. **Transcription** — Each stem transcribed using custom ML models (with BasicPitch fallback)
4. **Export** — MIDI → MusicXML → PDF conversion
5. **Packaging** — All results bundled into ZIP

## Frontend Integration

The frontend connects to the backend via `TranscriptionAPI` client in `frontend/src/lib/transcription-api.ts`:

```typescript
// Upload
const { job_id } = await TranscriptionAPI.upload(file);

// Poll (every 3 seconds)
const result = await TranscriptionAPI.pollStatus(job_id, filename);

// Download
await TranscriptionAPI.downloadFile(url, filename);
```
