import type { EditableNote, NoteEdit } from "./note-utils";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// ---------------------------------------------------------------------------
// Wire-format types (backend ↔ frontend boundary)
// ---------------------------------------------------------------------------

interface WireNote {
  start: number;
  end: number;
  pitch: number;
  velocity: number;
}

interface WireEdit {
  type: "add" | "modify" | "delete";
  original?: WireNote;
  edited?: WireNote;
}

interface SaveCorrectionsResponse {
  saved: boolean;
  total_corrections: number;
  job_id: string;
  stem: string;
}

interface ExportCorrectedResponse {
  midi: string;
  musicxml: string;
  pdf: string;
  full_score?: { midi?: string; musicxml?: string; pdf?: string };
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

function noteToWire(note: EditableNote): WireNote {
  return {
    start: note.startTime,
    end: note.endTime,
    pitch: note.pitch,
    velocity: note.velocity,
  };
}

function editToWire(edit: NoteEdit): WireEdit {
  return {
    type: edit.type,
    ...(edit.original !== undefined && { original: noteToWire(edit.original) }),
    ...(edit.edited !== undefined && { edited: noteToWire(edit.edited) }),
  };
}

function toAbsoluteApiUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl)) {
    return pathOrUrl;
  }
  if (pathOrUrl.startsWith("/")) {
    return `${API_URL}${pathOrUrl}`;
  }
  return `${API_URL}/${pathOrUrl}`;
}

// ---------------------------------------------------------------------------
// Public API functions
// ---------------------------------------------------------------------------

/**
 * Persist a batch of NoteEdits for a specific stem to the backend.
 *
 * POST /api/jobs/{jobId}/corrections/
 */
export async function saveCorrections(
  jobId: string,
  stem: string,
  edits: NoteEdit[]
): Promise<SaveCorrectionsResponse> {
  const body = {
    stem,
    edits: edits.map(editToWire),
  };

  const res = await fetch(`${API_URL}/api/jobs/${jobId}/corrections/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`saveCorrections failed (${res.status}): ${text}`);
  }

  return res.json() as Promise<SaveCorrectionsResponse>;
}

/**
 * Fetch previously saved corrections for a specific stem.
 *
 * GET /api/jobs/{jobId}/corrections/?stem={stem}
 */
export async function getCorrections(
  jobId: string,
  stem: string
): Promise<WireEdit[]> {
  const url = `${API_URL}/api/jobs/${jobId}/corrections/?stem=${encodeURIComponent(stem)}`;
  const res = await fetch(url);

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`getCorrections failed (${res.status}): ${text}`);
  }

  return res.json() as Promise<WireEdit[]>;
}

/**
 * Export a corrected stem by submitting the full note list.
 * Returns download URLs for the generated MIDI, MusicXML, and PDF files.
 *
 * POST /api/jobs/{jobId}/export-corrected/
 */
export async function exportCorrected(
  jobId: string,
  stem: string,
  notes: EditableNote[],
  options?: { bpm?: number; title?: string }
): Promise<ExportCorrectedResponse> {
  const body: Record<string, unknown> = {
    stem,
    notes: notes.map(noteToWire),
  };
  if (options?.bpm) body.bpm = options.bpm;
  if (options?.title) body.title = options.title;

  const res = await fetch(`${API_URL}/api/jobs/${jobId}/export-corrected/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`exportCorrected failed (${res.status}): ${text}`);
  }

  const data = (await res.json()) as Partial<ExportCorrectedResponse> & { full_score?: Record<string, string> };

  const fullScore = data.full_score
    ? {
        midi: data.full_score.midi ? toAbsoluteApiUrl(data.full_score.midi) : undefined,
        musicxml: data.full_score.musicxml ? toAbsoluteApiUrl(data.full_score.musicxml) : undefined,
        pdf: data.full_score.pdf ? toAbsoluteApiUrl(data.full_score.pdf) : undefined,
      }
    : undefined;

  return {
    midi: data.midi ? toAbsoluteApiUrl(data.midi) : "",
    musicxml: data.musicxml ? toAbsoluteApiUrl(data.musicxml) : "",
    pdf: data.pdf ? toAbsoluteApiUrl(data.pdf) : "",
    full_score: fullScore,
  };
}
