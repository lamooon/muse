import { v4 as uuidv4 } from "uuid";

// ---------------------------------------------------------------------------
// Data model interfaces
// ---------------------------------------------------------------------------

export interface EditableNote {
  id: string;           // UUID for tracking
  startTime: number;    // seconds
  endTime: number;      // seconds
  pitch: number;        // MIDI pitch (pitched) or drum class index (drums)
  velocity: number;     // 0-127 (not editable, preserved from original)
  instrument: string;   // stem name
}

export interface NoteEdit {
  type: "add" | "modify" | "delete";
  original?: EditableNote;  // undefined for adds
  edited?: EditableNote;    // undefined for deletes
}

export type NoteDuration = "16th" | "8th" | "quarter";
export type UndoStack = NoteEdit[];

// ---------------------------------------------------------------------------
// MIDI ↔ pitch name conversion
// ---------------------------------------------------------------------------

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"] as const;

/**
 * Convert MIDI pitch number to note name string.
 * e.g., 60 → "C4", 64 → "E4", 69 → "A4"
 */
export function midiToNoteName(midi: number): string {
  const octave = Math.floor(midi / 12) - 1;
  const noteIndex = midi % 12;
  return `${NOTE_NAMES[noteIndex]}${octave}`;
}

/**
 * Convert note name string to MIDI pitch number.
 * e.g., "C4" → 60, "A4" → 69
 * Supports sharps (#) and flats (b).
 */
export function noteNameToMidi(name: string): number {
  // Match note letter(s) + optional accidental + octave number (possibly negative)
  const match = name.match(/^([A-Ga-g])([#b]?)(-?\d+)$/);
  if (!match) {
    throw new Error(`Invalid note name: "${name}"`);
  }

  const [, letter, accidental, octaveStr] = match;
  const octave = parseInt(octaveStr, 10);

  const baseNames: Record<string, number> = {
    C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11,
  };

  let semitone = baseNames[letter.toUpperCase()];
  if (accidental === "#") semitone += 1;
  if (accidental === "b") semitone -= 1;

  return (octave + 1) * 12 + semitone;
}

// ---------------------------------------------------------------------------
// Duration helpers
// ---------------------------------------------------------------------------

const BEATS_PER_DURATION: Record<NoteDuration, number> = {
  "16th": 0.25,
  "8th": 0.5,
  quarter: 1,
};

/**
 * Convert a rhythmic duration to seconds given a BPM.
 */
export function durationToSeconds(dur: NoteDuration, bpm: number): number {
  const beatsPerSecond = bpm / 60;
  return BEATS_PER_DURATION[dur] / beatsPerSecond;
}

/**
 * Human-readable label for a duration.
 * e.g., "16th" → "1/16"
 */
export function durationLabel(dur: NoteDuration): string {
  const labels: Record<NoteDuration, string> = {
    "16th": "1/16",
    "8th": "1/8",
    quarter: "1/4",
  };
  return labels[dur];
}

// ---------------------------------------------------------------------------
// Drum class mapping
// ---------------------------------------------------------------------------

export const DRUM_CLASSES = ["kick", "snare", "hihat", "tom", "cymbal"] as const;
export type DrumClass = (typeof DRUM_CLASSES)[number];

/** Canonical MIDI note numbers for each drum class (GM-adjacent mapping). */
const DRUM_MIDI: Record<DrumClass, number> = {
  kick: 36,
  snare: 38,
  hihat: 42,
  tom: 47,
  cymbal: 49,
};

// Reverse lookup: MIDI → class name
const MIDI_TO_DRUM: Record<number, DrumClass> = Object.fromEntries(
  (Object.entries(DRUM_MIDI) as [DrumClass, number][]).map(([cls, midi]) => [midi, cls])
) as Record<number, DrumClass>;

/**
 * Return the drum class name for a given MIDI pitch.
 * Falls back to "kick" if the pitch is not in the canonical mapping.
 */
export function drumClassFromPitch(pitch: number): string {
  return MIDI_TO_DRUM[pitch] ?? "kick";
}

/**
 * Return the canonical MIDI pitch for a drum class name.
 * Falls back to 36 (kick) if the class name is unrecognised.
 */
export function drumPitchFromClass(cls: string): number {
  return DRUM_MIDI[cls as DrumClass] ?? 36;
}

// ---------------------------------------------------------------------------
// Note factory
// ---------------------------------------------------------------------------

/**
 * Create an EditableNote, auto-generating a UUID for the `id` field.
 */
export function createNoteFromMidi(
  startTime: number,
  endTime: number,
  pitch: number,
  velocity: number,
  instrument: string
): EditableNote {
  return {
    id: uuidv4(),
    startTime,
    endTime,
    pitch,
    velocity,
    instrument,
  };
}

// ---------------------------------------------------------------------------
// Undo stack operations
// ---------------------------------------------------------------------------

/**
 * Apply a NoteEdit to an array of notes and return the new array.
 * The original array is never mutated.
 */
export function applyEdit(notes: EditableNote[], edit: NoteEdit): EditableNote[] {
  switch (edit.type) {
    case "add": {
      if (!edit.edited) return notes;
      return [...notes, edit.edited];
    }
    case "delete": {
      if (!edit.original) return notes;
      return notes.filter((n) => n.id !== edit.original!.id);
    }
    case "modify": {
      if (!edit.original || !edit.edited) return notes;
      return notes.map((n) => (n.id === edit.original!.id ? edit.edited! : n));
    }
    default:
      return notes;
  }
}

/**
 * Return the inverse of a NoteEdit so it can be pushed onto the redo stack
 * or used for undo.
 *
 * add    → delete  (edited becomes original)
 * delete → add     (original becomes edited)
 * modify → modify  (original and edited are swapped)
 */
export function reverseEdit(edit: NoteEdit): NoteEdit {
  switch (edit.type) {
    case "add":
      return { type: "delete", original: edit.edited, edited: undefined };
    case "delete":
      return { type: "add", original: undefined, edited: edit.original };
    case "modify":
      return { type: "modify", original: edit.edited, edited: edit.original };
    default:
      return edit;
  }
}
