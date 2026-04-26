// frontend/src/lib/synth-engine.ts
import { Soundfont, DrumMachine } from "smplr";
import { Midi } from "@tonejs/midi";

/** Maps stem name to GM soundfont instrument name */
const INSTRUMENT_MAP: Record<string, string> = {
  vocals: "choir_aahs",
  chords: "acoustic_grand_piano",
  bass: "electric_bass_finger",
  other: "acoustic_grand_piano",
};

/** Per-instrument volume (0-127). Bass needs a boost. */
const VOLUME_MAP: Record<string, number> = {
  vocals: 100,
  chords: 100,
  bass: 127,
  drums: 110,
  other: 100,
};

/** Maps GM drum MIDI note → LM-2 sample name
 *  LM-2 samples: kick, snare-h/m/l, hhclosed/hhopen, tom-h/hh/m/l/ll,
 *  crash, ride, clap, cowbell, cabasa, tambourine, conga-*, stick-*
 */
const DRUM_MAP: Record<number, string> = {
  36: "kick",
  38: "snare-h",
  40: "snare-l",
  42: "hhclosed",
  44: "hhclosed-short",
  46: "hhopen",
  45: "tom-l",
  47: "tom-m",
  48: "tom-h",
  49: "crash",
  51: "ride",
  57: "crash",
};

/** Human-readable instrument label for UI */
export function getInstrumentLabel(stemName: string): string {
  const labels: Record<string, string> = {
    vocals: "Choir Aahs",
    chords: "Piano",
    bass: "Bass Guitar",
    drums: "LinnDrum",
    other: "Piano",
  };
  return labels[stemName] ?? "Piano";
}

interface ParsedNote {
  note: number | string; // MIDI number for soundfont, group name for drums
  time: number;          // seconds
  duration: number;      // seconds
  velocity: number;      // 0-127
}

export interface SynthEngine {
  load(stemName: string, midiUrl: string): Promise<void>;
  play(): Promise<void>;
  pause(): void;
  stop(): void;
  seekTo(seconds: number): void;
  getCurrentTime(): number;
  getDuration(): number;
  isLoaded(): boolean;
  dispose(): void;
}

export function createSynthEngine(audioContext: AudioContext): SynthEngine {
  let instrument: Soundfont | DrumMachine | null = null;
  let notes: ParsedNote[] = [];
  let loaded = false;
  let playing = false;
  let startTimestamp = 0;   // performance.now() when play() was called
  let startAcTime = 0;     // audioContext.currentTime when play() was called
  let offsetSeconds = 0;    // seek offset
  let totalDuration = 0;
  let scheduledTimeoutIds: ReturnType<typeof setTimeout>[] = [];
  let lookaheadTimerId: ReturnType<typeof setInterval> | null = null;
  let nextNoteIndex = 0;
  const LOOKAHEAD_SEC = 0.3; // schedule notes this far ahead
  const SCHEDULE_INTERVAL_MS = 100; // check for new notes to schedule this often

  async function load(stemName: string, midiUrl: string): Promise<void> {
    // Cleanup previous
    dispose();

    // Load instrument
    const volume = VOLUME_MAP[stemName] ?? 100;
    if (stemName === "drums") {
      instrument = await new DrumMachine(audioContext, {
        instrument: "LM-2",
        volume,
      }).load;
    } else {
      const gmName = INSTRUMENT_MAP[stemName] ?? "acoustic_grand_piano";
      instrument = await new Soundfont(audioContext, {
        instrument: gmName,
        volume,
      }).load;
    }

    // Parse MIDI
    const midi = await Midi.fromUrl(midiUrl);
    notes = [];
    for (const track of midi.tracks) {
      for (const note of track.notes) {
        if (stemName === "drums") {
          const groupName = DRUM_MAP[note.midi];
          if (!groupName) continue;
          notes.push({
            note: groupName,
            time: note.time,
            duration: Math.max(note.duration, 0.05),
            velocity: Math.round(note.velocity * 127),
          });
        } else {
          notes.push({
            note: note.midi,
            time: note.time,
            duration: Math.max(note.duration, 0.05),
            velocity: Math.round(note.velocity * 127),
          });
        }
      }
    }
    notes.sort((a, b) => a.time - b.time);
    totalDuration =
      notes.length > 0
        ? notes[notes.length - 1].time + notes[notes.length - 1].duration
        : 0;
    loaded = true;
  }

  /**
   * Lookahead scheduler: schedules notes on the Web Audio thread
   * in small windows (LOOKAHEAD_SEC ahead). A setInterval checks
   * periodically for new notes to schedule. This gives sample-accurate
   * timing while remaining fully cancellable (clear the interval +
   * instrument.stop() to kill everything).
   */
  function startLookahead(fromSeconds: number) {
    clearScheduled();

    // Find first note at or after fromSeconds
    nextNoteIndex = 0;
    while (nextNoteIndex < notes.length && notes[nextNoteIndex].time < fromSeconds) {
      nextNoteIndex++;
    }

    // Record the AudioContext time corresponding to fromSeconds
    const acTimeAtStart = audioContext.currentTime;

    function scheduleWindow() {
      if (!instrument || !playing) return;

      const elapsed = audioContext.currentTime - acTimeAtStart;
      const currentPlayTime = fromSeconds + elapsed;
      const scheduleUntil = currentPlayTime + LOOKAHEAD_SEC;

      while (nextNoteIndex < notes.length && notes[nextNoteIndex].time < scheduleUntil) {
        const n = notes[nextNoteIndex];
        const noteOffset = n.time - fromSeconds;
        const acTime = acTimeAtStart + noteOffset;

        if (acTime >= audioContext.currentTime) {
          instrument.start({
            note: n.note as string & number,
            time: acTime,
            duration: n.duration,
            velocity: n.velocity,
          });
        }
        nextNoteIndex++;
      }
    }

    // Initial schedule
    scheduleWindow();
    // Keep scheduling ahead
    lookaheadTimerId = setInterval(scheduleWindow, SCHEDULE_INTERVAL_MS);
  }

  function clearScheduled() {
    if (lookaheadTimerId !== null) {
      clearInterval(lookaheadTimerId);
      lookaheadTimerId = null;
    }
    for (const id of scheduledTimeoutIds) clearTimeout(id);
    scheduledTimeoutIds = [];
    if (instrument) {
      instrument.stop();
    }
  }

  async function play() {
    if (!loaded || !instrument) return;
    if (audioContext.state === "suspended") {
      await audioContext.resume();
    }

    playing = true;
    startTimestamp = performance.now();
    startAcTime = audioContext.currentTime;
    startLookahead(offsetSeconds);
  }

  function pause() {
    // Capture current position before stopping — must read BEFORE setting playing=false
    const pos = getCurrentTime();
    offsetSeconds = pos;
    playing = false;
    clearScheduled();
  }

  function stop() {
    playing = false;
    offsetSeconds = 0;
    clearScheduled();
  }

  function seekTo(seconds: number) {
    offsetSeconds = Math.max(0, Math.min(seconds, totalDuration));
    if (playing) {
      startTimestamp = performance.now();
      startAcTime = audioContext.currentTime;
      startLookahead(offsetSeconds);
    }
  }

  function getCurrentTime(): number {
    if (!playing) return offsetSeconds;
    // Use AudioContext.currentTime for consistency with note scheduling
    const elapsed = audioContext.currentTime - startAcTime;
    return Math.min(offsetSeconds + elapsed, totalDuration);
  }

  function getDuration(): number {
    return totalDuration;
  }

  function dispose() {
    clearScheduled();
    if (instrument) {
      instrument.stop();
      instrument.disconnect();
    }
    instrument = null;
    notes = [];
    loaded = false;
    playing = false;
    offsetSeconds = 0;
    totalDuration = 0;
  }

  return {
    load,
    play,
    pause,
    stop,
    seekTo,
    getCurrentTime,
    getDuration,
    isLoaded: () => loaded,
    dispose,
  };
}
