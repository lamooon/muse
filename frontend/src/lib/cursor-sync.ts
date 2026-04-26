// frontend/src/lib/cursor-sync.ts
import type { OpenSheetMusicDisplay } from "opensheetmusicdisplay";

export interface CursorEntry {
  step: number;
  timeSeconds: number;
  measureIndex: number;
}

/**
 * Pre-compute a lookup table mapping each OSMD cursor step to a time in seconds.
 * Each step = one voice entry (a note or chord is 1 step).
 * Handles variable tempo by reading BPM per measure from SourceMeasures.
 *
 * Must be called AFTER osmd.render() completes.
 */
export function buildCursorMap(osmd: OpenSheetMusicDisplay): CursorEntry[] {
  const entries: CursorEntry[] = [];
  const cursor = osmd.cursor;

  cursor.reset();
  const iterator = cursor.Iterator;
  let step = 0;
  let prevRealValue = 0;
  let accumulatedSeconds = 0;

  // Step 0 = cursor.reset() position (true 0:00 anchor), before any next().
  entries.push({
    step: 0,
    timeSeconds: 0,
    measureIndex: iterator.CurrentMeasureIndex ?? 0,
  });

  while (!iterator.EndReached) {
    const measureIndex = iterator.CurrentMeasureIndex;
    const bpm =
      osmd.Sheet.SourceMeasures[measureIndex]?.TempoInBPM ?? 120;

    // Compute time incrementally — apply each measure's BPM only to the
    // delta within that measure (fixes drift with variable tempo).
    const realValue = iterator.currentTimeStamp.RealValue;
    const deltaWholeNotes = Math.max(0, realValue - prevRealValue);
    accumulatedSeconds += deltaWholeNotes * 4 * (60 / bpm);

    step += 1;
    entries.push({ step, timeSeconds: accumulatedSeconds, measureIndex });

    prevRealValue = realValue;
    iterator.moveToNext();
  }

  // Reset cursor back to start after building
  cursor.reset();

  return entries;
}

export interface SyncController {
  start: () => void;
  stop: () => void;
  seekTo: (timeSeconds: number) => void;
  getCurrentStep: () => number;
}

/**
 * Creates a requestAnimationFrame-based sync loop that advances
 * the OSMD cursor based on an external time source.
 *
 * @param osmd - The rendered OSMD instance
 * @param cursorMap - Pre-computed from buildCursorMap()
 * @param getTime - Returns current playback time in seconds
 * @param onStep - Called when cursor advances to a new step (for note glow)
 */
export function createSyncController(
  osmd: OpenSheetMusicDisplay,
  cursorMap: CursorEntry[],
  getTime: () => number,
  onStep?: (entry: CursorEntry, prevEntry: CursorEntry | null) => void,
  timeScale: number = 1
): SyncController {
  let currentStep = 0;
  let rafId: number | null = null;
  const safeScale =
    Number.isFinite(timeScale) && timeScale > 0 ? timeScale : 1;

  const scaledTime = (step: number): number =>
    cursorMap[step].timeSeconds * safeScale;

  function ensureCursorVisible() {
    try {
      osmd.cursor.show();
    } catch { /* empty score */ }
  }

  function syncLoop() {
    const t = getTime();

    // If external time moved backward (or controller was recreated while cursor
    // was already ahead), realign before advancing.
    if (currentStep > 0 && scaledTime(currentStep) > t) {
      seekTo(t);
      rafId = requestAnimationFrame(syncLoop);
      return;
    }

    // Advance cursor forward as needed
    while (
      currentStep < cursorMap.length - 1 &&
      scaledTime(currentStep + 1) <= t
    ) {
      const prevEntry = cursorMap[currentStep];
      currentStep++;
      osmd.cursor.next();
      onStep?.(cursorMap[currentStep], prevEntry);
    }

    rafId = requestAnimationFrame(syncLoop);
  }

  function seekTo(timeSeconds: number) {
    if (cursorMap.length === 0) return;

    // Binary search for the target step
    let lo = 0;
    let hi = cursorMap.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (scaledTime(mid) <= timeSeconds) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const targetStep = lo;

    // Reset and advance to target
    osmd.cursor.reset();
    ensureCursorVisible();
    for (let i = 0; i < targetStep; i++) {
      osmd.cursor.next();
    }
    currentStep = targetStep;
    onStep?.(cursorMap[currentStep], null);
  }

  function start() {
    if (rafId !== null) return; // already running
    // Ensure cursor is visible when starting sync
    ensureCursorVisible();
    // Always anchor to the latest external time at play/resume.
    seekTo(getTime());
    rafId = requestAnimationFrame(syncLoop);
  }

  function stop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  return {
    start,
    stop,
    seekTo,
    getCurrentStep: () => currentStep,
  };
}
