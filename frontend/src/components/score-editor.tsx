"use client"

import { useEffect, useRef, useState, useCallback, useMemo } from "react"
import { Midi } from "@tonejs/midi"
import { Soundfont } from "smplr"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import {
  MousePointer2,
  Plus,
  Trash2,
  Undo2,
  Save,
  Play,
  Pause,
  Loader2,
  Volume2,
  Piano,
  ZoomIn,
  ZoomOut,
} from "lucide-react"
import {
  type EditableNote,
  type NoteEdit,
  type NoteDuration,
  applyEdit,
  reverseEdit,
  createNoteFromMidi,
  midiToNoteName,
  durationToSeconds,
  durationLabel,
  drumClassFromPitch,
} from "@/lib/note-utils"
import { saveCorrections, exportCorrected } from "@/lib/corrections-api"

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const ROW_HEIGHT = 14
const DRUM_ROW_HEIGHT = 28
const KEY_WIDTH = 52
const RULER_HEIGHT = 28
const MIN_PX_PER_SEC = 20
const MAX_PX_PER_SEC = 400
const DEFAULT_PX_PER_SEC = 100
const EDGE_THRESHOLD = 8 // px from right edge to trigger resize

const BLACK_KEYS = new Set([1, 3, 6, 8, 10])
const AUDITION_MAP: Record<string, string> = {
  vocals: "choir_aahs",
  chords: "acoustic_grand_piano",
  bass: "electric_bass_finger",
  drums: "acoustic_grand_piano",
  other: "acoustic_grand_piano",
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function clamp(v: number, min: number, max: number) {
  return Math.min(max, Math.max(min, v))
}

function isBlackKey(midi: number) {
  return BLACK_KEYS.has(((midi % 12) + 12) % 12)
}

function formatTime(seconds: number) {
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  return `${mins}:${secs.toString().padStart(2, "0")}`
}

function snapTime(time: number, grid: number): number {
  if (grid <= 0) return Math.max(0, time)
  return Math.max(0, Math.round(time / grid) * grid)
}

// ---------------------------------------------------------------------------
// Drag state
// ---------------------------------------------------------------------------
interface DragState {
  noteId: string
  mode: "move" | "resize"
  startMouseX: number
  startMouseY: number
  startNoteTime: number
  startNoteEnd: number
  startNotePitch: number
  startNoteDuration: number
}

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------
interface ScoreEditorProps {
  xmlUrl: string
  audioUrl?: string
  midiUrl?: string
  stemName: string
  jobId: string
  onClose?: () => void
  onSave?: (urls: { xmlUrl: string; midiUrl: string; pdfUrl?: string; fullScore?: { midi?: string; musicxml?: string; pdf?: string } }) => void
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------
// eslint-disable-next-line @typescript-eslint/no-unused-vars
export default function ScoreEditor({
  xmlUrl: _xmlUrl,
  audioUrl,
  midiUrl,
  stemName,
  jobId,
  onClose,
  onSave,
}: ScoreEditorProps) {
  // --- Refs ---
  const scrollRef = useRef<HTMLDivElement>(null)
  const gridRef = useRef<HTMLDivElement>(null)
  const audioRef = useRef<HTMLAudioElement>(null)
  const auditionRef = useRef<Soundfont | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const dragRef = useRef<DragState | null>(null)
  const isDraggingRef = useRef(false)
  const notesRef = useRef<EditableNote[]>([])
  const hasAutoScrolled = useRef(false)

  // Inline synth scheduler refs
  const synthPlayingRef = useRef(false)
  const playAcStartRef = useRef(0)
  const playOffsetRef = useRef(0)
  const schedTimerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const schedIndexRef = useRef(0)
  const schedNotesSnapshotRef = useRef<EditableNote[]>([])

  // --- State ---
  const [notes, setNotes] = useState<EditableNote[]>([])
  const [editHistory, setEditHistory] = useState<NoteEdit[]>([])
  const [undoStack, setUndoStack] = useState<NoteEdit[]>([])
  const [selectedNote, setSelectedNote] = useState<string | null>(null)
  const [tool, setTool] = useState<"select" | "add" | "delete">("select")
  const [duration, setDuration] = useState<NoteDuration>("quarter")
  const [isPlaying, setIsPlaying] = useState(false)
  const [isSaving, setIsSaving] = useState(false)
  const [isLoading, setIsLoading] = useState(true)
  const [playbackMode, setPlaybackMode] = useState<"stem" | "synth">("synth")
  const [progress, setProgress] = useState(0)
  const [audioDuration, setAudioDuration] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [auditionReady, setAuditionReady] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [bpm, setBpm] = useState(120)
  const [beatsPerMeasure, setBeatsPerMeasure] = useState(4)
  const [pxPerSec, setPxPerSec] = useState(DEFAULT_PX_PER_SEC)
  const [gridDiv, setGridDiv] = useState(1)
  const [scoreTitle, setScoreTitle] = useState("")

  // --- Derived ---
  const isDrums = stemName.toLowerCase() === "drums"
  const rowH = isDrums ? DRUM_ROW_HEIGHT : ROW_HEIGHT
  const isMonophonic =
    stemName.toLowerCase() === "vocals" || stemName.toLowerCase() === "bass"

  const { pitchMin, pitchMax } = useMemo(() => {
    if (isDrums) return { pitchMin: 35, pitchMax: 50 }
    if (notes.length === 0) return { pitchMin: 48, pitchMax: 84 }
    const pitches = notes.map((n) => n.pitch)
    const lo = Math.min(...pitches)
    const hi = Math.max(...pitches)
    return {
      pitchMin: Math.max(21, Math.floor((lo - 6) / 12) * 12),
      pitchMax: Math.min(108, Math.ceil((hi + 7) / 12) * 12 - 1),
    }
  }, [notes, isDrums])

  const pitchRange = pitchMax - pitchMin + 1
  const gridSize = 60 / bpm / gridDiv
  const beatPx = (60 / bpm) * pxPerSec
  const measurePx = beatPx * beatsPerMeasure
  const gridPx = beatPx / gridDiv

  // Total duration accounts for edited notes that may extend beyond original
  const totalDuration = useMemo(() => {
    const noteEnd =
      notes.length > 0 ? Math.max(...notes.map((n) => n.endTime)) : 0
    return Math.max(audioDuration, noteEnd, 1)
  }, [notes, audioDuration])

  const totalW = (totalDuration + 2) * pxPerSec
  const totalH = pitchRange * rowH

  const unsavedIds = useMemo(() => {
    const ids = new Set<string>()
    for (const e of editHistory) {
      if (e.original?.id) ids.add(e.original.id)
      if (e.edited?.id) ids.add(e.edited.id)
    }
    return ids
  }, [editHistory])

  const hasUnsaved = editHistory.length > 0
  const selectedNoteData = notes.find((n) => n.id === selectedNote)
  const canPlay = playbackMode === "stem" ? !!audioUrl : auditionReady

  // --- Sync ref ---
  useEffect(() => {
    notesRef.current = notes
  }, [notes])

  // --- Coordinate helpers ---
  const yFromPitch = useCallback(
    (pitch: number) => (pitchMax - pitch) * rowH,
    [pitchMax, rowH]
  )
  const pitchFromY = useCallback(
    (y: number) =>
      clamp(pitchMax - Math.floor(y / rowH), pitchMin, pitchMax),
    [pitchMax, pitchMin, rowH]
  )
  const xFromTime = useCallback((t: number) => t * pxPerSec, [pxPerSec])
  const timeFromX = useCallback(
    (x: number) => Math.max(0, x / pxPerSec),
    [pxPerSec]
  )

  // --- Find note at grid position ---
  const findNoteAt = useCallback(
    (
      localX: number,
      localY: number
    ): { note: EditableNote; nearRightEdge: boolean } | null => {
      for (const note of notesRef.current) {
        const ny = yFromPitch(note.pitch)
        if (localY < ny - 1 || localY > ny + rowH + 1) continue
        const nx = xFromTime(note.startTime)
        const nw = Math.max(6, (note.endTime - note.startTime) * pxPerSec)
        if (localX >= nx - 2 && localX <= nx + nw + 2) {
          const nearRightEdge = Math.abs(localX - (nx + nw)) < EDGE_THRESHOLD
          return { note, nearRightEdge }
        }
      }
      return null
    },
    [yFromPitch, xFromTime, pxPerSec, rowH]
  )

  // --- Monophonic gap fitting ---
  const fitMonophonic = useCallback(
    (
      allNotes: EditableNote[],
      movingId: string | null,
      desiredStart: number,
      desiredDur: number
    ) => {
      if (!isMonophonic) {
        return {
          startTime: desiredStart,
          endTime: desiredStart + desiredDur,
          blocked: false,
        }
      }
      const minDur = Math.max(0.01, gridSize) * 0.8
      const others = allNotes
        .filter((n) => (movingId ? n.id !== movingId : true))
        .sort((a, b) => a.startTime - b.startTime)
      let start = desiredStart
      let prev: EditableNote | null = null
      for (const n of others) {
        if (n.startTime <= start + 1e-6) prev = n
        else break
      }
      if (prev && start < prev.endTime) start = prev.endTime
      const next = others.find((n) => n.startTime > start + 1e-6) ?? null
      let end = start + desiredDur
      if (next && end > next.startTime) end = next.startTime
      if (end - start < minDur)
        return { startTime: start, endTime: end, blocked: true }
      return { startTime: start, endTime: end, blocked: false }
    },
    [isMonophonic, gridSize]
  )

  // --- Audition ---
  const auditionNote = useCallback((pitch: number) => {
    if (!auditionRef.current) return
    try {
      auditionRef.current.start({ note: pitch, duration: 0.3, velocity: 100 })
    } catch {
      /* ignore */
    }
  }, [])

  // ---------------------------------------------------------------------------
  // INLINE SYNTH SCHEDULER (plays current edited notes via Soundfont)
  // ---------------------------------------------------------------------------
  const stopSynthPlay = useCallback(() => {
    if (schedTimerRef.current) {
      clearInterval(schedTimerRef.current)
      schedTimerRef.current = null
    }
    auditionRef.current?.stop()
    synthPlayingRef.current = false
  }, [])

  const startSynthPlay = useCallback(
    (fromSec: number) => {
      const sf = auditionRef.current
      const ctx = audioCtxRef.current
      if (!sf || !ctx) return

      stopSynthPlay()

      playAcStartRef.current = ctx.currentTime
      playOffsetRef.current = fromSec

      // Snapshot current notes sorted by time
      const sorted = [...notesRef.current].sort(
        (a, b) => a.startTime - b.startTime
      )
      schedNotesSnapshotRef.current = sorted

      // Find first note at or after fromSec
      let idx = 0
      while (idx < sorted.length && sorted[idx].startTime < fromSec - 0.01) {
        idx++
      }
      schedIndexRef.current = idx

      const LOOKAHEAD = 0.3

      function scheduleWindow() {
        if (!sf || !ctx) return
        const elapsed = ctx.currentTime - playAcStartRef.current
        const schedUntil = fromSec + elapsed + LOOKAHEAD
        const snapshot = schedNotesSnapshotRef.current

        while (schedIndexRef.current < snapshot.length) {
          const note = snapshot[schedIndexRef.current]
          if (note.startTime > schedUntil) break

          const noteOffset = note.startTime - fromSec
          const acTime = playAcStartRef.current + noteOffset

          if (acTime >= ctx.currentTime - 0.01) {
            sf.start({
              note: note.pitch,
              time: acTime,
              duration: Math.max(0.05, note.endTime - note.startTime),
              velocity: note.velocity,
            })
          }
          schedIndexRef.current++
        }
      }

      scheduleWindow()
      schedTimerRef.current = setInterval(scheduleWindow, 100)
      synthPlayingRef.current = true
    },
    [stopSynthPlay]
  )

  const getSynthTime = useCallback((): number => {
    const ctx = audioCtxRef.current
    if (!ctx || !synthPlayingRef.current) return playOffsetRef.current
    const elapsed = ctx.currentTime - playAcStartRef.current
    return playOffsetRef.current + elapsed
  }, [])

  // --- Get current time ---
  const getTime = useCallback((): number => {
    if (playbackMode === "stem") return audioRef.current?.currentTime ?? 0
    return getSynthTime()
  }, [playbackMode, getSynthTime])

  // ---------------------------------------------------------------------------
  // LOAD MIDI
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!midiUrl) {
      setIsLoading(false)
      setError("No MIDI file available for editing")
      return
    }
    let cancelled = false

    async function load() {
      try {
        setIsLoading(true)
        const midi = await Midi.fromUrl(midiUrl!)
        if (cancelled) return

        setBpm(midi.header.tempos[0]?.bpm ?? 120)
        const ts = midi.header.timeSignatures[0]?.timeSignature
        if (ts) setBeatsPerMeasure(ts[0])
        setScoreTitle(midi.name || stemName)

        const extracted: EditableNote[] = []
        for (const track of midi.tracks) {
          for (const note of track.notes) {
            extracted.push(
              createNoteFromMidi(
                note.time,
                note.time + note.duration,
                note.midi,
                Math.round(note.velocity * 127),
                stemName
              )
            )
          }
        }
        extracted.sort(
          (a, b) => a.startTime - b.startTime || a.pitch - b.pitch
        )

        if (!cancelled) {
          setNotes(extracted)
          const dur =
            extracted.length > 0
              ? Math.max(...extracted.map((n) => n.endTime))
              : 10
          setAudioDuration(dur)
          setIsLoading(false)
        }
      } catch (err) {
        if (!cancelled) {
          console.error("MIDI load error:", err)
          setError("Failed to load MIDI file")
          setIsLoading(false)
        }
      }
    }

    load()
    return () => {
      cancelled = true
    }
  }, [midiUrl, stemName])

  // ---------------------------------------------------------------------------
  // Auto-scroll to center on notes after load
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (isLoading || notes.length === 0 || !scrollRef.current) return
    if (hasAutoScrolled.current) return
    hasAutoScrolled.current = true

    const scroll = scrollRef.current
    const pitches = notes.map((n) => n.pitch)
    const avgPitch =
      pitches.reduce((sum, p) => sum + p, 0) / pitches.length
    const centerY =
      yFromPitch(avgPitch) - scroll.clientHeight / 2 + RULER_HEIGHT
    scroll.scrollTop = Math.max(0, centerY)
  }, [isLoading, notes, yFromPitch])

  // ---------------------------------------------------------------------------
  // AUDIO METADATA
  // ---------------------------------------------------------------------------
  const handleLoadedMetadata = useCallback(() => {
    if (audioRef.current) {
      setAudioDuration((prev) =>
        Math.max(prev, audioRef.current!.duration)
      )
    }
  }, [])

  // ---------------------------------------------------------------------------
  // AUDITION SYNTH (also used for synth playback)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    let cancelled = false
    async function init() {
      try {
        if (
          !audioCtxRef.current ||
          audioCtxRef.current.state === "closed"
        ) {
          audioCtxRef.current = new AudioContext()
        }
        const name = AUDITION_MAP[stemName] ?? "acoustic_grand_piano"
        const sf = await new Soundfont(audioCtxRef.current, {
          instrument: name,
          volume: 80,
        }).load
        if (!cancelled) {
          auditionRef.current = sf
          setAuditionReady(true)
        }
      } catch (err) {
        console.warn("Audition init failed:", err)
      }
    }
    init()
    return () => {
      cancelled = true
    }
  }, [stemName])

  // ---------------------------------------------------------------------------
  // CLEANUP
  // ---------------------------------------------------------------------------
  useEffect(() => {
    const audioEl = audioRef.current
    return () => {
      audioEl?.pause()
      stopSynthPlay()
      auditionRef.current?.stop()
      if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
        audioCtxRef.current.close()
      }
      audioCtxRef.current = null
    }
  }, [stopSynthPlay])

  // ---------------------------------------------------------------------------
  // PLAYBACK
  // ---------------------------------------------------------------------------
  const togglePlay = useCallback(async () => {
    if (playbackMode === "stem") {
      if (!audioRef.current) return
      if (isPlaying) {
        audioRef.current.pause()
        setIsPlaying(false)
      } else {
        try {
          await audioRef.current.play()
        } catch {
          return
        }
        setIsPlaying(true)
      }
    } else {
      // Synth mode: play edited notes via Soundfont
      if (isPlaying) {
        const t = getSynthTime()
        stopSynthPlay()
        playOffsetRef.current = t
        setIsPlaying(false)
      } else {
        if (audioCtxRef.current?.state === "suspended") {
          await audioCtxRef.current.resume()
        }
        startSynthPlay(playOffsetRef.current)
        setIsPlaying(true)
      }
    }
  }, [isPlaying, playbackMode, getSynthTime, stopSynthPlay, startSynthPlay])

  useEffect(() => {
    if (!isPlaying) return
    let raf: number
    function tick() {
      const t = getTime()
      setProgress(t)
      // Auto-stop at end
      if (t >= totalDuration + 0.5) {
        if (playbackMode === "stem") {
          audioRef.current?.pause()
        } else {
          stopSynthPlay()
          playOffsetRef.current = 0
        }
        setIsPlaying(false)
        return
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [isPlaying, getTime, playbackMode, totalDuration, stopSynthPlay])

  const handleSeek = useCallback(
    (value: number[]) => {
      const t = value[0]
      setProgress(t)
      if (playbackMode === "stem" && audioRef.current) {
        audioRef.current.currentTime = t
      } else {
        playOffsetRef.current = t
        if (synthPlayingRef.current) {
          startSynthPlay(t)
        }
      }
    },
    [playbackMode, startSynthPlay]
  )

  const handlePlaybackModeChange = useCallback(
    (mode: "stem" | "synth") => {
      if (mode === playbackMode) return
      if (isPlaying) {
        if (playbackMode === "stem") audioRef.current?.pause()
        else stopSynthPlay()
        setIsPlaying(false)
      }
      setPlaybackMode(mode)
      setProgress(0)
      playOffsetRef.current = 0
      if (audioRef.current) audioRef.current.currentTime = 0
    },
    [isPlaying, playbackMode, stopSynthPlay]
  )

  // ---------------------------------------------------------------------------
  // MOUSE HANDLERS
  // ---------------------------------------------------------------------------
  const getLocalCoords = useCallback((e: React.MouseEvent) => {
    const grid = gridRef.current
    if (!grid) return null
    const rect = grid.getBoundingClientRect()
    return { x: e.clientX - rect.left, y: e.clientY - rect.top }
  }, [])

  // --- Right-click to delete ---
  const handleContextMenu = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault()
      if (isLoading) return
      const pos = getLocalCoords(e)
      if (!pos) return
      const hit = findNoteAt(pos.x, pos.y)
      if (hit) {
        const edit: NoteEdit = { type: "delete", original: hit.note }
        setNotes((prev) => prev.filter((n) => n.id !== hit.note.id))
        setEditHistory((prev) => [...prev, edit])
        setUndoStack((prev) => [...prev, edit])
        setSelectedNote(null)
        setStatusMsg(`Deleted ${midiToNoteName(hit.note.pitch)}`)
      }
    },
    [isLoading, getLocalCoords, findNoteAt]
  )

  const handleGridMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button !== 0 || isLoading) return
      const pos = getLocalCoords(e)
      if (!pos) return

      const hit = findNoteAt(pos.x, pos.y)

      const beginDrag = (
        target: EditableNote,
        mode: "move" | "resize"
      ) => {
        setSelectedNote(target.id)
        auditionNote(target.pitch)
        dragRef.current = {
          noteId: target.id,
          mode,
          startMouseX: pos.x,
          startMouseY: pos.y,
          startNoteTime: target.startTime,
          startNoteEnd: target.endTime,
          startNotePitch: target.pitch,
          startNoteDuration: target.endTime - target.startTime,
        }
        isDraggingRef.current = false
      }

      if (tool === "select") {
        if (hit) {
          beginDrag(hit.note, hit.nearRightEdge ? "resize" : "move")
        } else {
          setSelectedNote(null)
        }
        return
      }

      if (tool === "add") {
        if (hit) {
          beginDrag(hit.note, hit.nearRightEdge ? "resize" : "move")
          return
        }
        const rawTime = timeFromX(pos.x)
        const pitch = pitchFromY(pos.y)
        const snappedTime = snapTime(rawTime, gridSize)
        const dur = durationToSeconds(duration, bpm)
        const fitted = fitMonophonic(
          notesRef.current,
          null,
          snappedTime,
          dur
        )
        if (fitted.blocked) {
          setStatusMsg("No space for note at this position")
          return
        }
        const newNote = createNoteFromMidi(
          fitted.startTime,
          fitted.endTime,
          pitch,
          80,
          stemName
        )
        const edit: NoteEdit = { type: "add", edited: newNote }
        setNotes((prev) =>
          [...prev, newNote].sort((a, b) => a.startTime - b.startTime)
        )
        setEditHistory((prev) => [...prev, edit])
        setUndoStack((prev) => [...prev, edit])
        setSelectedNote(newNote.id)
        auditionNote(pitch)
        setStatusMsg(
          `Added ${midiToNoteName(pitch)} at ${fitted.startTime.toFixed(2)}s`
        )
        dragRef.current = {
          noteId: newNote.id,
          mode: "move",
          startMouseX: pos.x,
          startMouseY: pos.y,
          startNoteTime: newNote.startTime,
          startNoteEnd: newNote.endTime,
          startNotePitch: newNote.pitch,
          startNoteDuration: newNote.endTime - newNote.startTime,
        }
        isDraggingRef.current = false
        return
      }

      if (tool === "delete" && hit) {
        const edit: NoteEdit = { type: "delete", original: hit.note }
        setNotes((prev) => prev.filter((n) => n.id !== hit.note.id))
        setEditHistory((prev) => [...prev, edit])
        setUndoStack((prev) => [...prev, edit])
        setSelectedNote(null)
        setStatusMsg(`Deleted ${midiToNoteName(hit.note.pitch)}`)
      }
    },
    [
      tool,
      isLoading,
      getLocalCoords,
      findNoteAt,
      auditionNote,
      timeFromX,
      pitchFromY,
      gridSize,
      duration,
      bpm,
      fitMonophonic,
      stemName,
    ]
  )

  const handleGridMouseMove = useCallback(
    (e: React.MouseEvent) => {
      const drag = dragRef.current
      const pos = getLocalCoords(e)
      if (!pos) return

      // --- Hover cursor (no drag active) ---
      if (!drag) {
        const grid = gridRef.current
        if (!grid) return
        const hit = findNoteAt(pos.x, pos.y)
        if (hit?.nearRightEdge) {
          grid.style.cursor = "ew-resize"
        } else if (hit) {
          grid.style.cursor =
            tool === "delete" ? "pointer" : "grab"
        } else {
          grid.style.cursor =
            tool === "add"
              ? "crosshair"
              : tool === "delete"
                ? "default"
                : "default"
        }
        return
      }

      // --- Drag active ---
      if ((e.buttons & 1) !== 1) {
        dragRef.current = null
        isDraggingRef.current = false
        return
      }

      const dx = pos.x - drag.startMouseX
      const dy = pos.y - drag.startMouseY
      if (!isDraggingRef.current && Math.hypot(dx, dy) < 5) return
      isDraggingRef.current = true

      if (drag.mode === "resize") {
        // --- RESIZE: change end time by dragging right edge ---
        const rawEnd = drag.startNoteEnd + dx / pxPerSec
        const snappedEnd = snapTime(rawEnd, gridSize)
        const minEnd = drag.startNoteTime + Math.max(0.02, gridSize * 0.5)

        setNotes((prev) => {
          const moving = prev.find((n) => n.id === drag.noteId)
          if (!moving) return prev
          let newEnd = Math.max(minEnd, snappedEnd)
          // For monophonic: clamp to next note's start
          if (isMonophonic) {
            const next = prev
              .filter((n) => n.id !== drag.noteId)
              .find((n) => n.startTime > moving.startTime + 1e-6)
            if (next && newEnd > next.startTime)
              newEnd = next.startTime
          }
          if (Math.abs(newEnd - moving.endTime) < 1e-6) return prev
          return prev
            .map((n) =>
              n.id !== drag.noteId ? n : { ...n, endTime: newEnd }
            )
            .sort((a, b) => a.startTime - b.startTime)
        })
      } else {
        // --- MOVE: change pitch and/or time ---
        const pitchDelta = Math.round(-dy / rowH)
        const newPitch = clamp(
          drag.startNotePitch + pitchDelta,
          pitchMin,
          pitchMax
        )

        const rawTime = drag.startNoteTime + dx / pxPerSec
        const snappedTime = snapTime(rawTime, gridSize)

        setNotes((prev) => {
          const moving = prev.find((n) => n.id === drag.noteId)
          if (!moving) return prev

          const fitted = fitMonophonic(
            prev,
            drag.noteId,
            snappedTime,
            drag.startNoteDuration
          )

          // KEY FIX: even if time fitting is blocked, still allow pitch change
          const finalStart = fitted.blocked
            ? moving.startTime
            : fitted.startTime
          const finalEnd = fitted.blocked
            ? moving.endTime
            : fitted.endTime

          return prev
            .map((n) => {
              if (n.id !== drag.noteId) return n
              return {
                ...n,
                pitch: newPitch,
                startTime: finalStart,
                endTime: finalEnd,
              }
            })
            .sort((a, b) => a.startTime - b.startTime)
        })

        // Audition on pitch change
        const current = notesRef.current.find(
          (n) => n.id === drag.noteId
        )
        if (current && current.pitch !== newPitch) {
          auditionNote(newPitch)
        }
      }
    },
    [
      getLocalCoords,
      findNoteAt,
      tool,
      rowH,
      pitchMin,
      pitchMax,
      pxPerSec,
      gridSize,
      fitMonophonic,
      isMonophonic,
      auditionNote,
    ]
  )

  const handleGridMouseUp = useCallback(() => {
    const drag = dragRef.current
    if (isDraggingRef.current && drag) {
      const moved = notesRef.current.find((n) => n.id === drag.noteId)
      if (moved) {
        const orig: EditableNote = {
          ...moved,
          pitch: drag.startNotePitch,
          startTime: drag.startNoteTime,
          endTime: drag.startNoteEnd,
        }
        const changed =
          Math.abs(orig.startTime - moved.startTime) > 1e-6 ||
          Math.abs(orig.endTime - moved.endTime) > 1e-6 ||
          orig.pitch !== moved.pitch
        if (changed) {
          const edit: NoteEdit = {
            type: "modify",
            original: orig,
            edited: moved,
          }
          setEditHistory((prev) => [...prev, edit])
          setUndoStack((prev) => [...prev, edit])
          if (drag.mode === "resize") {
            setStatusMsg(
              `Resized to ${moved.endTime.toFixed(2)}s`
            )
          } else {
            setStatusMsg(
              `Moved to ${midiToNoteName(moved.pitch)} at ${moved.startTime.toFixed(2)}s`
            )
          }
        }
      }
    }
    dragRef.current = null
    isDraggingRef.current = false
  }, [])

  useEffect(() => {
    const onUp = () => {
      if (dragRef.current) handleGridMouseUp()
    }
    window.addEventListener("mouseup", onUp)
    return () => window.removeEventListener("mouseup", onUp)
  }, [handleGridMouseUp])

  // ---------------------------------------------------------------------------
  // UNDO
  // ---------------------------------------------------------------------------
  const handleUndo = useCallback(() => {
    if (undoStack.length === 0) return
    const last = undoStack[undoStack.length - 1]
    const reversed = reverseEdit(last)
    setNotes((prev) =>
      applyEdit(prev, reversed).sort(
        (a, b) => a.startTime - b.startTime
      )
    )
    setUndoStack((prev) => prev.slice(0, -1))
    setEditHistory((prev) => prev.slice(0, -1))
    setSelectedNote(null)
    setStatusMsg("Undo")
  }, [undoStack])

  // ---------------------------------------------------------------------------
  // KEYBOARD SHORTCUTS
  // ---------------------------------------------------------------------------
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      )
        return

      switch (e.key) {
        case " ":
          e.preventDefault()
          togglePlay()
          break
        case "Backspace":
        case "Delete":
          e.preventDefault()
          if (selectedNote) {
            const note = notesRef.current.find(
              (n) => n.id === selectedNote
            )
            if (note) {
              const edit: NoteEdit = { type: "delete", original: note }
              setNotes((prev) => prev.filter((n) => n.id !== note.id))
              setEditHistory((prev) => [...prev, edit])
              setUndoStack((prev) => [...prev, edit])
              setSelectedNote(null)
              setStatusMsg(`Deleted ${midiToNoteName(note.pitch)}`)
            }
          }
          break
        case "z":
          if (e.metaKey || e.ctrlKey) {
            e.preventDefault()
            handleUndo()
          }
          break
        case "ArrowUp":
          e.preventDefault()
          if (selectedNote) {
            const semitones = e.shiftKey ? 12 : 1
            setNotes((prev) =>
              prev.map((n) => {
                if (n.id !== selectedNote) return n
                const orig = { ...n }
                const newPitch = Math.min(108, n.pitch + semitones)
                const edit: NoteEdit = {
                  type: "modify",
                  original: orig,
                  edited: { ...n, pitch: newPitch },
                }
                setEditHistory((p) => [...p, edit])
                setUndoStack((p) => [...p, edit])
                auditionNote(newPitch)
                setStatusMsg(midiToNoteName(newPitch))
                return { ...n, pitch: newPitch }
              })
            )
          }
          break
        case "ArrowDown":
          e.preventDefault()
          if (selectedNote) {
            const semitones = e.shiftKey ? 12 : 1
            setNotes((prev) =>
              prev.map((n) => {
                if (n.id !== selectedNote) return n
                const orig = { ...n }
                const newPitch = Math.max(21, n.pitch - semitones)
                const edit: NoteEdit = {
                  type: "modify",
                  original: orig,
                  edited: { ...n, pitch: newPitch },
                }
                setEditHistory((p) => [...p, edit])
                setUndoStack((p) => [...p, edit])
                auditionNote(newPitch)
                setStatusMsg(midiToNoteName(newPitch))
                return { ...n, pitch: newPitch }
              })
            )
          }
          break
        case "n":
        case "N":
          if (!e.metaKey && !e.ctrlKey) {
            e.preventDefault()
            setTool("add")
            setStatusMsg("Add mode")
          }
          break
        case "Escape":
          e.preventDefault()
          setSelectedNote(null)
          setTool("select")
          setStatusMsg(null)
          break
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [selectedNote, togglePlay, handleUndo, auditionNote])

  // ---------------------------------------------------------------------------
  // SAVE
  // ---------------------------------------------------------------------------
  const handleSave = useCallback(async () => {
    if (editHistory.length === 0) {
      setStatusMsg("No changes to save")
      return
    }
    setIsSaving(true)
    setStatusMsg("Saving corrections...")
    try {
      await saveCorrections(jobId, stemName, editHistory)
      const result = await exportCorrected(jobId, stemName, notes, {
        bpm,
        title: scoreTitle,
      })
      setEditHistory([])
      setUndoStack([])
      setStatusMsg("Saved!")
      onSave?.({
        xmlUrl: result.musicxml,
        midiUrl: result.midi,
        pdfUrl: result.pdf || undefined,
        fullScore: result.full_score,
      })
    } catch (err) {
      console.error("Save failed:", err)
      setStatusMsg(
        `Save failed: ${err instanceof Error ? err.message : "Unknown error"}`
      )
    } finally {
      setIsSaving(false)
    }
  }, [editHistory, notes, jobId, stemName, bpm, scoreTitle, onSave])

  // ---------------------------------------------------------------------------
  // ZOOM
  // ---------------------------------------------------------------------------
  const zoomIn = useCallback(
    () =>
      setPxPerSec((prev) => Math.min(MAX_PX_PER_SEC, prev * 1.3)),
    []
  )
  const zoomOut = useCallback(
    () =>
      setPxPerSec((prev) => Math.max(MIN_PX_PER_SEC, prev / 1.3)),
    []
  )

  // ---------------------------------------------------------------------------
  // RENDER HELPERS
  // ---------------------------------------------------------------------------
  const pitchRows = useMemo(() => {
    const rows: { pitch: number; label: string; black: boolean }[] = []
    for (let p = pitchMax; p >= pitchMin; p--) {
      rows.push({
        pitch: p,
        label: isDrums ? drumClassFromPitch(p) : midiToNoteName(p),
        black: isBlackKey(p),
      })
    }
    return rows
  }, [pitchMin, pitchMax, isDrums])

  const timeMarkers = useMemo(() => {
    const markers: {
      time: number
      label: string
      isMeasure: boolean
    }[] = []
    const beatDur = 60 / bpm
    const end = totalDuration + 2
    let measure = 1
    let beat = 1
    for (let t = 0; t < end; t += beatDur) {
      const isMeasure = beat === 1
      markers.push({
        time: t,
        label: isMeasure ? `${measure}` : `${measure}.${beat}`,
        isMeasure,
      })
      beat++
      if (beat > beatsPerMeasure) {
        beat = 1
        measure++
      }
    }
    return markers
  }, [bpm, beatsPerMeasure, totalDuration])

  const gridBg = useMemo(() => {
    const layers: string[] = []
    if (gridDiv > 1) {
      layers.push(
        `repeating-linear-gradient(to right, transparent, transparent ${gridPx - 0.5}px, #e2e8f0 ${gridPx - 0.5}px, #e2e8f0 ${gridPx}px)`
      )
    }
    layers.push(
      `repeating-linear-gradient(to right, transparent, transparent ${beatPx - 0.5}px, #cbd5e1 ${beatPx - 0.5}px, #cbd5e1 ${beatPx}px)`
    )
    layers.push(
      `repeating-linear-gradient(to right, transparent, transparent ${measurePx - 1}px, #94a3b8 ${measurePx - 1}px, #94a3b8 ${measurePx}px)`
    )
    return layers.join(", ")
  }, [gridDiv, gridPx, beatPx, measurePx])

  const playheadX = xFromTime(progress)

  // ---------------------------------------------------------------------------
  // RENDER
  // ---------------------------------------------------------------------------
  return (
    <div className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-3">
      <div
        className="bg-white rounded-xl shadow-2xl flex flex-col overflow-hidden"
        style={{ width: "97vw", height: "93vh" }}
      >
        {/* ─── HEADER ─── */}
        <div className="px-4 py-2 border-b bg-gray-50 flex items-center gap-2 flex-wrap">
          <h3 className="font-semibold capitalize text-sm mr-1">
            {stemName}{" "}
            <span className="text-xs font-normal text-muted-foreground">
              (Edit Mode)
            </span>
          </h3>

          <div className="flex bg-muted rounded-lg p-0.5 gap-0.5">
            {(
              [
                ["select", MousePointer2, "Select"],
                ["add", Plus, "Add"],
                ["delete", Trash2, "Delete"],
              ] as const
            ).map(([t, Icon, label]) => (
              <Button
                key={t}
                variant={tool === t ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setTool(t)}
              >
                <Icon className="h-3 w-3 mr-1" />
                {label}
              </Button>
            ))}
          </div>

          {tool === "add" && (
            <div className="flex bg-muted rounded-lg p-0.5 gap-0.5">
              {(["16th", "8th", "quarter"] as NoteDuration[]).map(
                (d) => (
                  <Button
                    key={d}
                    variant={duration === d ? "secondary" : "ghost"}
                    size="sm"
                    className="h-7 px-2 text-xs"
                    onClick={() => setDuration(d)}
                  >
                    {durationLabel(d)}
                  </Button>
                )
              )}
            </div>
          )}

          <div className="flex bg-muted rounded-lg p-0.5 gap-0.5">
            <span className="text-[10px] text-muted-foreground px-1 self-center">
              Grid:
            </span>
            {([1, 2, 4] as const).map((div) => (
              <Button
                key={div}
                variant={gridDiv === div ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setGridDiv(div)}
              >
                {div === 1 ? "1/4" : div === 2 ? "1/8" : "1/16"}
              </Button>
            ))}
          </div>

          <div className="flex items-center gap-0.5">
            <Button
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              onClick={zoomOut}
              title="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              onClick={zoomIn}
              title="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </Button>
          </div>

          <div className="flex-1" />

          <Button
            variant="ghost"
            size="sm"
            className="h-7 px-2 text-xs"
            onClick={handleUndo}
            disabled={undoStack.length === 0}
            title="Undo (Cmd+Z)"
          >
            <Undo2 className="h-3 w-3 mr-1" /> Undo
          </Button>
          <Button
            variant={hasUnsaved ? "default" : "ghost"}
            size="sm"
            className="h-7 px-2 text-xs"
            onClick={handleSave}
            disabled={isSaving || !hasUnsaved}
          >
            {isSaving ? (
              <Loader2 className="h-3 w-3 mr-1 animate-spin" />
            ) : (
              <Save className="h-3 w-3 mr-1" />
            )}
            Save Corrections
          </Button>
          {onClose && (
            <Button
              variant="ghost"
              size="sm"
              className="h-7 px-2 text-xs"
              onClick={onClose}
            >
              Exit Edit
            </Button>
          )}
        </div>

        {/* ─── TRANSPORT ─── */}
        <div className="px-4 py-1.5 border-b bg-gray-50/50 flex items-center gap-2">
          <div className="flex bg-muted rounded-lg p-0.5 gap-0.5 mr-1">
            <Button
              variant={
                playbackMode === "stem" ? "secondary" : "ghost"
              }
              size="sm"
              className="h-7 px-2 text-xs"
              onClick={() => handlePlaybackModeChange("stem")}
              disabled={!audioUrl}
            >
              <Volume2 className="h-3 w-3 mr-1" /> Stem
            </Button>
            <Button
              variant={
                playbackMode === "synth" ? "secondary" : "ghost"
              }
              size="sm"
              className="h-7 px-2 text-xs"
              onClick={() => handlePlaybackModeChange("synth")}
            >
              <Piano className="h-3 w-3 mr-1" /> Synth
            </Button>
          </div>
          <Button
            variant="outline"
            size="icon"
            onClick={togglePlay}
            disabled={!canPlay || isLoading}
            className="h-7 w-7 shrink-0"
          >
            {isPlaying ? (
              <Pause className="h-3.5 w-3.5" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
          </Button>
          <span className="text-xs w-10 text-right font-mono">
            {formatTime(progress)}
          </span>
          <Slider
            value={[progress]}
            max={totalDuration || 100}
            step={0.1}
            onValueChange={handleSeek}
            className="flex-1"
          />
          <span className="text-xs w-10 font-mono">
            {formatTime(totalDuration)}
          </span>
        </div>

        {/* ─── PIANO ROLL ─── */}
        <div className="flex-1 overflow-hidden relative">
          {isLoading ? (
            <div className="absolute inset-0 flex items-center justify-center bg-white">
              <Loader2 className="h-8 w-8 animate-spin text-primary" />
              <span className="ml-2 text-sm text-muted-foreground">
                Loading...
              </span>
            </div>
          ) : error ? (
            <div className="absolute inset-0 flex items-center justify-center text-red-500">
              {error}
            </div>
          ) : (
            <div
              ref={scrollRef}
              className="w-full h-full overflow-auto"
            >
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: `${KEY_WIDTH}px ${totalW}px`,
                  gridTemplateRows: `${RULER_HEIGHT}px ${totalH}px`,
                  width: KEY_WIDTH + totalW,
                  minHeight: RULER_HEIGHT + totalH,
                }}
              >
                {/* Corner cell */}
                <div
                  className="bg-gray-100 border-b border-r"
                  style={{
                    position: "sticky",
                    top: 0,
                    left: 0,
                    zIndex: 30,
                  }}
                />

                {/* Time ruler */}
                <div
                  className="bg-gray-50 border-b relative select-none"
                  style={{
                    position: "sticky",
                    top: 0,
                    zIndex: 20,
                    width: totalW,
                    height: RULER_HEIGHT,
                  }}
                >
                  {timeMarkers.map((m, i) => (
                    <div
                      key={i}
                      className="absolute top-0 h-full flex items-end"
                      style={{ left: xFromTime(m.time) }}
                    >
                      <span
                        className={`text-[9px] pl-1 pb-0.5 ${
                          m.isMeasure
                            ? "font-semibold text-gray-700"
                            : "text-gray-400"
                        }`}
                      >
                        {m.label}
                      </span>
                    </div>
                  ))}
                  {playheadX > 0 && (
                    <div
                      className="absolute top-0 pointer-events-none"
                      style={{
                        left: playheadX,
                        width: 2,
                        height: RULER_HEIGHT,
                        backgroundColor: "#ff5500",
                      }}
                    />
                  )}
                </div>

                {/* Piano keys sidebar */}
                <div
                  className="bg-white border-r select-none overflow-hidden"
                  style={{
                    position: "sticky",
                    left: 0,
                    zIndex: 10,
                    height: totalH,
                  }}
                >
                  {pitchRows.map(({ pitch, label, black }) => (
                    <div
                      key={pitch}
                      className={`flex items-center justify-end pr-1.5 border-b text-[9px] font-mono ${
                        black
                          ? "bg-gray-800 text-gray-300 border-gray-700"
                          : "bg-white text-gray-600 border-gray-200"
                      }`}
                      style={{ height: rowH }}
                    >
                      {label}
                    </div>
                  ))}
                </div>

                {/* Grid + Notes */}
                <div
                  ref={gridRef}
                  className="relative"
                  style={{
                    width: totalW,
                    height: totalH,
                    cursor:
                      tool === "add"
                        ? "crosshair"
                        : tool === "delete"
                          ? "pointer"
                          : "default",
                    backgroundImage: gridBg,
                  }}
                  onMouseDown={handleGridMouseDown}
                  onMouseMove={handleGridMouseMove}
                  onMouseUp={handleGridMouseUp}
                  onContextMenu={handleContextMenu}
                >
                  {/* Row backgrounds */}
                  {pitchRows.map(({ pitch, black }) => (
                    <div
                      key={`row-${pitch}`}
                      className="absolute w-full border-b"
                      style={{
                        top: yFromPitch(pitch),
                        height: rowH,
                        backgroundColor: black
                          ? "#f1f5f9"
                          : "#ffffff",
                        borderColor: "#e2e8f0",
                      }}
                    />
                  ))}

                  {/* Note rectangles */}
                  {notes.map((note) => {
                    const nx = xFromTime(note.startTime)
                    const ny = yFromPitch(note.pitch)
                    const nw = Math.max(
                      6,
                      (note.endTime - note.startTime) * pxPerSec
                    )
                    const isSelected = note.id === selectedNote
                    const isUnsaved = unsavedIds.has(note.id)

                    return (
                      <div
                        key={note.id}
                        className="absolute rounded-sm"
                        style={{
                          left: nx,
                          top: ny + 1,
                          width: nw,
                          height: rowH - 2,
                          backgroundColor: isSelected
                            ? "#f97316"
                            : isUnsaved
                              ? "#f59e0b"
                              : "#3b82f6",
                          opacity: isSelected ? 1 : 0.85,
                          border: isSelected
                            ? "2px solid #c2410c"
                            : "1px solid rgba(0,0,0,0.15)",
                          zIndex: isSelected ? 15 : 10,
                          boxShadow: isSelected
                            ? "0 0 8px rgba(249,115,22,0.4)"
                            : undefined,
                          pointerEvents: "none",
                        }}
                      >
                        {/* Resize handle visual (right edge) */}
                        <div
                          className="absolute top-0 right-0 h-full"
                          style={{
                            width: 4,
                            borderRadius: "0 2px 2px 0",
                            backgroundColor: isSelected
                              ? "#c2410c"
                              : "rgba(0,0,0,0.2)",
                          }}
                        />
                        {nw > 32 && (
                          <span className="absolute inset-0 flex items-center px-1 text-[8px] text-white font-medium truncate pointer-events-none select-none leading-none">
                            {isDrums
                              ? drumClassFromPitch(note.pitch)
                              : midiToNoteName(note.pitch)}
                          </span>
                        )}
                      </div>
                    )
                  })}

                  {/* Playhead */}
                  {playheadX > 0 && (
                    <div
                      className="absolute top-0 pointer-events-none"
                      style={{
                        left: playheadX,
                        width: 2,
                        height: totalH,
                        backgroundColor: "#ff5500",
                        boxShadow: "0 0 6px rgba(255,85,0,0.5)",
                        zIndex: 20,
                      }}
                    />
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* ─── STATUS BAR ─── */}
        <div className="px-4 py-1.5 border-t bg-gray-50/50 flex items-center gap-3 text-[10px] text-muted-foreground flex-wrap">
          {selectedNoteData && (
            <span className="font-mono bg-white px-2 py-0.5 rounded border">
              {isDrums
                ? drumClassFromPitch(selectedNoteData.pitch)
                : midiToNoteName(selectedNoteData.pitch)}{" "}
              | {selectedNoteData.startTime.toFixed(2)}s -{" "}
              {selectedNoteData.endTime.toFixed(2)}s
            </span>
          )}
          {statusMsg && <span>{statusMsg}</span>}
          {hasUnsaved && (
            <span className="text-amber-600 font-medium">
              {editHistory.length} unsaved edit
              {editHistory.length !== 1 ? "s" : ""}
            </span>
          )}
          <div className="flex-1" />
          <span>Space: Play/Pause</span>
          <span>Backspace: Delete</span>
          <span>Right-click: Delete</span>
          <span>Cmd+Z: Undo</span>
          <span>Up/Down: Pitch +/- 1</span>
          <span>Shift+Up/Down: Octave</span>
          <span>N: Add mode</span>
          <span>Esc: Deselect</span>
        </div>

        {/* Hidden audio element */}
        {audioUrl && (
          <audio
            ref={audioRef}
            src={audioUrl}
            onLoadedMetadata={handleLoadedMetadata}
            onEnded={() => setIsPlaying(false)}
          />
        )}
      </div>
    </div>
  )
}
