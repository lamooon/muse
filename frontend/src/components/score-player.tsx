"use client"

import { useEffect, useRef, useState, useCallback } from "react"
import { OpenSheetMusicDisplay } from "opensheetmusicdisplay"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Play, Pause, SkipBack, Loader2, Volume2, Piano } from "lucide-react"
import {
  createSynthEngine,
  getInstrumentLabel,
  type SynthEngine,
} from "@/lib/synth-engine"

interface ScorePlayerProps {
  xmlUrl: string
  audioUrl?: string
  midiUrl?: string
  stemName: string
}

export default function ScorePlayer({
  xmlUrl,
  audioUrl,
  midiUrl,
  stemName,
}: ScorePlayerProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const audioRef = useRef<HTMLAudioElement>(null)
  const osmdRef = useRef<OpenSheetMusicDisplay | null>(null)

  const synthRef = useRef<SynthEngine | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)

  const [mode, setMode] = useState<"listen" | "playback">(
    audioUrl ? "listen" : "playback"
  )
  const [isPlaying, setIsPlaying] = useState(false)
  const [isLoading, setIsLoading] = useState(true)
  const [progress, setProgress] = useState(0)
  const [duration, setDuration] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [synthReady, setSynthReady] = useState(false)
  const [synthLoading, setSynthLoading] = useState(false)

  // --- Get current time based on mode ---
  const getTime = useCallback((): number => {
    if (mode === "listen") {
      return audioRef.current?.currentTime ?? 0
    }
    return synthRef.current?.getCurrentTime() ?? 0
  }, [mode])

  // --- Initialize OSMD ---
  useEffect(() => {
    if (!containerRef.current) return
    let cancelled = false

    const init = async () => {
      try {
        setIsLoading(true)
        setError(null)

        // Clear previous render (StrictMode double-mount)
        if (containerRef.current) {
          containerRef.current.innerHTML = ""
        }

        const osmd = new OpenSheetMusicDisplay(containerRef.current!, {
          autoResize: true,
          backend: "svg",
          drawingParameters: "compacttight",
          drawTitle: true,
          drawPartNames: false,
          followCursor: false,
        })

        await osmd.load(xmlUrl)
        if (cancelled) return

        await osmd.render()
        if (cancelled) return

        osmdRef.current = osmd

        setIsLoading(false)
      } catch (err) {
        if (cancelled) return
        console.error("Score Player Init Error:", err)
        setError("Failed to load score")
        setIsLoading(false)
      }
    }

    init()

    return () => {
      cancelled = true
      osmdRef.current = null
    }
  }, [xmlUrl])

  // --- Audio duration for Listen mode ---
  const handleLoadedMetadata = () => {
    if (audioRef.current) {
      setDuration(audioRef.current.duration)
    }
  }

  // --- Progress update loop ---
  useEffect(() => {
    if (!isPlaying) return
    let rafId: number

    function tick() {
      const t = getTime()
      setProgress(t)

      // Detect synth playback end
      if (mode === "playback" && synthRef.current) {
        const dur = synthRef.current.getDuration()
        if (dur > 0 && t >= dur) {
          synthRef.current.stop()
          setIsPlaying(false)
          return
        }
      }

      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)

    return () => cancelAnimationFrame(rafId)
  }, [isPlaying, getTime, mode])

  // --- When the MIDI URL changes (e.g. after an edit save), drop the old
  //     synth so the Playback tab reloads from the new file. ---
  useEffect(() => {
    synthRef.current?.stop()
    synthRef.current?.dispose()
    synthRef.current = null
    setSynthReady(false)
    setIsPlaying(false)
    setProgress(0)
  }, [midiUrl])

  // --- Load synth when switching to Playback tab ---
  useEffect(() => {
    if (mode !== "playback" || !midiUrl || synthReady) return

    let cancelled = false
    const loadSynth = async () => {
      setSynthLoading(true)
      try {
        if (!audioContextRef.current || audioContextRef.current.state === "closed") {
          audioContextRef.current = new AudioContext()
        }
        const engine = createSynthEngine(audioContextRef.current)
        await engine.load(stemName, midiUrl)
        if (cancelled) return
        synthRef.current = engine
        setDuration(engine.getDuration())
        setSynthReady(true)
      } catch (err) {
        if (cancelled) return
        console.error("Synth load error:", err)
        setError("Synth unavailable — try Listen mode")
      } finally {
        if (!cancelled) setSynthLoading(false)
      }
    }

    loadSynth()

    return () => {
      cancelled = true
    }
  }, [mode, midiUrl, stemName, synthReady])

  // --- Cleanup audio + synth on unmount ---
  useEffect(() => {
    const audioEl = audioRef.current

    return () => {
      // Stop and reset audio element so it doesn't bleed into next stem
      if (audioEl) {
        audioEl.pause()
        audioEl.currentTime = 0
      }
      synthRef.current?.stop()
      synthRef.current?.dispose()
      if (audioContextRef.current?.state !== "closed") {
        audioContextRef.current?.close()
      }
    }
  }, [])

  // --- Play / Pause ---
  const togglePlay = async () => {
    if (mode === "listen") {
      if (!audioRef.current) return
      if (isPlaying) {
        audioRef.current.pause()
        setIsPlaying(false)
      } else {
        try {
          await audioRef.current.play()
        } catch {
          return // autoplay blocked
        }
        setIsPlaying(true)
      }
    } else {
      const synth = synthRef.current
      if (!synth) return
      if (isPlaying) {
        synth.pause()
        setIsPlaying(false)
      } else {
        await synth.play()
        setIsPlaying(true)
      }
    }
  }

  // --- Seek ---
  const handleSeek = (value: number[]) => {
    const time = value[0]
    setProgress(time)

    if (mode === "listen" && audioRef.current) {
      audioRef.current.currentTime = time
    } else if (mode === "playback" && synthRef.current) {
      synthRef.current.seekTo(time)
    }

  }

  // --- Reset ---
  const handleReset = () => {
    if (isPlaying) {
      if (mode === "listen") audioRef.current?.pause()
      else synthRef.current?.stop()
  
      setIsPlaying(false)
    }

    setProgress(0)
    if (mode === "listen" && audioRef.current) {
      audioRef.current.currentTime = 0
    } else if (mode === "playback" && synthRef.current) {
      synthRef.current.seekTo(0)
    }


  }

  // --- Tab switch ---
  const handleModeChange = (newMode: string) => {
    if (newMode === mode) return

    // Stop current playback
    if (isPlaying) {
      if (mode === "listen") audioRef.current?.pause()
      else synthRef.current?.stop()
  
      setIsPlaying(false)
    }

    const newM = newMode as "listen" | "playback"
    setMode(newM)
    setProgress(0)

    // Reset underlying audio/synth position to match visual progress
    if (audioRef.current) {
      audioRef.current.currentTime = 0
    }
    if (synthRef.current) {
      synthRef.current.seekTo(0)
    }

    // Update duration for new mode
    if (newM === "listen" && audioRef.current) {
      setDuration(audioRef.current.duration || 0)
    } else if (newM === "playback" && synthRef.current) {
      setDuration(synthRef.current.getDuration())
    }

    // Reset cursor

  }

  // --- Audio ended ---
  const handleAudioEnded = () => {
    setIsPlaying(false)

  }

  const canPlay =
    mode === "listen" ? !!audioUrl : synthReady
  const showLoading = isLoading || (mode === "playback" && synthLoading)

  return (
    <div className="flex flex-col h-full bg-white rounded-lg shadow-sm">
      {/* Header */}
      <div className="p-4 border-b bg-gray-50 rounded-t-lg space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold capitalize flex items-center gap-2">
            {stemName}{" "}
            <span className="text-xs font-normal text-muted-foreground">
              (Live)
            </span>
          </h3>
          <Button variant="ghost" size="icon" onClick={handleReset}>
            <SkipBack className="h-4 w-4" />
          </Button>
        </div>

        {/* Tabs: Listen / Playback */}
        <Tabs value={mode} onValueChange={handleModeChange}>
          <TabsList className="w-full">
            <TabsTrigger
              value="listen"
              disabled={!audioUrl}
              className="flex-1 gap-1.5"
            >
              <Volume2 className="h-3.5 w-3.5" />
              Listen
            </TabsTrigger>
            <TabsTrigger
              value="playback"
              disabled={!midiUrl}
              className="flex-1 gap-1.5"
            >
              <Piano className="h-3.5 w-3.5" />
              Playback
              {synthReady && (
                <span className="text-[10px] font-normal text-muted-foreground ml-1">
                  {getInstrumentLabel(stemName)}
                </span>
              )}
            </TabsTrigger>
          </TabsList>
        </Tabs>

        {/* Transport controls */}
        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            size="icon"
            onClick={togglePlay}
            disabled={!canPlay || showLoading}
            className="h-8 w-8 shrink-0"
          >
            {isPlaying ? (
              <Pause className="h-4 w-4" />
            ) : (
              <Play className="h-4 w-4" />
            )}
          </Button>

          <span className="text-xs w-10 text-right font-mono">
            {formatTime(progress)}
          </span>
          <Slider
            value={[progress]}
            max={duration || 100}
            step={0.1}
            onValueChange={handleSeek}
            className="flex-1"
          />
          <span className="text-xs w-10 font-mono">
            {formatTime(duration)}
          </span>

        </div>
      </div>

      {/* Score area */}
      <div className="flex-1 overflow-auto relative bg-white p-4 min-h-[400px]">
        {showLoading && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/80 z-10">
            <Loader2 className="h-8 w-8 animate-spin text-primary" />
            <span className="ml-2 text-sm text-muted-foreground">
              {synthLoading ? "Loading synth samples..." : "Loading score..."}
            </span>
          </div>
        )}

        {error ? (
          <div className="flex items-center justify-center h-full text-red-500">
            {error}
          </div>
        ) : (
          <div ref={containerRef} className="w-full" />
        )}
      </div>

      {/* Hidden audio element for Listen mode */}
      {audioUrl && (
        <audio
          ref={audioRef}
          src={audioUrl}
          onLoadedMetadata={handleLoadedMetadata}
          onEnded={handleAudioEnded}
        />
      )}
    </div>
  )
}

function formatTime(seconds: number) {
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  return `${mins}:${secs.toString().padStart(2, "0")}`
}
