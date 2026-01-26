"use client"

import { useEffect, useRef, useState } from "react"
import { OpenSheetMusicDisplay } from "opensheetmusicdisplay"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Play, Pause, SkipBack, Loader2 } from "lucide-react"
import { Midi } from "@tonejs/midi"

interface ScorePlayerProps {
    xmlUrl: string
    audioUrl?: string
    midiUrl?: string // We need MIDI for timing
    stemName: string
}

export default function ScorePlayer({ xmlUrl, audioUrl, midiUrl, stemName }: ScorePlayerProps) {
    const containerRef = useRef<HTMLDivElement>(null)
    const audioRef = useRef<HTMLAudioElement>(null)
    const osmdRef = useRef<OpenSheetMusicDisplay | null>(null)

    const [isPlaying, setIsPlaying] = useState(false)
    const [isLoading, setIsLoading] = useState(true)
    const [progress, setProgress] = useState(0)
    const [duration, setDuration] = useState(0)
    const [error, setError] = useState<string | null>(null)
    const [followCursor, setFollowCursor] = useState(true)

    // Timing data from MIDI
    const [noteTimings, setNoteTimings] = useState<number[]>([])
    const nextNoteIndexRef = useRef(0)

    // Initialize OSMD and MIDI
    useEffect(() => {
        if (!containerRef.current) return

        const init = async () => {
            try {
                setIsLoading(true)
                setError(null)

                // 1. Load MusicXML (Visuals)
                const osmd = new OpenSheetMusicDisplay(containerRef.current!, {
                    autoResize: true,
                    backend: "svg",
                    drawingParameters: "compacttight", // optimizes spacing
                    drawTitle: true,
                    drawPartNames: false, // redundant with our UI
                    followCursor: true,
                })

                // Load MusicXML
                await osmd.load(xmlUrl)
                await osmd.render()

                osmd.Cursor.show()
                osmdRef.current = osmd

                // 2. Load MIDI (Timing)
                if (midiUrl) {
                    const midi = await Midi.fromUrl(midiUrl)
                    // Flatten all notes from all tracks and sort by time
                    const allNotes = midi.tracks
                        .flatMap(track => track.notes)
                        .sort((a, b) => a.time - b.time)

                    // Extract just the start times for sync
                    // Note: MusicXML chords might be a single cursor position,
                    // but MIDI has multiple notes. We might simply advance cursor
                    // for every unique timestamp or every note.
                    // Simplified strategy: Advance cursor for every note event in order.
                    // OSMD cursor "next()" moves to next visual entry.
                    // If XML and MIDI match 1:1, this works.
                    setNoteTimings(allNotes.map(n => n.time))
                }


                setIsLoading(false)
            } catch (err) {
                console.error("Score Player Init Error:", err)
                setError("Failed to load score or timing data")
                setIsLoading(false)
            }
        }

        init()

        return () => {
            // Cleanup? OSMD doesn't have a strict destroy method but we can clear ref
            osmdRef.current = null
        }
    }, [xmlUrl, midiUrl])

    // Audio Playback Controls
    const togglePlay = () => {
        if (!audioRef.current) return
        if (isPlaying) {
            audioRef.current.pause()
        } else {
            audioRef.current.play()
        }
        setIsPlaying(!isPlaying)
    }

    const handleTimeUpdate = () => {
        if (!audioRef.current || !osmdRef.current) return

        const currentTime = audioRef.current.currentTime
        setProgress(currentTime)

        // Cursor Sync Logic
        if (followCursor && noteTimings.length > 0) {
            // Find where we should be
            // We want to advance the cursor until the next note's time is in the future

            // Reset if we seeked backwards
            if (currentTime < (noteTimings[nextNoteIndexRef.current - 1] || 0)) {
                osmdRef.current.Cursor.reset()
                nextNoteIndexRef.current = 0
            }

            while (
                nextNoteIndexRef.current < noteTimings.length &&
                currentTime >= noteTimings[nextNoteIndexRef.current]
            ) {
                osmdRef.current.Cursor.next()
                nextNoteIndexRef.current++
            }
        }
    }

    const handleLoadedMetadata = () => {
        if (audioRef.current) {
            setDuration(audioRef.current.duration)
        }
    }

    const handleSeek = (value: number[]) => {
        if (audioRef.current) {
            const time = value[0]
            audioRef.current.currentTime = time
            setProgress(time)

            // Reset cursor logic on seek
            if (osmdRef.current) {
                osmdRef.current.Cursor.reset()
                nextNoteIndexRef.current = 0
                // Fast forward cursor to new time
                // We run the loop logic immediately in next update or here:
                // But handleTimeUpdate will catch it.
                // Just ensure we reset so we don't get stuck forward.
            }
        }
    }

    return (
        <div className="flex flex-col h-full bg-white rounded-lg shadow-sm">
            {/* Header / Controls */}
            <div className="flex items-center justify-between p-4 border-b bg-gray-50 rounded-t-lg">
                <h3 className="font-semibold capitalize flex items-center gap-2">
                    {stemName} <span className="text-xs font-normal text-muted-foreground">(Live)</span>
                </h3>

                <div className="flex items-center gap-4 flex-1 max-w-lg mx-4">
                    <Button
                        variant="outline"
                        size="icon"
                        onClick={togglePlay}
                        disabled={!audioUrl}
                        className="h-8 w-8 shrink-0"
                    >
                        {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                    </Button>

                    {audioUrl && (
                        <div className="flex-1 flex items-center gap-2">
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
                    )}

                    <div className="flex items-center gap-2">
                        <input
                            type="checkbox"
                            id="follow-cursor"
                            checked={followCursor}
                            onChange={(e) => setFollowCursor(e.target.checked)}
                            className="h-4 w-4 rounded border-gray-300 text-primary focus:ring-primary"
                        />
                        <label htmlFor="follow-cursor" className="text-xs font-medium cursor-pointer select-none">
                            Follow
                        </label>
                    </div>
                </div>

                <Button variant="ghost" size="icon" onClick={() => {
                    if (audioRef.current) audioRef.current.currentTime = 0;
                    if (osmdRef.current) {
                        osmdRef.current.Cursor.reset();
                        nextNoteIndexRef.current = 0;
                    }
                }}>
                    <SkipBack className="h-4 w-4" />
                </Button>
            </div>

            {/* Score / Canvas Area */}
            <div className="flex-1 overflow-auto relative bg-white p-4 min-h-[400px]">
                {isLoading && (
                    <div className="absolute inset-0 flex items-center justify-center bg-white/80 z-10">
                        <Loader2 className="h-8 w-8 animate-spin text-primary" />
                        <span className="ml-2 text-sm text-muted-foreground">Loading Score & MIDI...</span>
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

            {/* Hidden Audio Element */}
            {audioUrl && (
                <audio
                    ref={audioRef}
                    src={audioUrl}
                    onTimeUpdate={handleTimeUpdate}
                    onLoadedMetadata={handleLoadedMetadata}
                    onEnded={() => setIsPlaying(false)}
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
