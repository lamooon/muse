"use client"

import { useState, useEffect } from "react"
import { Play, Pause, SkipBack, SkipForward, Volume2, Settings } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Slider } from "@/components/ui/slider"

interface AudioPlayerProps {
  onTimeUpdate?: (time: number) => void
  onPlayStateChange?: (isPlaying: boolean) => void
  seekTime?: number
}

export function AudioPlayer({ onTimeUpdate, onPlayStateChange, seekTime }: AudioPlayerProps) {
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration] = useState(16) // demo duration
  const [volume, setVolume] = useState(75)

  // Handle external seek
  useEffect(() => {
    if (seekTime !== undefined && seekTime !== currentTime) {
      setCurrentTime(seekTime)
    }
  }, [seekTime, currentTime])

  // Handle counter playback
  useEffect(() => {
    let interval: NodeJS.Timeout | undefined
    if (isPlaying) {
      interval = setInterval(() => {
        setCurrentTime((prev) => {
          const newTime = Math.min(prev + 0.1, duration)
          if (newTime >= duration) {
            setIsPlaying(false)
          }
          return newTime
        })
      }, 100)
    }
    return () => interval && clearInterval(interval)
  }, [isPlaying, duration])

  // 🔑 Notify parent separately
  useEffect(() => {
    onTimeUpdate?.(currentTime)
  }, [currentTime, onTimeUpdate])

  useEffect(() => {
    onPlayStateChange?.(isPlaying)
  }, [isPlaying, onPlayStateChange])

  const togglePlayback = () => setIsPlaying(!isPlaying)
  const handleSeek = (value: number[]) => setCurrentTime(value[0])

  // Random waveform
  const waveformBars = Array.from({ length: 40 }, (_, i) => ({
    id: i,
    height: Math.random() * 80 + 20,
    delay: Math.random() * 2,
  }))

  const formatTime = (time: number) => {
    const m = Math.floor(time / 60)
    const s = Math.floor(time % 60)
    return `${m}:${s.toString().padStart(2, "0")}`
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Volume2 className="w-5 h-5" />
          Audio Playback
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <div
              className={`w-2 h-2 rounded-full ${
                isPlaying ? "bg-green-500 animate-pulse" : "bg-gray-400"
              }`}
            />
            {isPlaying ? "Playing" : "Paused"}
          </div>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Waveform */}
        <div className="h-24 bg-muted/30 rounded-lg flex items-end justify-center gap-1 p-4 relative">
          {waveformBars.map((bar) => (
            <div
              key={bar.id}
              className={`w-1 bg-primary/60 rounded-full transition-all duration-300 ${
                isPlaying ? "waveform-bar" : ""
              }`}
              style={{ height: `${bar.height}%`, animationDelay: `${bar.delay}s` }}
            />
          ))}
          <div
            className="absolute top-0 left-4 bottom-0 bg-primary/20 transition-all duration-100"
            style={{ width: `${(currentTime / duration) * 100}%` }}
          />
        </div>

        {/* Progress */}
        <div className="space-y-2">
          <Slider value={[currentTime]} max={duration} step={0.1} onValueChange={handleSeek} />
          <div className="flex justify-between text-sm text-muted-foreground">
            <span>{formatTime(currentTime)}</span>
            <span>{formatTime(duration)}</span>
          </div>
        </div>

        {/* Controls */}
        <div className="flex items-center justify-center gap-4">
          <Button variant="outline" size="sm" onClick={() => handleSeek([Math.max(0, currentTime - 5)])}>
            <SkipBack className="w-4 h-4" />
          </Button>
          <Button size="lg" className="w-12 h-12 rounded-full pulse-glow" onClick={togglePlayback}>
            {isPlaying ? <Pause className="w-6 h-6" /> : <Play className="w-6 h-6 ml-0.5" />}
          </Button>
          <Button variant="outline" size="sm" onClick={() => handleSeek([Math.min(duration, currentTime + 5)])}>
            <SkipForward className="w-4 h-4" />
          </Button>
        </div>

        {/* Volume */}
        <div className="flex items-center gap-4">
          <Volume2 className="w-4 h-4 text-muted-foreground" />
          <Slider value={[volume]} max={100} step={1} onValueChange={(v) => setVolume(v[0])} className="flex-1" />
          <Button variant="outline" size="sm">
            <Settings className="w-4 h-4" />
          </Button>
        </div>

        {/* Info */}
        <div className="text-center space-y-1">
          <p className="font-medium">Demo Track</p>
          <p className="text-sm text-muted-foreground">
            {isPlaying ? "Playing with score sync" : "Click play to start"}
          </p>
        </div>
      </CardContent>
    </Card>
  )
}