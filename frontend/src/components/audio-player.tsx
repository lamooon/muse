"use client";

import { useState, useEffect, useRef } from "react";
import { Play, Pause, SkipBack, SkipForward, Volume2, VolumeX } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";

interface AudioPlayerProps {
  src?: string | null;
  onTimeUpdate?: (time: number) => void;
  onPlayStateChange?: (isPlaying: boolean) => void;
  onDurationChange?: (duration: number) => void;
  seekTime?: number;
  /** Compact mode: inline controls without card wrapper */
  compact?: boolean;
}

export function AudioPlayer({
  src,
  onTimeUpdate,
  onPlayStateChange,
  onDurationChange,
  seekTime,
  compact,
}: AudioPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(75);
  const [muted, setMuted] = useState(false);

  useEffect(() => {
    if (
      seekTime !== undefined &&
      audioRef.current &&
      Math.abs(audioRef.current.currentTime - seekTime) > 0.5
    ) {
      audioRef.current.currentTime = seekTime;
    }
  }, [seekTime]);

  const togglePlayback = () => {
    if (!audioRef.current || !src) return;
    if (isPlaying) {
      audioRef.current.pause();
    } else {
      audioRef.current.play();
    }
    setIsPlaying(!isPlaying);
  };

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      const curr = audioRef.current.currentTime;
      setCurrentTime(curr);
      onTimeUpdate?.(curr);
    }
  };

  const handleLoadedMetadata = () => {
    if (audioRef.current) {
      const d = audioRef.current.duration;
      setDuration(d);
      onDurationChange?.(d);
    }
  };

  const handleEnded = () => setIsPlaying(false);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.volume = muted ? 0 : volume / 100;
    }
  }, [volume, muted]);

  useEffect(() => {
    onPlayStateChange?.(isPlaying);
  }, [isPlaying, onPlayStateChange]);

  const formatTime = (time: number) => {
    if (isNaN(time)) return "0:00";
    const m = Math.floor(time / 60);
    const s = Math.floor(time % 60);
    return `${m}:${s.toString().padStart(2, "0")}`;
  };

  const controls = (
    <>
      <audio
        ref={audioRef}
        src={src || undefined}
        onTimeUpdate={handleTimeUpdate}
        onLoadedMetadata={handleLoadedMetadata}
        onEnded={handleEnded}
      />

      <div className="flex items-center gap-4 w-full">
        {/* Time */}
        <span className="text-xs text-muted-foreground tabular-nums w-10 text-right">
          {formatTime(currentTime)}
        </span>

        {/* Playback controls */}
        <Button
          variant="ghost"
          size="sm"
          onClick={() => {
            if (audioRef.current) audioRef.current.currentTime -= 5;
          }}
          disabled={!src}
          className="h-8 w-8 p-0"
        >
          <SkipBack className="w-4 h-4" />
        </Button>

        <Button
          size="sm"
          className="h-9 w-9 rounded-full bg-[#f50] hover:bg-[#e04d00] text-white p-0"
          onClick={togglePlayback}
          disabled={!src}
        >
          {isPlaying ? (
            <Pause className="w-4 h-4" />
          ) : (
            <Play className="w-4 h-4 ml-0.5" />
          )}
        </Button>

        <Button
          variant="ghost"
          size="sm"
          onClick={() => {
            if (audioRef.current) audioRef.current.currentTime += 5;
          }}
          disabled={!src}
          className="h-8 w-8 p-0"
        >
          <SkipForward className="w-4 h-4" />
        </Button>

        {/* Duration */}
        <span className="text-xs text-muted-foreground tabular-nums w-10">
          {formatTime(duration)}
        </span>

        {/* Spacer */}
        <div className="flex-1" />

        {/* Volume */}
        <div className="flex items-center gap-2">
          <Button
            variant="ghost"
            size="sm"
            className="h-8 w-8 p-0"
            onClick={() => setMuted(!muted)}
          >
            {muted || volume === 0 ? (
              <VolumeX className="w-4 h-4 text-muted-foreground" />
            ) : (
              <Volume2 className="w-4 h-4 text-muted-foreground" />
            )}
          </Button>
          <Slider
            value={[muted ? 0 : volume]}
            max={100}
            step={1}
            onValueChange={(v) => {
              setVolume(v[0]);
              setMuted(false);
            }}
            className="w-24"
          />
        </div>
      </div>
    </>
  );

  if (compact) {
    return controls;
  }

  return (
    <div className="bg-white rounded-xl border border-border p-5 shadow-sm">
      <h3 className="text-sm font-medium mb-4 flex items-center gap-2">
        <Volume2 className="w-4 h-4" />
        Audio Playback
      </h3>
      {controls}
    </div>
  );
}
