"use client";

import { useEffect, useRef, useState, useCallback } from "react";

interface WaveformVisualizerProps {
  /** Blob URL or file URL for the audio */
  audioUrl: string | null;
  /** Current playback time in seconds */
  currentTime: number;
  /** Total duration in seconds */
  duration: number;
  /** Called when user clicks on waveform to seek */
  onSeek?: (time: number) => void;
}

export function WaveformVisualizer({
  audioUrl,
  currentTime,
  duration,
  onSeek,
}: WaveformVisualizerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [waveformData, setWaveformData] = useState<number[]>([]);
  const [hoveredPosition, setHoveredPosition] = useState<number | null>(null);

  // Decode audio file into waveform peaks
  useEffect(() => {
    if (!audioUrl) {
      setWaveformData([]);
      return;
    }

    const audioContext = new AudioContext();

    fetch(audioUrl)
      .then((res) => res.arrayBuffer())
      .then((buffer) => audioContext.decodeAudioData(buffer))
      .then((audioBuffer) => {
        const rawData = audioBuffer.getChannelData(0);
        const samples = 200; // number of bars
        const blockSize = Math.floor(rawData.length / samples);
        const peaks: number[] = [];

        for (let i = 0; i < samples; i++) {
          let sum = 0;
          for (let j = 0; j < blockSize; j++) {
            sum += Math.abs(rawData[i * blockSize + j]);
          }
          peaks.push(sum / blockSize);
        }

        // Normalize to 0-1
        const max = Math.max(...peaks);
        const normalized = max > 0 ? peaks.map((p) => p / max) : peaks;
        setWaveformData(normalized);
        audioContext.close();
      })
      .catch((err) => {
        console.error("Failed to decode audio for waveform:", err);
        audioContext.close();
      });
  }, [audioUrl]);

  // Draw waveform on canvas
  const drawWaveform = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container || waveformData.length === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = container.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const barCount = waveformData.length;
    const barWidth = rect.width / barCount;
    const barGap = Math.max(1, barWidth * 0.2);
    const progress = duration > 0 ? currentTime / duration : 0;
    const hoverProgress = hoveredPosition;

    for (let i = 0; i < barCount; i++) {
      const x = i * barWidth;
      const barProgress = i / barCount;
      const height = Math.max(2, waveformData[i] * (rect.height - 4));
      const y = (rect.height - height) / 2;

      // Color: played = orange, unplayed = gray, hovered region = lighter orange
      if (barProgress <= progress) {
        ctx.fillStyle = "#f50";
      } else if (hoverProgress !== null && barProgress <= hoverProgress) {
        ctx.fillStyle = "rgba(255, 85, 0, 0.35)";
      } else {
        ctx.fillStyle = "#d4d4d4";
      }

      ctx.beginPath();
      ctx.roundRect(
        x + barGap / 2,
        y,
        Math.max(1, barWidth - barGap),
        height,
        1.5
      );
      ctx.fill();
    }
  }, [waveformData, currentTime, duration, hoveredPosition]);

  useEffect(() => {
    drawWaveform();
  }, [drawWaveform]);

  // Redraw on resize
  useEffect(() => {
    const handleResize = () => drawWaveform();
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, [drawWaveform]);

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!onSeek || duration <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const fraction = (e.clientX - rect.left) / rect.width;
    onSeek(fraction * duration);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setHoveredPosition((e.clientX - rect.left) / rect.width);
  };

  const handleMouseLeave = () => setHoveredPosition(null);

  if (!audioUrl) {
    // Placeholder waveform bars
    return (
      <div className="w-full h-20 flex items-center justify-center gap-[3px] opacity-30">
        {Array.from({ length: 60 }).map((_, i) => {
          const h = 8 + Math.sin(i * 0.3) * 20 + Math.random() * 12;
          return (
            <div
              key={i}
              className="w-[3px] rounded-full bg-muted-foreground/40"
              style={{ height: `${h}px` }}
            />
          );
        })}
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="w-full h-20 relative cursor-pointer"
      onClick={handleClick}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
    >
      <canvas
        ref={canvasRef}
        className="w-full h-full"
        style={{ display: "block" }}
      />
      {/* Time tooltip on hover */}
      {hoveredPosition !== null && duration > 0 && (
        <div
          className="absolute -top-7 px-2 py-0.5 bg-foreground text-background text-xs rounded pointer-events-none"
          style={{
            left: `${hoveredPosition * 100}%`,
            transform: "translateX(-50%)",
          }}
        >
          {formatTime(hoveredPosition * duration)}
        </div>
      )}
    </div>
  );
}

function formatTime(time: number): string {
  if (isNaN(time)) return "0:00";
  const m = Math.floor(time / 60);
  const s = Math.floor(time % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}
