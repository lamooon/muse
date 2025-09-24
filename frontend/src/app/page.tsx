"use client";

import { useState } from "react";
import { AudioUpload } from "@/components/audio-upload";
import {AudioPlayer} from "@/components/audio-player";
import ScoreViewer from "@/components/score-viewer";
import type { TranscriptionResult } from "@/lib/transcription-api";

export default function HomePage() {
  const [transcriptionResult, setTranscriptionResult] = useState<TranscriptionResult | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [seekTime, setSeekTime] = useState<number | undefined>(undefined);

  return (
    <div className="min-h-screen bg-background p-6 space-y-8">
      <h1 className="text-2xl font-bold">🎶 Music Transcriber</h1>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Left Panel - Upload + Audio Playback */}
        <div className="space-y-6">
          <AudioUpload onTranscriptionComplete={setTranscriptionResult} />

          <AudioPlayer
            onTimeUpdate={setCurrentTime}
            onPlayStateChange={setIsPlaying}
            seekTime={seekTime}
          />
        </div>

        {/* Right Panel - Score Display */}
        <div className="h-full">
          {transcriptionResult?.musicXmlUrl ? (
            <ScoreViewer
              key={transcriptionResult.id}
              musicXmlUrl={transcriptionResult.musicXmlUrl}
              midiUrl={transcriptionResult.midiUrl}
            />
          ) : (
            <p className="text-muted-foreground">
              Upload a file to generate the score...
            </p>
          )}
        </div>
      </div>
    </div>
  );
}