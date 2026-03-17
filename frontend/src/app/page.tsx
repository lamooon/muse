"use client";

import { useState } from "react";
import { AudioUpload } from "@/components/audio-upload";
import { AudioPlayer } from "@/components/audio-player";
import ScoreViewer from "@/components/score-viewer";
import { StemSelector } from "@/components/stem-selector";
import { Navigation } from "@/components/navigation";
import type { TranscriptionResult, StemFiles } from "@/lib/transcription-api";

export default function HomePage() {
  const [transcriptionResult, setTranscriptionResult] =
    useState<TranscriptionResult | null>(null);
  const [, setCurrentTime] = useState(0);
  const [, setIsPlaying] = useState(false);
  const [seekTime] = useState<number | undefined>(undefined);
  const [audioFileUrl, setAudioFileUrl] = useState<string | null>(null);

  // Track which stem is currently selected
  const [selectedStem, setSelectedStem] = useState<string>("vocals");

  const handleUploadComplete = (result: TranscriptionResult) => {
    setTranscriptionResult(result);
    // Auto-select first available stem
    if (result.stems) {
      const availableStems = Object.keys(result.stems);
      if (availableStems.length > 0) {
        setSelectedStem(
          availableStems.includes("vocals") ? "vocals" : availableStems[0]
        );
      }
    }
  };

  // Get current stem's files
  const currentStemFiles: StemFiles | undefined =
    transcriptionResult?.stems?.[selectedStem];

  return (
    <div className="min-h-screen bg-background">
      <Navigation />

      <div className="p-6 space-y-6">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Panel */}
          <div className="space-y-6">
            <AudioUpload
              onTranscriptionComplete={handleUploadComplete}
              onFileSelect={(file) =>
                setAudioFileUrl(URL.createObjectURL(file))
              }
            />

            <AudioPlayer
              src={audioFileUrl}
              onTimeUpdate={setCurrentTime}
              onPlayStateChange={setIsPlaying}
              seekTime={seekTime}
            />

            {/* Stem Selector */}
            {transcriptionResult?.stems && (
              <StemSelector
                stems={transcriptionResult.stems}
                selectedStem={selectedStem}
                onSelectStem={setSelectedStem}
              />
            )}
          </div>

          {/* Right Panel - Score Display */}
          <div className="h-[600px]">
            {currentStemFiles?.musicxml || currentStemFiles?.pdf ? (
              <ScoreViewer
                key={`${transcriptionResult?.id}-${selectedStem}`}
                xmlUrl={currentStemFiles.musicxml}
                audioUrl={currentStemFiles.audio}
                midiUrl={currentStemFiles.midi}
                pdfUrl={currentStemFiles.pdf}
                stemName={selectedStem}
              />
            ) : (
              <div className="h-full flex items-center justify-center border rounded-lg bg-muted/10 p-10">
                <p className="text-muted-foreground">
                  {transcriptionResult
                    ? "Select a stem to view the score..."
                    : "Upload a file to generate the score..."}
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
