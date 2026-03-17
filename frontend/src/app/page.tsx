"use client";

import { useState } from "react";
import { AudioUpload } from "@/components/audio-upload";
import { AudioPlayer } from "@/components/audio-player";
import ScoreViewer from "@/components/score-viewer";
import { StemSelector } from "@/components/stem-selector";
import { WaveformVisualizer } from "@/components/waveform-visualizer";
import { Navigation } from "@/components/navigation";
import type { TranscriptionResult, StemFiles } from "@/lib/transcription-api";

export default function HomePage() {
  const [transcriptionResult, setTranscriptionResult] =
    useState<TranscriptionResult | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [, setIsPlaying] = useState(false);
  const [seekTime, setSeekTime] = useState<number | undefined>(undefined);
  const [audioFileUrl, setAudioFileUrl] = useState<string | null>(null);
  const [duration, setDuration] = useState(0);

  // Track which stem is currently selected
  const [selectedStem, setSelectedStem] = useState<string>("vocals");

  const handleUploadComplete = (result: TranscriptionResult) => {
    setTranscriptionResult(result);
    if (result.stems) {
      const availableStems = Object.keys(result.stems);
      if (availableStems.length > 0) {
        setSelectedStem(
          availableStems.includes("vocals") ? "vocals" : availableStems[0]
        );
      }
    }
  };

  const handleWaveformSeek = (time: number) => {
    setSeekTime(time);
    // Reset seekTime after a tick so future clicks on same position work
    setTimeout(() => setSeekTime(undefined), 50);
  };

  // Get current stem's files
  const currentStemFiles: StemFiles | undefined =
    transcriptionResult?.stems?.[selectedStem];

  const hasResults = !!transcriptionResult;

  return (
    <div className="min-h-screen bg-background">
      <Navigation />

      <main className="max-w-7xl mx-auto px-6 py-8">
        {/* Hero section — only before upload */}
        {!hasResults && !audioFileUrl && (
          <div className="text-center mb-10">
            <h1 className="text-4xl font-bold tracking-tight text-foreground mb-3">
              Turn audio into sheet music
            </h1>
            <p className="text-lg text-muted-foreground max-w-xl mx-auto">
              Upload a song and Muse will separate instruments, transcribe each
              part, and generate downloadable scores.
            </p>
          </div>
        )}

        {/* Upload section */}
        <div className={`${hasResults ? "" : "max-w-2xl mx-auto"} mb-8`}>
          <AudioUpload
            onTranscriptionComplete={handleUploadComplete}
            onFileSelect={(file) => setAudioFileUrl(URL.createObjectURL(file))}
          />
        </div>

        {/* Waveform + Player — shown once a file is selected */}
        {audioFileUrl && (
          <div className="bg-white rounded-xl border border-border p-5 mb-8 shadow-sm">
            <WaveformVisualizer
              audioUrl={audioFileUrl}
              currentTime={currentTime}
              duration={duration}
              onSeek={handleWaveformSeek}
            />
            <div className="mt-4">
              <AudioPlayer
                src={audioFileUrl}
                onTimeUpdate={setCurrentTime}
                onPlayStateChange={setIsPlaying}
                onDurationChange={setDuration}
                seekTime={seekTime}
                compact
              />
            </div>
          </div>
        )}

        {/* Results: Stems + Score Viewer */}
        {hasResults && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Left: Stem Selector */}
            <div className="lg:col-span-1">
              {transcriptionResult?.stems && (
                <StemSelector
                  stems={transcriptionResult.stems}
                  selectedStem={selectedStem}
                  onSelectStem={setSelectedStem}
                />
              )}
            </div>

            {/* Right: Score Display */}
            <div className="lg:col-span-2 h-[600px]">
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
                <div className="h-full flex flex-col items-center justify-center border border-dashed border-border rounded-xl bg-white p-10">
                  <div className="w-16 h-16 rounded-full bg-muted flex items-center justify-center mb-4">
                    <svg
                      className="w-8 h-8 text-muted-foreground"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                      strokeWidth={1.5}
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        d="M9 9l10.5-3m0 6.553v3.75a2.25 2.25 0 01-1.632 2.163l-1.32.377a1.803 1.803 0 11-.99-3.467l2.31-.66a2.25 2.25 0 001.632-2.163zm0 0V4.5A2.25 2.25 0 0116.5 2.25H21v2.25m-10.5 6l10.5-3"
                      />
                    </svg>
                  </div>
                  <p className="text-muted-foreground text-sm">
                    Select a stem to view its score
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
