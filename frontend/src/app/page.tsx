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

  const currentStemFiles: StemFiles | undefined =
    transcriptionResult?.stems?.[selectedStem];

  const handleFullScoreUpdate = (urls: { midi?: string; musicxml?: string; pdf?: string }) => {
    setTranscriptionResult((prev) => {
      if (!prev?.stems) return prev;
      return {
        ...prev,
        stems: {
          ...prev.stems,
          full_score: {
            ...prev.stems.full_score,
            midi: urls.midi || prev.stems.full_score?.midi,
            musicxml: urls.musicxml || prev.stems.full_score?.musicxml,
            pdf: urls.pdf || prev.stems.full_score?.pdf,
          },
        },
      };
    });
  };

  return (
    <div className="min-h-screen bg-background">
      <Navigation />

      <div className="max-w-[1600px] mx-auto px-6 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Panel */}
          <div className="lg:col-span-5 space-y-5">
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

            {transcriptionResult?.stems && (
              <StemSelector
                stems={transcriptionResult.stems}
                selectedStem={selectedStem}
                onSelectStem={setSelectedStem}
              />
            )}
          </div>

          {/* Right Panel - Score Display */}
          <div className="lg:col-span-7 h-[750px]">
            {currentStemFiles?.musicxml || currentStemFiles?.pdf ? (
              <ScoreViewer
                key={`${transcriptionResult?.id}-${selectedStem}`}
                xmlUrl={currentStemFiles.musicxml}
                audioUrl={currentStemFiles.audio}
                midiUrl={currentStemFiles.midi}
                pdfUrl={currentStemFiles.pdf}
                stemName={selectedStem}
                jobId={transcriptionResult?.id}
                onFullScoreUpdate={handleFullScoreUpdate}
              />
            ) : (
              <div className="h-full flex flex-col items-center justify-center rounded-xl bg-white border border-border shadow-sm p-10">
                {/* Decorative score illustration */}
                <div className="mb-6 opacity-[0.08]">
                  <svg width="200" height="120" viewBox="0 0 200 120" fill="none">
                    {/* Staff lines */}
                    {[28, 40, 52, 64, 76].map((y) => (
                      <line key={y} x1="10" y1={y} x2="190" y2={y} stroke="currentColor" strokeWidth="1.5" />
                    ))}
                    {/* Treble clef hint */}
                    <path d="M30 76c0-24 12-48 12-48s-8 12-8 24c0 8 4 16 10 16s10-8 10-20c0-16-8-28-14-28" stroke="currentColor" strokeWidth="2.5" fill="none" strokeLinecap="round" />
                    {/* Notes */}
                    <ellipse cx="70" cy="64" rx="7" ry="5" fill="currentColor" transform="rotate(-15 70 64)" />
                    <line x1="77" y1="64" x2="77" y2="32" stroke="currentColor" strokeWidth="2" />
                    <ellipse cx="100" cy="52" rx="7" ry="5" fill="currentColor" transform="rotate(-15 100 52)" />
                    <line x1="107" y1="52" x2="107" y2="20" stroke="currentColor" strokeWidth="2" />
                    <ellipse cx="130" cy="58" rx="7" ry="5" fill="currentColor" transform="rotate(-15 130 58)" />
                    <line x1="137" y1="58" x2="137" y2="26" stroke="currentColor" strokeWidth="2" />
                    <ellipse cx="160" cy="46" rx="7" ry="5" fill="currentColor" transform="rotate(-15 160 46)" />
                    <line x1="167" y1="46" x2="167" y2="14" stroke="currentColor" strokeWidth="2" />
                  </svg>
                </div>
                <p className="text-muted-foreground text-sm">
                  {transcriptionResult
                    ? "Select a stem to view the score"
                    : "Upload a file to generate the score"}
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
