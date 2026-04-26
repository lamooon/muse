"use client";

import { useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Music, ZoomIn, ZoomOut, Download, FileText, PlayCircle, Pencil } from "lucide-react";
import ScorePlayer from "./score-player";
import ScoreEditor from "./score-editor";

interface ScoreViewerProps {
  pdfUrl?: string; // made optional
  xmlUrl?: string;
  audioUrl?: string;
  midiUrl?: string;
  stemName: string;
  jobId?: string;
  onFullScoreUpdate?: (urls: { midi?: string; musicxml?: string; pdf?: string }) => void;
}

function stemLabel(stem: string): string {
  if (stem === "full_score") return "Full";
  if (stem === "other") return "Chords";
  return stem.charAt(0).toUpperCase() + stem.slice(1);
}

export default function ScoreViewer({ pdfUrl, xmlUrl, audioUrl, midiUrl, stemName, jobId, onFullScoreUpdate }: ScoreViewerProps) {
  const [zoom, setZoom] = useState(100);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"player" | "pdf" | "edit">(xmlUrl ? "player" : "pdf");
  const [currentXmlUrl, setCurrentXmlUrl] = useState(xmlUrl);
  const [currentMidiUrl, setCurrentMidiUrl] = useState(midiUrl);
  const [currentPdfUrl, setCurrentPdfUrl] = useState(pdfUrl);

  const handleZoomIn = () => setZoom((prev) => Math.min(prev + 25, 200));
  const handleZoomOut = () => setZoom((prev) => Math.max(prev - 25, 50));
  const handleDownload = () => {
    if (currentPdfUrl) {
      window.open(currentPdfUrl, "_blank");
    }
  };

  const handleEditorSave = (urls: { xmlUrl: string; midiUrl: string; pdfUrl?: string; fullScore?: { midi?: string; musicxml?: string; pdf?: string } }) => {
    // Append a cache-buster so the second edit (which reuses the same
    // {stem}_corrected.* path) still forces the player, PDF iframe, and
    // OSMD renderer to refetch instead of serving the pre-edit version.
    const bust = (u?: string) => (u ? `${u}${u.includes("?") ? "&" : "?"}v=${Date.now()}` : u);
    setCurrentXmlUrl(bust(urls.xmlUrl));
    setCurrentMidiUrl(bust(urls.midiUrl));
    if (urls.pdfUrl) setCurrentPdfUrl(bust(urls.pdfUrl));
    if (urls.fullScore && onFullScoreUpdate) {
      onFullScoreUpdate({
        midi: bust(urls.fullScore.midi),
        musicxml: bust(urls.fullScore.musicxml),
        pdf: bust(urls.fullScore.pdf),
      });
    }
    setViewMode("player");
  };

  return (
    <Card className="h-full flex flex-col">
      <CardHeader className="pb-3 border-b bg-gray-50/50">
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2 text-lg">
            <Music className="h-5 w-5" />
            {stemLabel(stemName)} Score
          </CardTitle>

          <div className="flex items-center gap-2">
            {/* View Mode Toggle */}
            <div className="flex bg-muted rounded-lg p-1 mr-2">
              <Button
                variant={viewMode === "player" ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setViewMode("player")}
                disabled={!currentXmlUrl}
              >
                <PlayCircle className="h-3 w-3 mr-1" /> Player
              </Button>
              <Button
                variant={viewMode === "edit" ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setViewMode("edit")}
                disabled={!currentXmlUrl || !jobId || stemName === "full_score"}
              >
                <Pencil className="h-3 w-3 mr-1" /> Edit
              </Button>
              <Button
                variant={viewMode === "pdf" ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setViewMode("pdf")}
                disabled={!currentPdfUrl}
              >
                <FileText className="h-3 w-3 mr-1" /> PDF
              </Button>
            </div>

            {viewMode === "pdf" && (
              <div className="flex items-center gap-1 rounded-md border p-1 bg-white">
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7"
                  onClick={handleZoomOut}
                >
                  <ZoomOut className="h-4 w-4" />
                </Button>
                <span className="w-12 text-center text-sm">{zoom}%</span>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7"
                  onClick={handleZoomIn}
                >
                  <ZoomIn className="h-4 w-4" />
                </Button>
              </div>
            )}

            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              onClick={handleDownload}
              disabled={!currentPdfUrl}
              title="Download PDF"
            >
              <Download className="h-4 w-4" />
            </Button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="flex-1 p-0 overflow-hidden">
        {/* Player / PDF view (always render the active non-edit view) */}
        {(viewMode === "player" || viewMode === "edit") && currentXmlUrl ? (
          <div
            className="h-full overflow-hidden p-4"
            onDoubleClick={() => {
              if (currentXmlUrl && jobId && stemName !== "full_score") {
                setViewMode("edit");
              }
            }}
          >
            <ScorePlayer
              xmlUrl={currentXmlUrl}
              audioUrl={audioUrl}
              midiUrl={currentMidiUrl}
              stemName={stemName}
            />
          </div>
        ) : (
          // PDF VIEW
          <div
            className="relative h-full overflow-auto bg-gray-50 p-4"
          >
            {error ? (
              <div className="flex h-full items-center justify-center">
                <p className="text-red-500">{error}</p>
              </div>
            ) : currentPdfUrl ? (
              <iframe
                src={`${currentPdfUrl}#zoom=${zoom}`}
                className="h-full w-full rounded shadow-sm border"
                style={{ transformOrigin: "top left" }}
                onError={() => setError("Failed to load PDF")}
              />
            ) : (
              <div className="flex h-full items-center justify-center text-muted-foreground">
                <p>No score available. Upload and process an audio file to see the score.</p>
              </div>
            )}
          </div>
        )}

        {/* Piano roll editor as full-screen overlay */}
        {viewMode === "edit" && currentXmlUrl && jobId && (
          <ScoreEditor
            xmlUrl={currentXmlUrl}
            audioUrl={audioUrl}
            midiUrl={currentMidiUrl}
            stemName={stemName}
            jobId={jobId}
            onClose={() => setViewMode("player")}
            onSave={handleEditorSave}
          />
        )}
      </CardContent>
    </Card>
  );
}
