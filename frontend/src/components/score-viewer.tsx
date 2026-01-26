"use client";

import { useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Music, ZoomIn, ZoomOut, RotateCcw, Download, FileText, PlayCircle } from "lucide-react";
import ScorePlayer from "./score-player";

interface ScoreViewerProps {
  pdfUrl?: string; // made optional
  xmlUrl?: string;
  audioUrl?: string;
  midiUrl?: string;
  stemName: string;
}

export default function ScoreViewer({ pdfUrl, xmlUrl, audioUrl, midiUrl, stemName }: ScoreViewerProps) {
  const [zoom, setZoom] = useState(100);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"player" | "pdf">(xmlUrl ? "player" : "pdf"); // Default to player if XML exists

  const handleZoomIn = () => setZoom((prev) => Math.min(prev + 25, 200));
  const handleZoomOut = () => setZoom((prev) => Math.max(prev - 25, 50));
  const handleResetZoom = () => setZoom(100);

  const handleDownload = () => {
    if (pdfUrl) {
      window.open(pdfUrl, "_blank");
    }
  };

  return (
    <Card className="h-full flex flex-col">
      <CardHeader className="pb-3 border-b bg-gray-50/50">
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2 text-lg">
            <Music className="h-5 w-5" />
            {stemName} Score
          </CardTitle>

          <div className="flex items-center gap-2">
            {/* View Mode Toggle */}
            <div className="flex bg-muted rounded-lg p-1 mr-2">
              <Button
                variant={viewMode === "player" ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setViewMode("player")}
                disabled={!xmlUrl}
              >
                <PlayCircle className="h-3 w-3 mr-1" /> Player
              </Button>
              <Button
                variant={viewMode === "pdf" ? "secondary" : "ghost"}
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setViewMode("pdf")}
                disabled={!pdfUrl}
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
              disabled={!pdfUrl}
              title="Download PDF"
            >
              <Download className="h-4 w-4" />
            </Button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="flex-1 p-0 overflow-hidden">
        {viewMode === "player" && xmlUrl ? (
          <div className="h-full overflow-hidden p-4">
            <ScorePlayer
              xmlUrl={xmlUrl}
              audioUrl={audioUrl}
              midiUrl={midiUrl}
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
            ) : pdfUrl ? (
              <iframe
                src={`${pdfUrl}#zoom=${zoom}`}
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
      </CardContent>
    </Card>
  );
}