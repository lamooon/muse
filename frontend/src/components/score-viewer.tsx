"use client";

import { useEffect, useRef, useState } from "react";
import { FileText, Download, ZoomIn, ZoomOut, RotateCcw, Play, Pause } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

import { OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import * as Tone from "tone";
import Soundfont from "soundfont-player";

interface ScoreViewerProps {
  musicXmlUrl?: string;
  midiUrl?: string;
}

export default function ScoreViewer({ musicXmlUrl, midiUrl }: ScoreViewerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const osmdRef = useRef<OpenSheetMusicDisplay | null>(null);

  const [zoom, setZoom] = useState(100);
  const [ready, setReady] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const audioCtxRef = useRef<AudioContext | null>(null);

  useEffect(() => {
    if (!musicXmlUrl || !containerRef.current) return;

    async function load() {
      const osmd = new OpenSheetMusicDisplay(containerRef.current as HTMLElement, {
        autoResize: true,
        backend: "svg",
      });
      const xml = await fetch(musicXmlUrl as string).then((r) => r.text());
      await osmd.load(xml);
      await osmd.render();
      osmd.cursor.show();
      osmdRef.current = osmd;
      setReady(true);
    }

    load();
  }, [musicXmlUrl]);

  async function togglePlay() {
    if (!midiUrl || !osmdRef.current) return;
    if (!audioCtxRef.current) audioCtxRef.current = new AudioContext();

    if (isPlaying) {
      Tone.Transport.stop();
      setIsPlaying(false);
      return;
    }

    osmdRef.current.cursor.reset();

    const midiArrayBuffer = await fetch(midiUrl as string).then((r) => r.arrayBuffer());
    const { Midi } = await import("@tonejs/midi");
    const midi = new Midi(midiArrayBuffer);

    const synth = await Soundfont.instrument(audioCtxRef.current, "acoustic_grand_piano");

    Tone.Transport.cancel();
    midi.tracks.forEach((track) => {
      track.notes.forEach((note) => {
        Tone.Transport.schedule(() => {
          synth.play(note.name, audioCtxRef.current!.currentTime, { duration: note.duration });
          osmdRef.current?.cursor.next();
        }, note.time);
      });
    });

    Tone.Transport.start();
    setIsPlaying(true);
  }

  return (
    <Card className="h-full flex flex-col">
      <CardHeader className="flex items-center justify-between">
        <CardTitle className="flex items-center gap-2">
          <FileText className="w-5 h-5" />
          Music Score
        </CardTitle>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setZoom(Math.max(50, zoom - 25))}>
            <ZoomOut className="w-4 h-4" />
          </Button>
          <span className="text-sm font-medium min-w-[3rem] text-center">{zoom}%</span>
          <Button variant="outline" size="sm" onClick={() => setZoom(Math.min(200, zoom + 25))}>
            <ZoomIn className="w-4 h-4" />
          </Button>
          <Button variant="outline" size="sm" onClick={() => setZoom(100)}>
            <RotateCcw className="w-4 h-4" />
          </Button>
          {musicXmlUrl && (
            <a href={musicXmlUrl} target="_blank" rel="noopener noreferrer">
              <Button variant="outline" size="sm">
                <Download className="w-4 h-4" />
              </Button>
            </a>
          )}
        </div>
      </CardHeader>

      <CardContent className="flex-1 flex flex-col items-center justify-center">
        {!ready ? (
          <p className="text-muted-foreground">Loading score...</p>
        ) : (
          <>
            <div
              ref={containerRef}
              className="w-full h-full overflow-auto border rounded bg-white"
              style={{ transform: `scale(${zoom / 100})`, transformOrigin: "top center" }}
            />
            {midiUrl && (
              <Button className="mt-4" onClick={togglePlay}>
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                {isPlaying ? "Pause" : "Play"}
              </Button>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}