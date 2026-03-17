"use client";

import { useEffect, useRef, useState } from "react";
import { OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import * as Tone from "tone";
import Soundfont from "soundfont-player";
import type { Midi } from "@tonejs/midi";

export default function ScorePlayer({
                                      midiUrl,
                                      musicxmlUrl,
                                    }: {
  midiUrl: string;
  musicxmlUrl: string;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const osmdRef = useRef<OpenSheetMusicDisplay | null>(null);
  const [midi, setMidi] = useState<Midi | null>(null);

  // Load & render MusicXML with OSMD
  useEffect(() => {
    if (!containerRef.current) return;

    const osmd = new OpenSheetMusicDisplay(containerRef.current, {
      autoResize: true,
      drawTitle: true,
      drawCredits: false,
      followCursor: true,
    });
    osmdRef.current = osmd;

    (async () => {
      const xml = await fetch(musicxmlUrl).then((r) => r.text());
      await osmd.load(xml);
      await osmd.render();
    })();
  }, [musicxmlUrl]);

  // Load MIDI
  useEffect(() => {
    (async () => {
      const midiRes = await fetch(midiUrl);
      const midiArray = await midiRes.arrayBuffer();
      const { Midi } = await import("@tonejs/midi");
      setMidi(new Midi(midiArray));
    })();
  }, [midiUrl]);

  async function play() {
    if (!midi) return;

    await Tone.start();
    const ac = Tone.getContext().rawContext as unknown as AudioContext;
    const player = await Soundfont.instrument(ac, "acoustic_grand_piano");

    Tone.Transport.stop();
    Tone.Transport.cancel(0);

    midi.tracks.forEach((track: { notes: { time: number; name: string; duration: number }[] }) => {
      track.notes.forEach((note: { time: number; name: string; duration: number }) => {
        const when = Tone.now() + note.time;
        player.play(note.name, when, { duration: note.duration });

        // Optional: if you want "follow cursor"
        Tone.Transport.schedule(() => {
          try {
            osmdRef.current?.cursor.show();
            osmdRef.current?.cursor.next();
          } catch (e) {
            console.warn("Cursor error:", e);
          }
        }, note.time);
      });
    });

    Tone.Transport.start();
  }

  return (
    <div>
      <div ref={containerRef} className="border p-4" />
      <button
        onClick={play}
        disabled={!midi}
        className="mt-4 px-4 py-2 bg-blue-600 text-white rounded"
      >
        ▶️ Play
      </button>
    </div>
  );
}