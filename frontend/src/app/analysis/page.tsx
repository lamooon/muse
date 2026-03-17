"use client";

import { Navigation } from "@/components/navigation";
import { ArrowRight, Layers, AudioWaveform, FileText, Cpu, BrainCircuit } from "lucide-react";

const PIPELINE_STEPS = [
  {
    id: "input",
    title: "Audio Input",
    icon: AudioWaveform,
    color: "#f50",
    description: "Raw audio file (MP3, WAV, FLAC)",
    details: [
      "Accepts mono or stereo audio",
      "Sample rate: typically 44.1kHz or 48kHz",
      "Loaded using librosa for analysis",
    ],
  },
  {
    id: "separation",
    title: "Source Separation",
    icon: Layers,
    color: "#3b82f6",
    description: "Demucs (Meta AI) — hybrid transformer model",
    details: [
      "Model: htdemucs (Hybrid Transformer Demucs)",
      "Separates into 4 stems: vocals, bass, drums, other",
      "Uses both spectral and waveform domains",
      "Trained on MusDB-HQ dataset",
    ],
    architecture: [
      { layer: "Input Waveform", desc: "Stereo audio signal" },
      { layer: "Spectral Encoder", desc: "STFT → frequency features" },
      { layer: "Temporal Encoder", desc: "1D convolutions on raw waveform" },
      { layer: "Transformer Layers", desc: "Cross-attention between spectral & temporal" },
      { layer: "Mask Estimation", desc: "Per-stem soft masks in frequency domain" },
      { layer: "Waveform Decoder", desc: "Reconstruct separated audio per stem" },
    ],
  },
  {
    id: "transcription",
    title: "Note Transcription",
    icon: BrainCircuit,
    color: "#10b981",
    description: "Custom models per instrument with BasicPitch fallback",
    details: [
      "Bass: MERT encoder + HCQT + Conformer blocks",
      "Drums: 9-class detector (kick, snare, hi-hat, toms, cymbals)",
      "Vocals: Pitch + voicing detection (MIDI 36–84)",
      "Fallback: BasicPitch (Spotify) for unsupported stems",
    ],
    architecture: [
      { layer: "Audio Preprocessing", desc: "Resample to 24kHz (MERT) / 22kHz (HCQT)" },
      { layer: "Feature Extraction", desc: "MERT embeddings + Harmonic CQT spectrograms" },
      { layer: "Feature Fusion", desc: "Concatenate & project multi-scale features" },
      { layer: "Conformer Blocks", desc: "Self-attention + convolution for temporal modeling" },
      { layer: "Onset & Frame Heads", desc: "Parallel predictions for note starts & sustains" },
      { layer: "Decoding", desc: "Combine onset + frame → discrete note events" },
    ],
  },
  {
    id: "postprocess",
    title: "Post-Processing",
    icon: Cpu,
    color: "#8b5cf6",
    description: "Tempo detection, beat quantization, MIDI export",
    details: [
      "Tempo detected via librosa beat tracking",
      "Notes quantized to musical grid (16th, 8th, quarter)",
      "Velocity estimation from signal amplitude",
      "MIDI generated with pretty_midi",
    ],
    architecture: [
      { layer: "Beat Tracking", desc: "Detect tempo (BPM) and beat positions" },
      { layer: "Grid Quantization", desc: "Snap note onsets/offsets to nearest beat subdivision" },
      { layer: "Note Merging", desc: "Merge overlapping/short notes, apply minimum duration" },
      { layer: "MIDI Encoding", desc: "Convert NoteEvents → MIDI tracks with correct timing" },
    ],
  },
  {
    id: "output",
    title: "Score Generation",
    icon: FileText,
    color: "#f59e0b",
    description: "MIDI → MusicXML → PDF sheet music",
    details: [
      "music21 converts MIDI to MusicXML notation",
      "LilyPond renders MusicXML to publication-quality PDF",
      "All outputs bundled as ZIP for download",
    ],
    architecture: [
      { layer: "MIDI File", desc: "Standard MIDI with tempo, time signature, notes" },
      { layer: "MusicXML Conversion", desc: "music21 parses MIDI → notation objects" },
      { layer: "Engraving", desc: "LilyPond renders notation to vector PDF" },
      { layer: "Packaging", desc: "ZIP bundle: .mid + .musicxml + .pdf per stem" },
    ],
  },
];

export default function AnalysisPage() {
  return (
    <div className="min-h-screen bg-background">
      <Navigation />

      <main className="max-w-5xl mx-auto px-6 py-10">
        <div className="mb-10">
          <h1 className="text-3xl font-bold tracking-tight mb-2">
            How Muse Works
          </h1>
          <p className="text-muted-foreground text-lg">
            A deep learning pipeline that transforms raw audio into readable
            sheet music, step by step.
          </p>
        </div>

        {/* Pipeline overview */}
        <div className="flex items-center gap-2 mb-12 overflow-x-auto pb-2">
          {PIPELINE_STEPS.map((step, i) => {
            const Icon = step.icon;
            return (
              <div key={step.id} className="flex items-center gap-2">
                <a
                  href={`#${step.id}`}
                  className="flex items-center gap-2 px-4 py-2 rounded-lg bg-white border border-border hover:border-[#f50]/30 transition-colors whitespace-nowrap shadow-sm"
                >
                  <Icon className="w-4 h-4" style={{ color: step.color }} />
                  <span className="text-sm font-medium">{step.title}</span>
                </a>
                {i < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="w-4 h-4 text-muted-foreground shrink-0" />
                )}
              </div>
            );
          })}
        </div>

        {/* Detailed sections */}
        <div className="space-y-8">
          {PIPELINE_STEPS.map((step, index) => {
            const Icon = step.icon;
            return (
              <section
                key={step.id}
                id={step.id}
                className="bg-white rounded-xl border border-border p-6 shadow-sm scroll-mt-20"
              >
                {/* Header */}
                <div className="flex items-start gap-4 mb-5">
                  <div
                    className="w-10 h-10 rounded-lg flex items-center justify-center shrink-0"
                    style={{ backgroundColor: step.color + "15" }}
                  >
                    <Icon
                      className="w-5 h-5"
                      style={{ color: step.color }}
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-medium px-2 py-0.5 rounded-full bg-muted text-muted-foreground">
                        Step {index + 1}
                      </span>
                    </div>
                    <h2 className="text-xl font-semibold">{step.title}</h2>
                    <p className="text-muted-foreground mt-1">
                      {step.description}
                    </p>
                  </div>
                </div>

                {/* Key details */}
                <div className="mb-6">
                  <ul className="space-y-1.5">
                    {step.details.map((detail, i) => (
                      <li
                        key={i}
                        className="text-sm text-foreground/80 flex items-start gap-2"
                      >
                        <span
                          className="w-1.5 h-1.5 rounded-full mt-1.5 shrink-0"
                          style={{ backgroundColor: step.color }}
                        />
                        {detail}
                      </li>
                    ))}
                  </ul>
                </div>

                {/* Architecture / Layer visualization */}
                {step.architecture && (
                  <div>
                    <h3 className="text-sm font-medium mb-3 text-muted-foreground uppercase tracking-wide">
                      Layer Breakdown
                    </h3>
                    <div className="space-y-0">
                      {step.architecture.map((layer, i) => (
                        <div key={i} className="flex items-stretch">
                          {/* Connector line */}
                          <div className="flex flex-col items-center mr-4 w-6">
                            <div
                              className="w-3 h-3 rounded-full border-2 shrink-0 z-10 bg-white"
                              style={{ borderColor: step.color }}
                            />
                            {i < step.architecture!.length - 1 && (
                              <div
                                className="w-0.5 flex-1"
                                style={{ backgroundColor: step.color + "30" }}
                              />
                            )}
                          </div>
                          {/* Content */}
                          <div className="pb-5">
                            <p className="text-sm font-medium">
                              {layer.layer}
                            </p>
                            <p className="text-xs text-muted-foreground">
                              {layer.desc}
                            </p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </section>
            );
          })}
        </div>
      </main>
    </div>
  );
}
