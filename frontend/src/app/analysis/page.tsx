"use client";

import { Navigation } from "@/components/navigation";
import { ArrowDown, ArrowRight } from "lucide-react";

/* ------------------------------------------------------------------ */
/*  Reusable visual building blocks for architecture diagrams          */
/* ------------------------------------------------------------------ */

function LayerBox({
  label,
  sub,
  color,
  width = "w-full",
}: {
  label: string;
  sub?: string;
  color: string;
  width?: string;
}) {
  return (
    <div
      className={`${width} rounded-lg px-3 py-2 text-center text-xs font-medium border`}
      style={{
        backgroundColor: color + "12",
        borderColor: color + "40",
        color: color,
      }}
    >
      <div>{label}</div>
      {sub && (
        <div className="text-[10px] opacity-70 font-normal mt-0.5">{sub}</div>
      )}
    </div>
  );
}

function Arrow({ direction = "down" }: { direction?: "down" | "right" }) {
  if (direction === "right") {
    return <ArrowRight className="w-4 h-4 text-muted-foreground shrink-0 mx-1" />;
  }
  return (
    <div className="flex justify-center py-1">
      <ArrowDown className="w-4 h-4 text-muted-foreground" />
    </div>
  );
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return (
    <h2 className="text-lg font-semibold mb-1">{children}</h2>
  );
}

function SectionSub({ children }: { children: React.ReactNode }) {
  return <p className="text-sm text-muted-foreground mb-5">{children}</p>;
}

function DimLabel({ children }: { children: React.ReactNode }) {
  return (
    <span className="text-[10px] text-muted-foreground font-mono">
      {children}
    </span>
  );
}

/* Feature map visualization (colored rectangles showing channel dimensions) */
function FeatureMap({
  channels,
  height,
  color,
  label,
}: {
  channels: number;
  height: number;
  color: string;
  label?: string;
}) {
  const w = Math.max(20, Math.min(60, channels / 4));
  const h = Math.max(24, Math.min(80, height));
  return (
    <div className="flex flex-col items-center gap-1">
      <div
        className="rounded-sm border relative"
        style={{
          width: `${w}px`,
          height: `${h}px`,
          backgroundColor: color + "20",
          borderColor: color + "50",
        }}
      >
        {/* Stacked layers illusion */}
        <div
          className="absolute -top-1 -right-1 rounded-sm border"
          style={{
            width: `${w}px`,
            height: `${h}px`,
            backgroundColor: color + "10",
            borderColor: color + "30",
            zIndex: -1,
          }}
        />
      </div>
      {label && <DimLabel>{label}</DimLabel>}
    </div>
  );
}

/* Residual block visual */
function ResidualBlock({ dim, color }: { dim: number; color: string }) {
  return (
    <div className="relative border border-dashed rounded-lg p-2 flex flex-col items-center gap-0" style={{ borderColor: color + "50" }}>
      <div className="absolute -top-2.5 left-2 bg-white px-1 text-[9px] text-muted-foreground">
        residual
      </div>
      <LayerBox label={`Conv1d ${dim}`} sub="k=3" color={color} />
      <Arrow />
      <LayerBox label="BatchNorm + ReLU" color={color} />
      <Arrow />
      <LayerBox label={`Conv1d ${dim}`} sub="k=3" color={color} />
      <Arrow />
      <LayerBox label="BatchNorm" color={color} />
      {/* Skip connection arrow */}
      <div
        className="absolute right-0 top-4 bottom-4 w-0 border-r-2 border-dashed rounded-full"
        style={{ borderColor: color + "40", right: "-8px" }}
      />
      <div
        className="absolute text-[8px] font-mono -right-3 top-1/2 -translate-y-1/2 rotate-90"
        style={{ color: color + "80" }}
      >
        skip
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Main page                                                          */
/* ------------------------------------------------------------------ */

export default function AnalysisPage() {
  return (
    <div className="min-h-screen bg-background">
      <Navigation />

      <main className="max-w-6xl mx-auto px-6 py-10">
        <h1 className="text-3xl font-bold tracking-tight mb-2">
          Model Architecture
        </h1>
        <p className="text-muted-foreground mb-10">
          Visual breakdown of each stage in the Muse transcription pipeline.
        </p>

        {/* ============================================================ */}
        {/* PIPELINE OVERVIEW                                             */}
        {/* ============================================================ */}
        <div className="flex flex-wrap items-center justify-center gap-3 mb-14">
          {[
            { label: "Audio Input", color: "#6b7280" },
            { label: "Source Separation", color: "#3b82f6" },
            { label: "Transcription", color: "#10b981" },
            { label: "Post-Processing", color: "#8b5cf6" },
            { label: "Score Output", color: "#f59e0b" },
          ].map((step, i, arr) => (
            <div key={step.label} className="flex items-center gap-3">
              <div
                className="px-4 py-2 rounded-full text-sm font-medium border"
                style={{
                  borderColor: step.color + "40",
                  backgroundColor: step.color + "10",
                  color: step.color,
                }}
              >
                {step.label}
              </div>
              {i < arr.length - 1 && (
                <ArrowRight className="w-4 h-4 text-muted-foreground" />
              )}
            </div>
          ))}
        </div>

        <div className="space-y-10">
          {/* ============================================================ */}
          {/* 1. SOURCE SEPARATION - DEMUCS                                */}
          {/* ============================================================ */}
          <section className="bg-white rounded-xl border border-border p-6 shadow-sm">
            <SectionTitle>1. Source Separation (Demucs)</SectionTitle>
            <SectionSub>
              Hybrid Transformer model from Meta AI. Separates mixed audio into
              4 stems: vocals, bass, drums, other.
            </SectionSub>

            <div className="flex flex-col items-center">
              {/* Input */}
              <FeatureMap channels={80} height={40} color="#6b7280" label="Stereo Audio" />
              <Arrow />

              {/* Dual encoder */}
              <div className="flex items-start gap-8 w-full max-w-xl">
                {/* Spectral branch */}
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3" style={{ borderColor: "#3b82f630" }}>
                  <div className="text-[10px] font-medium text-blue-500 mb-2">Spectral Branch</div>
                  <LayerBox label="STFT" sub="Short-Time Fourier Transform" color="#3b82f6" />
                  <Arrow />
                  <LayerBox label="Encoder Conv2d x4" sub="ch: 48 > 96 > 192 > 384" color="#3b82f6" />
                  <Arrow />
                  <FeatureMap channels={384} height={30} color="#3b82f6" label="384 x T x F" />
                </div>

                {/* Temporal branch */}
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3" style={{ borderColor: "#0ea5e930" }}>
                  <div className="text-[10px] font-medium text-cyan-500 mb-2">Temporal Branch</div>
                  <LayerBox label="1D Conv Encoder x4" sub="ch: 48 > 96 > 192 > 384" color="#0ea5e9" />
                  <Arrow />
                  <LayerBox label="GLU Activation" color="#0ea5e9" />
                  <Arrow />
                  <FeatureMap channels={384} height={30} color="#0ea5e9" label="384 x T" />
                </div>
              </div>

              <Arrow />

              {/* Cross-attention */}
              <div className="w-full max-w-xl">
                <LayerBox
                  label="Transformer Cross-Attention x5"
                  sub="Spectral <-> Temporal (8 heads, d=384)"
                  color="#7c3aed"
                />
              </div>
              <Arrow />

              {/* Mask + decoder */}
              <LayerBox label="Soft Mask Estimation (4 stems)" sub="Sigmoid activation per source" color="#3b82f6" width="w-full max-w-xl" />
              <Arrow />

              {/* 4 stems output */}
              <div className="flex gap-3">
                {["Vocals", "Bass", "Drums", "Other"].map((stem) => (
                  <div
                    key={stem}
                    className="px-3 py-2 rounded-lg bg-blue-50 border border-blue-200 text-xs font-medium text-blue-700 text-center"
                  >
                    {stem}
                    <div className="text-[9px] font-normal opacity-60">.wav</div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* ============================================================ */}
          {/* 2. BASS TRANSCRIBER V2                                        */}
          {/* ============================================================ */}
          <section className="bg-white rounded-xl border border-border p-6 shadow-sm">
            <SectionTitle>2a. Bass Transcription (V2)</SectionTitle>
            <SectionSub>
              MERT encoder + HCQT features fused into a Transformer for onset + frame prediction.
            </SectionSub>

            <div className="flex flex-col items-center">
              <FeatureMap channels={80} height={36} color="#6b7280" label="bass.wav (24kHz)" />
              <Arrow />

              {/* Dual feature extraction */}
              <div className="flex items-start gap-6 w-full max-w-2xl">
                {/* MERT branch */}
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3" style={{ borderColor: "#f5920030" }}>
                  <div className="text-[10px] font-medium text-amber-600 mb-2">MERT Encoder (frozen)</div>
                  <LayerBox label="HuBERT-style Transformer" sub="24 layers, 768-dim" color="#d97706" />
                  <Arrow />
                  <LayerBox label="Weighted Layer Sum" sub="Learned weights across 24 layers" color="#d97706" />
                  <Arrow />
                  <LayerBox label="Linear 768 > 768" color="#d97706" />
                  <Arrow />
                  <LayerBox label="LayerNorm + Dropout(0.1)" color="#d97706" />
                  <Arrow />
                  <FeatureMap channels={384} height={28} color="#d97706" label="768 x T" />
                </div>

                {/* HCQT branch */}
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3" style={{ borderColor: "#10b98130" }}>
                  <div className="text-[10px] font-medium text-emerald-600 mb-2">HCQT Branch</div>
                  <FeatureMap channels={48} height={28} color="#10b981" label="3 x 72 x T" />
                  <Arrow />
                  <LayerBox label="Conv2d 3 > 64" sub="k=3, GELU + BN" color="#10b981" />
                  <Arrow />
                  <LayerBox label="MaxPool2d(1,2)" color="#059669" />
                  <Arrow />
                  <LayerBox label="Conv2d 64 > 128" sub="k=3, GELU + BN" color="#10b981" />
                  <Arrow />
                  <LayerBox label="MaxPool2d(1,2)" color="#059669" />
                  <Arrow />
                  <LayerBox label="Conv2d 128 > 256" sub="k=3, GELU + BN" color="#10b981" />
                  <Arrow />
                  <LayerBox label="MaxPool2d(1,2)" color="#059669" />
                  <Arrow />
                  <LayerBox label="Conv2d 256 > 768" sub="k=3, GELU + BN" color="#10b981" />
                  <Arrow />
                  <LayerBox label="AdaptiveAvgPool2d" color="#059669" />
                  <Arrow />
                  <FeatureMap channels={384} height={28} color="#10b981" label="768 x T" />
                </div>
              </div>

              <Arrow />

              {/* Fusion */}
              <LayerBox label="Concatenate [768 + 768] > Linear 1536 > 768" sub="LayerNorm + GELU + Dropout(0.1)" color="#7c3aed" width="w-full max-w-2xl" />
              <Arrow />

              {/* Transformer */}
              <div className="w-full max-w-2xl border-2 border-dashed rounded-lg p-4 flex flex-col items-center gap-0" style={{ borderColor: "#f5000030" }}>
                <div className="text-[10px] font-medium text-[#f50] mb-2">Transformer Encoder x 6</div>
                <div className="flex items-center gap-2 w-full">
                  <LayerBox label="Positional Encoding" sub="Learnable, max 2048" color="#f50" width="w-1/3" />
                  <ArrowRight className="w-3 h-3 text-muted-foreground" />
                  <LayerBox label="Multi-Head Self-Attention" sub="8 heads, d=768" color="#f50" width="w-1/3" />
                  <ArrowRight className="w-3 h-3 text-muted-foreground" />
                  <LayerBox label="FFN 768 > 3072 > 768" sub="GELU, Dropout(0.1)" color="#f50" width="w-1/3" />
                </div>
                <div className="text-[9px] text-muted-foreground mt-2">Pre-norm, batch_first</div>
              </div>
              <Arrow />

              {/* Dual heads */}
              <div className="flex gap-6 w-full max-w-xl">
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3 bg-orange-50/50" style={{ borderColor: "#f5000020" }}>
                  <div className="text-[10px] font-semibold text-[#f50] mb-2">Onset Head</div>
                  <LayerBox label="Linear 768 > 384" sub="LN + GELU + Dropout" color="#f50" />
                  <Arrow />
                  <LayerBox label="Linear 384 > 40" sub="40 MIDI pitches (28-67)" color="#f50" />
                </div>
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3 bg-orange-50/50" style={{ borderColor: "#f5000020" }}>
                  <div className="text-[10px] font-semibold text-[#f50] mb-2">Frame Head</div>
                  <LayerBox label="Concat [768 + onset 40]" sub="= 808 dims" color="#ea580c" />
                  <Arrow />
                  <LayerBox label="Linear 808 > 384" sub="LN + GELU + Dropout" color="#ea580c" />
                  <Arrow />
                  <LayerBox label="Linear 384 > 40" sub="40 MIDI pitches" color="#ea580c" />
                </div>
              </div>
            </div>
          </section>

          {/* ============================================================ */}
          {/* 3. VOCAL TRANSCRIBER                                         */}
          {/* ============================================================ */}
          <section className="bg-white rounded-xl border border-border p-6 shadow-sm">
            <SectionTitle>2b. Vocal Transcription</SectionTitle>
            <SectionSub>
              1D CNN encoder with residual connections into a bidirectional LSTM.
            </SectionSub>

            <div className="flex flex-col items-center">
              <FeatureMap channels={80} height={36} color="#6b7280" label="Mel Spectrogram (128 bins)" />
              <Arrow />

              {/* CNN Encoder */}
              <div className="w-full max-w-lg border rounded-lg p-4 flex flex-col items-center gap-0" style={{ borderColor: "#ec489930" }}>
                <div className="text-[10px] font-medium text-pink-500 mb-3">1D CNN Encoder</div>

                <div className="flex items-start gap-4 w-full">
                  {/* Conv blocks column */}
                  <div className="flex-1 flex flex-col items-center gap-1">
                    <LayerBox label="Conv1d 128 > 128" sub="k=3, BN + ReLU" color="#ec4899" />
                    <Arrow />
                    <ResidualBlock dim={128} color="#ec4899" />
                    <Arrow />
                    <LayerBox label="Conv1d 128 > 256" sub="k=3, BN + ReLU" color="#db2777" />
                    <Arrow />
                    <ResidualBlock dim={256} color="#db2777" />
                    <Arrow />
                    <LayerBox label="Conv1d 256 > 384" sub="k=3, BN + ReLU" color="#be185d" />
                    <Arrow />
                    <ResidualBlock dim={384} color="#be185d" />
                    <Arrow />
                    <LayerBox label="Conv1d 384 > 512" sub="k=3, BN + ReLU" color="#9d174d" />
                    <Arrow />
                    <ResidualBlock dim={512} color="#9d174d" />
                    <Arrow />
                    <LayerBox label="Conv1d 512 > 512" sub="k=1 (projection)" color="#831843" />
                  </div>

                  {/* Dimension track */}
                  <div className="flex flex-col items-center justify-between h-full pt-2 pb-2 gap-6">
                    <FeatureMap channels={40} height={20} color="#ec4899" label="128" />
                    <FeatureMap channels={50} height={20} color="#db2777" label="256" />
                    <FeatureMap channels={60} height={20} color="#be185d" label="384" />
                    <FeatureMap channels={70} height={20} color="#9d174d" label="512" />
                    <FeatureMap channels={70} height={20} color="#831843" label="512" />
                  </div>
                </div>
              </div>

              <Arrow />

              {/* BiLSTM */}
              <div className="w-full max-w-lg border-2 border-dashed rounded-lg p-4 flex flex-col items-center" style={{ borderColor: "#a855f730" }}>
                <div className="text-[10px] font-medium text-purple-500 mb-2">Bidirectional LSTM x 3 layers</div>
                <div className="flex items-center gap-3">
                  <div className="flex items-center gap-1">
                    <div className="w-12 h-8 rounded bg-purple-100 border border-purple-300 flex items-center justify-center text-[9px] font-mono text-purple-600">
                      fwd
                    </div>
                    <ArrowRight className="w-3 h-3 text-purple-400" />
                  </div>
                  <div className="text-[10px] text-muted-foreground">hidden=512</div>
                  <div className="flex items-center gap-1">
                    <ArrowRight className="w-3 h-3 text-purple-400 rotate-180" />
                    <div className="w-12 h-8 rounded bg-purple-100 border border-purple-300 flex items-center justify-center text-[9px] font-mono text-purple-600">
                      bwd
                    </div>
                  </div>
                </div>
                <DimLabel>Output: 1024 (512 x 2)</DimLabel>
              </div>

              <Arrow />

              {/* Dual heads */}
              <div className="flex gap-6 w-full max-w-lg">
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3 bg-pink-50/50" style={{ borderColor: "#ec489920" }}>
                  <div className="text-[10px] font-semibold text-pink-500 mb-2">Pitch Head</div>
                  <LayerBox label="Linear 1024 > 512" sub="ReLU + Dropout(0.25)" color="#ec4899" />
                  <Arrow />
                  <LayerBox label="Linear 512 > 256" sub="ReLU + Dropout(0.25)" color="#ec4899" />
                  <Arrow />
                  <LayerBox label="Linear 256 > 48" sub="MIDI 36-84" color="#ec4899" />
                </div>
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3 bg-purple-50/50" style={{ borderColor: "#a855f720" }}>
                  <div className="text-[10px] font-semibold text-purple-500 mb-2">Voiced Head</div>
                  <LayerBox label="Linear 1024 > 256" sub="ReLU + Dropout(0.25)" color="#a855f7" />
                  <Arrow />
                  <LayerBox label="Linear 256 > 1" sub="Voiced probability" color="#a855f7" />
                </div>
              </div>
            </div>
          </section>

          {/* ============================================================ */}
          {/* 4. DRUM TRANSCRIBER                                          */}
          {/* ============================================================ */}
          <section className="bg-white rounded-xl border border-border p-6 shadow-sm">
            <SectionTitle>2c. Drum Transcription</SectionTitle>
            <SectionSub>
              WavLM pre-trained audio encoder with dual detection heads for 9 drum classes.
            </SectionSub>

            <div className="flex flex-col items-center">
              <FeatureMap channels={80} height={36} color="#6b7280" label="drums.wav (16kHz)" />
              <Arrow />

              {/* WavLM */}
              <div className="w-full max-w-md border rounded-lg p-4 flex flex-col items-center gap-0" style={{ borderColor: "#3b82f630" }}>
                <div className="text-[10px] font-medium text-blue-500 mb-2">WavLM-Base (frozen)</div>
                <LayerBox label="CNN Feature Extractor" sub="7 conv layers" color="#3b82f6" />
                <Arrow />
                <LayerBox label="Transformer Encoder x12" sub="768-dim, 8 heads" color="#3b82f6" />
                <Arrow />
                <FeatureMap channels={384} height={28} color="#3b82f6" label="768 x T" />
              </div>
              <Arrow />

              {/* Dual heads */}
              <div className="flex gap-6 w-full max-w-md">
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3 bg-blue-50/50" style={{ borderColor: "#3b82f620" }}>
                  <div className="text-[10px] font-semibold text-blue-500 mb-2">Frame Head</div>
                  <LayerBox label="Linear 768 > 384" sub="LN + ReLU + Dropout" color="#3b82f6" />
                  <Arrow />
                  <LayerBox label="Linear 384 > 9" sub="9 drum classes" color="#3b82f6" />
                </div>
                <div className="flex-1 flex flex-col items-center gap-0 border rounded-lg p-3 bg-sky-50/50" style={{ borderColor: "#0ea5e920" }}>
                  <div className="text-[10px] font-semibold text-sky-500 mb-2">Onset Head</div>
                  <LayerBox label="Linear 768 > 192" sub="LN + ReLU + Dropout" color="#0ea5e9" />
                  <Arrow />
                  <LayerBox label="Linear 192 > 9" sub="9 drum classes" color="#0ea5e9" />
                </div>
              </div>

              <div className="mt-4" />

              {/* Drum class labels */}
              <div className="flex flex-wrap gap-1.5 justify-center max-w-md">
                {[
                  "Kick (36)",
                  "Snare (38)",
                  "Closed HH (42)",
                  "Open HH (46)",
                  "Low Tom (41)",
                  "Mid Tom (45)",
                  "High Tom (48)",
                  "Crash (49)",
                  "Ride (51)",
                ].map((d) => (
                  <span
                    key={d}
                    className="text-[10px] px-2 py-0.5 rounded-full bg-blue-50 border border-blue-200 text-blue-600 font-mono"
                  >
                    {d}
                  </span>
                ))}
              </div>
            </div>
          </section>

          {/* ============================================================ */}
          {/* 5. POST-PROCESSING                                           */}
          {/* ============================================================ */}
          <section className="bg-white rounded-xl border border-border p-6 shadow-sm">
            <SectionTitle>3. Post-Processing and Score Generation</SectionTitle>
            <SectionSub>
              Tempo detection, quantization to musical grid, and export to standard formats.
            </SectionSub>

            <div className="flex flex-col lg:flex-row items-start gap-8">
              {/* Left: pipeline */}
              <div className="flex-1 flex flex-col items-center gap-0">
                <LayerBox label="Raw Note Events" sub="(start, end, pitch, velocity)" color="#8b5cf6" />
                <Arrow />
                <LayerBox label="Beat Tracking (librosa)" sub="Detect BPM + beat positions" color="#8b5cf6" />
                <Arrow />
                <LayerBox label="Grid Quantization" sub="Snap to 16th / 8th / quarter notes" color="#8b5cf6" />
                <Arrow />
                <LayerBox label="Note Merging" sub="Merge short notes, enforce minimum duration" color="#8b5cf6" />
                <Arrow />
                <LayerBox label="MIDI Encoding (pretty_midi)" sub="Tempo, time signature, note tracks" color="#7c3aed" />
                <Arrow />
                <div className="flex gap-3">
                  <LayerBox label=".mid" color="#7c3aed" />
                  <Arrow direction="right" />
                  <LayerBox label="music21" sub="MIDI to MusicXML" color="#6d28d9" />
                  <Arrow direction="right" />
                  <LayerBox label=".musicxml" color="#6d28d9" />
                  <Arrow direction="right" />
                  <LayerBox label="LilyPond" sub="Engraving" color="#5b21b6" />
                  <Arrow direction="right" />
                  <LayerBox label=".pdf" color="#5b21b6" />
                </div>
              </div>

              {/* Right: quantization visual */}
              <div className="w-64 shrink-0">
                <div className="text-[10px] font-medium text-muted-foreground mb-3">Quantization Example</div>
                <div className="space-y-3">
                  {/* Before */}
                  <div>
                    <div className="text-[9px] text-muted-foreground mb-1">Before (raw predictions)</div>
                    <div className="h-8 bg-gray-50 rounded border border-gray-200 relative overflow-hidden">
                      <div className="absolute top-1 h-2.5 rounded bg-purple-400/60" style={{ left: "3%", width: "18%" }} />
                      <div className="absolute top-1 h-2.5 rounded bg-purple-400/60" style={{ left: "26%", width: "14%" }} />
                      <div className="absolute bottom-1 h-2.5 rounded bg-purple-400/60" style={{ left: "12%", width: "22%" }} />
                      <div className="absolute bottom-1 h-2.5 rounded bg-purple-400/60" style={{ left: "48%", width: "16%" }} />
                      <div className="absolute top-1 h-2.5 rounded bg-purple-400/60" style={{ left: "55%", width: "20%" }} />
                      <div className="absolute bottom-1 h-2.5 rounded bg-purple-400/60" style={{ left: "78%", width: "12%" }} />
                    </div>
                  </div>
                  <Arrow />
                  {/* After */}
                  <div>
                    <div className="text-[9px] text-muted-foreground mb-1">After (snapped to grid)</div>
                    <div className="h-8 bg-gray-50 rounded border border-gray-200 relative overflow-hidden">
                      {/* Grid lines */}
                      {[0, 25, 50, 75].map((x) => (
                        <div key={x} className="absolute top-0 bottom-0 w-px bg-gray-200" style={{ left: `${x}%` }} />
                      ))}
                      <div className="absolute top-1 h-2.5 rounded bg-purple-500" style={{ left: "0%", width: "25%" }} />
                      <div className="absolute top-1 h-2.5 rounded bg-purple-500" style={{ left: "25%", width: "12.5%" }} />
                      <div className="absolute bottom-1 h-2.5 rounded bg-purple-500" style={{ left: "12.5%", width: "25%" }} />
                      <div className="absolute bottom-1 h-2.5 rounded bg-purple-500" style={{ left: "50%", width: "12.5%" }} />
                      <div className="absolute top-1 h-2.5 rounded bg-purple-500" style={{ left: "50%", width: "25%" }} />
                      <div className="absolute bottom-1 h-2.5 rounded bg-purple-500" style={{ left: "75%", width: "12.5%" }} />
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
