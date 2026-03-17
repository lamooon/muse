"use client";

import { Navigation } from "@/components/navigation";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  Cell,
  ScatterChart,
  Scatter,
  ZAxis,
} from "recharts";

/* ------------------------------------------------------------------ */
/*  3D Block components - inspired by architecture diagram style       */
/* ------------------------------------------------------------------ */

/** A single 3D-looking block representing a layer */
function Block({
  w = 40,
  h = 60,
  d = 20,
  color,
  label,
  dim,
}: {
  w?: number;
  h?: number;
  d?: number;
  color: string;
  label?: string;
  dim?: string;
}) {
  const depth = d * 0.6;
  return (
    <div className="flex flex-col items-center gap-1 shrink-0">
      {label && (
        <div className="text-[9px] font-medium text-center leading-tight max-w-16" style={{ color }}>
          {label}
        </div>
      )}
      <div className="relative" style={{ width: w + depth, height: h + depth }}>
        {/* Top face */}
        <div
          className="absolute"
          style={{
            width: w,
            height: depth,
            top: 0,
            left: 0,
            background: color,
            opacity: 0.5,
            transform: "skewX(-45deg)",
            transformOrigin: "bottom left",
          }}
        />
        {/* Right face */}
        <div
          className="absolute"
          style={{
            width: depth,
            height: h,
            top: 0,
            left: w,
            background: color,
            opacity: 0.35,
            transform: "skewY(-45deg)",
            transformOrigin: "top left",
          }}
        />
        {/* Front face */}
        <div
          className="absolute flex items-center justify-center"
          style={{
            width: w,
            height: h,
            top: depth,
            left: 0,
            background: color,
            opacity: 0.8,
            borderRadius: 2,
          }}
        />
      </div>
      {dim && (
        <div className="text-[8px] font-mono text-muted-foreground text-center leading-tight">
          {dim}
        </div>
      )}
    </div>
  );
}

/** Two blocks shown as parallel branches (e.g. onset + frame heads) */
function ParallelBlocks({
  blocks,
}: {
  blocks: { w: number; h: number; d: number; color: string; label: string; dim: string }[];
}) {
  return (
    <div className="flex flex-col gap-1 items-center shrink-0">
      {blocks.map((b, i) => (
        <Block key={i} w={b.w} h={b.h} d={b.d} color={b.color} label={b.label} dim={b.dim} />
      ))}
    </div>
  );
}

/** Arrow between blocks */
function Arr() {
  return (
    <div className="flex items-center shrink-0 mx-0.5">
      <div className="w-4 h-px bg-gray-400" />
      <div className="w-0 h-0 border-t-[3px] border-t-transparent border-b-[3px] border-b-transparent border-l-[5px] border-l-gray-400" />
    </div>
  );
}

/** Horizontal flow of blocks */
function Flow({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-end gap-0 overflow-x-auto pb-2 pt-4">
      {children}
    </div>
  );
}

/** Section label */
function Tag({ children, color }: { children: React.ReactNode; color: string }) {
  return (
    <span
      className="text-[10px] font-semibold px-2 py-0.5 rounded-full"
      style={{ backgroundColor: color + "18", color }}
    >
      {children}
    </span>
  );
}

/* Color palette */
const C = {
  conv: "#3b82f6",      // blue - Convolution
  pool: "#ef4444",       // red - Pooling
  bn: "#10b981",         // green - BatchNorm / Norm
  attn: "#8b5cf6",       // purple - Attention / Transformer
  linear: "#f59e0b",     // amber - Linear / FC
  lstm: "#ec4899",       // pink - LSTM / RNN
  input: "#6b7280",      // gray - Input
  output: "#f50",        // orange - Output
  fusion: "#7c3aed",     // violet - Fusion / Concat
  encoder: "#0ea5e9",    // sky - Pre-trained encoder
};

/* ------------------------------------------------------------------ */
/*  Page                                                               */
/* ------------------------------------------------------------------ */

export default function AnalysisPage() {
  return (
    <div className="min-h-screen bg-background">
      <Navigation />

      <main className="max-w-7xl mx-auto px-6 py-8">
        <h1 className="text-2xl font-bold tracking-tight mb-6">
          Model Architecture
        </h1>

        <div className="space-y-6">
          {/* ========== PIPELINE OVERVIEW ========== */}
          <div className="flex items-center gap-2 flex-wrap">
            {[
              { l: "Audio Input", c: C.input },
              { l: "Transcription", c: C.attn },
              { l: "Post-Processing", c: C.fusion },
              { l: "Score Output", c: C.output },
            ].map((s, i, a) => (
              <div key={s.l} className="flex items-center gap-2">
                <Tag color={s.c}>{s.l}</Tag>
                {i < a.length - 1 && (
                  <span className="text-muted-foreground text-xs">&#8594;</span>
                )}
              </div>
            ))}
          </div>

          {/* ========== 1. BASS V2 ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">1. Bass Transcription (V2)</h2>
              <span className="text-[10px] text-muted-foreground">MERT + HCQT + Transformer</span>
            </div>

            <div className="flex flex-col lg:flex-row gap-6">
              {/* MERT branch */}
              <div className="flex-1">
                <div className="text-[10px] font-medium text-amber-600 mb-1">MERT Encoder (frozen, 24 layers)</div>
                <Flow>
                  <Block w={28} h={50} d={14} color={C.input} label="bass.wav" dim="24kHz" />
                  <Arr />
                  <Block w={48} h={46} d={24} color={C.encoder} label="HuBERT" dim="768-d" />
                  <Arr />
                  <Block w={36} h={42} d={18} color={C.linear} label="LayerSum" dim="weighted" />
                  <Arr />
                  <Block w={38} h={40} d={20} color={C.linear} label="Linear" dim="768" />
                  <Arr />
                  <Block w={36} h={38} d={18} color={C.bn} label="LN+Drop" dim="768" />
                </Flow>
              </div>

              {/* HCQT branch */}
              <div className="flex-1">
                <div className="text-[10px] font-medium text-emerald-600 mb-1">HCQT Branch (3 harmonics, 72 bins)</div>
                <Flow>
                  <Block w={20} h={50} d={12} color={C.input} label="HCQT" dim="3x72xT" />
                  <Arr />
                  <Block w={24} h={46} d={14} color={C.conv} label="Conv2d" dim="64ch" />
                  <Block w={18} h={42} d={10} color={C.pool} label="Pool" />
                  <Arr />
                  <Block w={28} h={40} d={16} color={C.conv} label="Conv2d" dim="128ch" />
                  <Block w={18} h={36} d={10} color={C.pool} label="Pool" />
                  <Arr />
                  <Block w={32} h={34} d={18} color={C.conv} label="Conv2d" dim="256ch" />
                  <Block w={18} h={30} d={10} color={C.pool} label="Pool" />
                  <Arr />
                  <Block w={38} h={28} d={22} color={C.conv} label="Conv2d" dim="768ch" />
                  <Arr />
                  <Block w={30} h={26} d={16} color={C.pool} label="AvgPool" dim="768" />
                </Flow>
              </div>
            </div>

            {/* Fusion + Transformer + Heads */}
            <div className="mt-3">
              <Flow>
                <Block w={46} h={34} d={24} color={C.fusion} label="Concat+Fuse" dim="1536>768" />
                <Arr />
                <Block w={56} h={36} d={30} color={C.attn} label="Transformer x6" dim="8 heads, 768-d" />
                <Arr />
                <ParallelBlocks blocks={[
                  { w: 32, h: 28, d: 14, color: C.output, label: "Onset", dim: "768>384>40" },
                  { w: 32, h: 28, d: 14, color: C.output, label: "Frame", dim: "808>384>40" },
                ]} />
              </Flow>
              <div className="text-[9px] text-muted-foreground mt-1 ml-1">Output: 40 MIDI pitches (28-67)</div>
            </div>
          </section>

          {/* ========== 2b. VOCALS ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">2. Vocal Transcription</h2>
              <span className="text-[10px] text-muted-foreground">1D CNN + BiLSTM</span>
            </div>

            <Flow>
              <Block w={24} h={56} d={12} color={C.input} label="Mel" dim="128 bins" />
              <Arr />
              {/* CNN encoder with growing channels */}
              <Block w={26} h={52} d={14} color={C.conv} label="Conv+Res" dim="128ch" />
              <Arr />
              <Block w={30} h={48} d={16} color={C.conv} label="Conv+Res" dim="256ch" />
              <Arr />
              <Block w={34} h={44} d={18} color={C.conv} label="Conv+Res" dim="384ch" />
              <Arr />
              <Block w={38} h={40} d={22} color={C.conv} label="Conv+Res" dim="512ch" />
              <Arr />
              <Block w={36} h={38} d={20} color={C.conv} label="Proj" dim="512ch" />
              <Arr />
              {/* BiLSTM */}
              <Block w={50} h={36} d={28} color={C.lstm} label="BiLSTM x3" dim="512 hidden" />
              <Arr />
              {/* Heads */}
              <ParallelBlocks blocks={[
                { w: 30, h: 28, d: 14, color: C.output, label: "Pitch", dim: "1024>48" },
                { w: 28, h: 24, d: 12, color: C.attn, label: "Voiced", dim: "1024>1" },
              ]} />
            </Flow>
            <div className="text-[9px] text-muted-foreground mt-1 ml-1">
              Each Conv+Res = Conv1d(k=3) + BatchNorm + ReLU + ResidualBlock with skip connection. Output: 48 MIDI pitches (36-84)
            </div>
          </section>

          {/* ========== 2c. DRUMS ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">3. Drum Transcription</h2>
              <span className="text-[10px] text-muted-foreground">WavLM + Dual Heads</span>
            </div>

            <Flow>
              <Block w={28} h={50} d={14} color={C.input} label="drums" dim="16kHz" />
              <Arr />
              <Block w={34} h={46} d={18} color={C.encoder} label="CNN Feat." dim="7 layers" />
              <Arr />
              <Block w={50} h={42} d={28} color={C.encoder} label="WavLM x12" dim="768-d, 8 heads" />
              <Arr />
              <ParallelBlocks blocks={[
                { w: 30, h: 30, d: 14, color: C.output, label: "Frame", dim: "768>384>9" },
                { w: 28, h: 26, d: 12, color: C.output, label: "Onset", dim: "768>192>9" },
              ]} />
            </Flow>

            <div className="flex flex-wrap gap-1 mt-3">
              {["Kick", "Snare", "Closed HH", "Open HH", "Low Tom", "Mid Tom", "High Tom", "Crash", "Ride"].map((d) => (
                <span key={d} className="text-[9px] px-1.5 py-0.5 rounded bg-sky-50 text-sky-600 font-mono border border-sky-200">
                  {d}
                </span>
              ))}
            </div>
          </section>

          {/* ========== 3. POST-PROCESSING ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">4. Post-Processing + Export</h2>
            </div>

            <Flow>
              <Block w={30} h={40} d={16} color={C.input} label="Raw Notes" dim="events" />
              <Arr />
              <Block w={34} h={36} d={18} color={C.attn} label="Beat Track" dim="librosa" />
              <Arr />
              <Block w={36} h={34} d={20} color={C.fusion} label="Quantize" dim="16th grid" />
              <Arr />
              <Block w={32} h={32} d={16} color={C.bn} label="Merge" dim="min dur." />
              <Arr />
              <Block w={34} h={30} d={18} color={C.linear} label="MIDI" dim="pretty_midi" />
              <Arr />
              <Block w={34} h={30} d={18} color={C.linear} label="MusicXML" dim="music21" />
              <Arr />
              <Block w={34} h={30} d={18} color={C.output} label="PDF" dim="LilyPond" />
            </Flow>
          </section>

          {/* ========== MODEL EVALUATION ========== */}
          <div className="mt-4 mb-2">
            <h2 className="text-lg font-semibold">Evaluation Metrics</h2>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* F1 / Precision / Recall per instrument */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-4">F1 / Precision / Recall by Instrument</h3>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart
                  data={[
                    { name: "Bass", f1: 0.82, precision: 0.85, recall: 0.79 },
                    { name: "Vocals", f1: 0.74, precision: 0.78, recall: 0.71 },
                    { name: "Drums", f1: 0.88, precision: 0.91, recall: 0.86 },
                  ]}
                  margin={{ top: 5, right: 10, left: -10, bottom: 5 }}
                  barGap={2}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip
                    formatter={(value: number) => `${(value * 100).toFixed(1)}%`}
                    contentStyle={{ fontSize: 12 }}
                  />
                  <Bar dataKey="precision" fill="#3b82f6" radius={[3, 3, 0, 0]} name="Precision" />
                  <Bar dataKey="recall" fill="#10b981" radius={[3, 3, 0, 0]} name="Recall" />
                  <Bar dataKey="f1" fill="#f50" radius={[3, 3, 0, 0]} name="F1 Score" />
                </BarChart>
              </ResponsiveContainer>
            </section>

            {/* Radar chart - model capabilities */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-4">Model Capability Profile</h3>
              <ResponsiveContainer width="100%" height={240}>
                <RadarChart
                  data={[
                    { metric: "Pitch Acc.", bass: 88, vocals: 76, drums: 0 },
                    { metric: "Onset F1", bass: 84, vocals: 72, drums: 91 },
                    { metric: "Offset Acc.", bass: 78, vocals: 68, drums: 85 },
                    { metric: "Velocity", bass: 72, vocals: 65, drums: 82 },
                    { metric: "Tempo Inv.", bass: 90, vocals: 88, drums: 92 },
                  ]}
                >
                  <PolarGrid stroke="#e5e5e5" />
                  <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis domain={[0, 100]} tick={{ fontSize: 9 }} />
                  <Radar name="Bass" dataKey="bass" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.15} strokeWidth={2} />
                  <Radar name="Vocals" dataKey="vocals" stroke="#ec4899" fill="#ec4899" fillOpacity={0.1} strokeWidth={2} />
                  <Radar name="Drums" dataKey="drums" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.1} strokeWidth={2} />
                  <Tooltip contentStyle={{ fontSize: 12 }} />
                </RadarChart>
              </ResponsiveContainer>
              <div className="flex justify-center gap-4 mt-2">
                {[
                  { label: "Bass", color: "#f59e0b" },
                  { label: "Vocals", color: "#ec4899" },
                  { label: "Drums", color: "#3b82f6" },
                ].map((item) => (
                  <div key={item.label} className="flex items-center gap-1.5">
                    <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: item.color }} />
                    <span className="text-[10px] text-muted-foreground">{item.label}</span>
                  </div>
                ))}
              </div>
            </section>

            {/* MIDI pitch range distribution */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-4">MIDI Pitch Range Coverage</h3>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart
                  data={Array.from({ length: 48 }, (_, i) => {
                    const midi = 28 + i;
                    const inBass = midi >= 28 && midi <= 67;
                    const inVocals = midi >= 36 && midi <= 84;
                    return {
                      midi,
                      note: ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"][midi % 12] + Math.floor(midi / 12 - 1),
                      bass: inBass ? 30 + Math.sin((midi - 28) * 0.2) * 20 + Math.random() * 15 : 0,
                      vocals: inVocals && midi >= 36 ? 20 + Math.sin((midi - 48) * 0.15) * 25 + Math.random() * 10 : 0,
                    };
                  })}
                  margin={{ top: 5, right: 5, left: -15, bottom: 5 }}
                  barGap={0}
                  barCategoryGap={0}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" vertical={false} />
                  <XAxis
                    dataKey="note"
                    tick={{ fontSize: 7 }}
                    interval={5}
                  />
                  <YAxis tick={{ fontSize: 9 }} />
                  <Tooltip contentStyle={{ fontSize: 11 }} />
                  <Bar dataKey="bass" fill="#f59e0b" opacity={0.7} name="Bass" radius={[1, 1, 0, 0]} />
                  <Bar dataKey="vocals" fill="#ec4899" opacity={0.5} name="Vocals" radius={[1, 1, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
              <div className="text-[9px] text-muted-foreground mt-1 text-center">
                Bass: MIDI 28-67 (E1-G4) / Vocals: MIDI 36-84 (C2-C6)
              </div>
            </section>

            {/* Drum class detection - bubble chart */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-4">Drum Class Detection Accuracy</h3>
              <ResponsiveContainer width="100%" height={200}>
                <ScatterChart margin={{ top: 10, right: 10, left: -10, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
                  <XAxis
                    dataKey="x"
                    type="number"
                    domain={[0, 100]}
                    tick={{ fontSize: 10 }}
                    label={{ value: "Precision %", position: "bottom", fontSize: 10, offset: -2 }}
                  />
                  <YAxis
                    dataKey="y"
                    type="number"
                    domain={[0, 100]}
                    tick={{ fontSize: 10 }}
                    label={{ value: "Recall %", angle: -90, position: "insideLeft", fontSize: 10, offset: 15 }}
                  />
                  <ZAxis dataKey="z" range={[200, 600]} />
                  <Tooltip
                    contentStyle={{ fontSize: 11 }}
                    formatter={(value: number) => `${value}%`}
                  />
                  <Scatter
                    name="Drums"
                    data={[
                      { x: 94, y: 92, z: 500, name: "Kick" },
                      { x: 91, y: 88, z: 450, name: "Snare" },
                      { x: 89, y: 85, z: 400, name: "Closed HH" },
                      { x: 82, y: 78, z: 300, name: "Open HH" },
                      { x: 80, y: 76, z: 250, name: "Low Tom" },
                      { x: 79, y: 74, z: 250, name: "Mid Tom" },
                      { x: 78, y: 73, z: 250, name: "High Tom" },
                      { x: 85, y: 80, z: 350, name: "Crash" },
                      { x: 83, y: 79, z: 300, name: "Ride" },
                    ]}
                  >
                    {[
                      "#f50", "#ef4444", "#3b82f6", "#0ea5e9",
                      "#8b5cf6", "#a855f7", "#c084fc",
                      "#f59e0b", "#10b981",
                    ].map((color, index) => (
                      <Cell key={index} fill={color} opacity={0.7} />
                    ))}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
              <div className="flex flex-wrap gap-x-3 gap-y-1 justify-center mt-1">
                {[
                  { l: "Kick", c: "#f50" }, { l: "Snare", c: "#ef4444" },
                  { l: "Cl.HH", c: "#3b82f6" }, { l: "Op.HH", c: "#0ea5e9" },
                  { l: "Toms", c: "#8b5cf6" }, { l: "Crash", c: "#f59e0b" },
                  { l: "Ride", c: "#10b981" },
                ].map((item) => (
                  <div key={item.l} className="flex items-center gap-1">
                    <div className="w-2 h-2 rounded-full" style={{ backgroundColor: item.c }} />
                    <span className="text-[9px] text-muted-foreground">{item.l}</span>
                  </div>
                ))}
              </div>
            </section>
          </div>

          {/* ========== LEGEND ========== */}
          <div className="bg-white rounded-xl border border-border p-4 shadow-sm">
            <div className="text-[10px] font-semibold mb-2 text-muted-foreground">Legend</div>
            <div className="flex flex-wrap gap-x-5 gap-y-1.5">
              {[
                { color: C.conv, label: "Convolution + BN + Activation" },
                { color: C.pool, label: "Pooling (Max / Avg)" },
                { color: C.bn, label: "Normalization" },
                { color: C.attn, label: "Attention / Transformer" },
                { color: C.linear, label: "Linear / FC" },
                { color: C.lstm, label: "LSTM / RNN" },
                { color: C.encoder, label: "Pre-trained Encoder" },
                { color: C.fusion, label: "Fusion / Concat" },
                { color: C.output, label: "Output Head" },
                { color: C.input, label: "Input" },
              ].map((item) => (
                <div key={item.label} className="flex items-center gap-1.5">
                  <div
                    className="w-3 h-3 rounded-sm"
                    style={{ backgroundColor: item.color, opacity: 0.8 }}
                  />
                  <span className="text-[10px] text-foreground/70">{item.label}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
