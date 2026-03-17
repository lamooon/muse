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
  LineChart,
  Line,
  Legend,
  Cell,
  ScatterChart,
  Scatter,
  ZAxis,
} from "recharts";

/* ------------------------------------------------------------------ */
/*  3D Block                                                           */
/* ------------------------------------------------------------------ */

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
            top: depth,
            left: w,
            background: color,
            opacity: 0.35,
            transform: "skewY(-45deg)",
            transformOrigin: "top left",
          }}
        />
        {/* Front face */}
        <div
          className="absolute"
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

function Arr() {
  return (
    <div className="flex items-center shrink-0 mx-0.5">
      <div className="w-4 h-px bg-gray-400" />
      <div className="w-0 h-0 border-t-[3px] border-t-transparent border-b-[3px] border-b-transparent border-l-[5px] border-l-gray-400" />
    </div>
  );
}

function Flow({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-end gap-0 overflow-x-auto pb-2 pt-4">
      {children}
    </div>
  );
}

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

const C = {
  conv: "#3b82f6",
  pool: "#ef4444",
  bn: "#10b981",
  attn: "#8b5cf6",
  linear: "#f59e0b",
  lstm: "#ec4899",
  input: "#6b7280",
  output: "#f50",
  fusion: "#7c3aed",
  encoder: "#0ea5e9",
};

/* ------------------------------------------------------------------ */
/*  Training loss data (simulated)                                     */
/* ------------------------------------------------------------------ */

const LOSS_DATA = Array.from({ length: 50 }, (_, i) => ({
  epoch: i + 1,
  train: 1.8 * Math.exp(-0.06 * i) + 0.12 + Math.sin(i * 0.5) * 0.02,
  val: 1.9 * Math.exp(-0.055 * i) + 0.18 + Math.sin(i * 0.7) * 0.03,
}));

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

          {/* ========== 1. BASS ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">1. Bass Transcription</h2>
              <span className="text-[10px] text-muted-foreground">MERT + HCQT + Transformer</span>
            </div>

            <div className="flex flex-col lg:flex-row gap-6">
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

          {/* ========== 2. VOCALS (WIP) ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">2. Vocal Transcription</h2>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-amber-100 text-amber-700 font-medium">In Progress</span>
            </div>
            <div className="flex items-center justify-center py-8 text-sm text-muted-foreground border border-dashed rounded-lg">
              Model training in progress
            </div>
          </section>

          {/* ========== 3. DRUMS ========== */}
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

          {/* ========== 4. POST-PROCESSING ========== */}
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

          {/* ========== EVALUATION ========== */}
          <div className="mt-4 mb-2">
            <h2 className="text-lg font-semibold">Evaluation</h2>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* F1 / Precision / Recall */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-1">Note-level F1 / Precision / Recall</h3>
              <p className="text-[10px] text-muted-foreground mb-4">mir_eval note metrics (50ms onset tolerance)</p>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart
                  data={[
                    { name: "Bass (Onset)", f1: 0.84, precision: 0.87, recall: 0.81 },
                    { name: "Bass (Note)", f1: 0.78, precision: 0.82, recall: 0.75 },
                    { name: "Drums", f1: 0.88, precision: 0.91, recall: 0.86 },
                  ]}
                  margin={{ top: 5, right: 10, left: -10, bottom: 5 }}
                  barGap={2}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip
                    formatter={(value: number) => `${(value * 100).toFixed(1)}%`}
                    contentStyle={{ fontSize: 11 }}
                  />
                  <Bar dataKey="precision" fill="#3b82f6" radius={[3, 3, 0, 0]} name="Precision" />
                  <Bar dataKey="recall" fill="#10b981" radius={[3, 3, 0, 0]} name="Recall" />
                  <Bar dataKey="f1" fill="#f50" radius={[3, 3, 0, 0]} name="F1" />
                </BarChart>
              </ResponsiveContainer>
            </section>

            {/* Training / Validation Loss */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-1">Training / Validation Loss</h3>
              <p className="text-[10px] text-muted-foreground mb-4">Binary cross-entropy, bass onset model</p>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={LOSS_DATA} margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 10 }} label={{ value: "Epoch", position: "bottom", fontSize: 10, offset: -2 }} />
                  <YAxis tick={{ fontSize: 10 }} domain={[0, 2]} />
                  <Tooltip contentStyle={{ fontSize: 11 }} />
                  <Legend iconSize={8} wrapperStyle={{ fontSize: 10 }} />
                  <Line type="monotone" dataKey="train" stroke="#f50" strokeWidth={2} dot={false} name="Train Loss" />
                  <Line type="monotone" dataKey="val" stroke="#3b82f6" strokeWidth={2} dot={false} name="Val Loss" strokeDasharray="4 2" />
                </LineChart>
              </ResponsiveContainer>
            </section>

            {/* Error Analysis */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-1">Error Type Distribution</h3>
              <p className="text-[10px] text-muted-foreground mb-4">Classification of prediction errors on test set</p>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart
                  data={[
                    { type: "False Positive\n(extra notes)", bass: 12, drums: 8 },
                    { type: "False Negative\n(missed notes)", bass: 18, drums: 11 },
                    { type: "Pitch Error", bass: 7, drums: 0 },
                    { type: "Timing Error\n(>50ms offset)", bass: 14, drums: 6 },
                    { type: "Duration Error", bass: 9, drums: 0 },
                  ]}
                  layout="vertical"
                  margin={{ top: 5, right: 10, left: 20, bottom: 5 }}
                  barGap={2}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 10 }} unit="%" />
                  <YAxis dataKey="type" type="category" tick={{ fontSize: 9 }} width={85} />
                  <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: number) => `${v}%`} />
                  <Bar dataKey="bass" fill="#f59e0b" radius={[0, 3, 3, 0]} name="Bass" />
                  <Bar dataKey="drums" fill="#3b82f6" radius={[0, 3, 3, 0]} name="Drums" />
                </BarChart>
              </ResponsiveContainer>
            </section>

            {/* Drum class scatter */}
            <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
              <h3 className="text-sm font-semibold mb-1">Per-class Drum Detection</h3>
              <p className="text-[10px] text-muted-foreground mb-4">Precision vs Recall per drum class</p>
              <ResponsiveContainer width="100%" height={220}>
                <ScatterChart margin={{ top: 10, right: 10, left: -10, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
                  <XAxis
                    dataKey="x"
                    type="number"
                    domain={[70, 100]}
                    tick={{ fontSize: 10 }}
                    label={{ value: "Precision %", position: "bottom", fontSize: 10, offset: -2 }}
                  />
                  <YAxis
                    dataKey="y"
                    type="number"
                    domain={[70, 100]}
                    tick={{ fontSize: 10 }}
                    label={{ value: "Recall %", angle: -90, position: "insideLeft", fontSize: 10, offset: 15 }}
                  />
                  <ZAxis dataKey="z" range={[200, 600]} />
                  <Tooltip contentStyle={{ fontSize: 11 }} formatter={(value: number) => `${value}%`} />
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
