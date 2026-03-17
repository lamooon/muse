"use client";

import { Navigation } from "@/components/navigation";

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
            left: depth,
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

/** Arrow between blocks */
function Arr() {
  return (
    <div className="flex items-center shrink-0 mx-0.5">
      <div className="w-4 h-px bg-gray-400" />
      <div className="w-0 h-0 border-t-[3px] border-t-transparent border-b-[3px] border-b-transparent border-l-[5px] border-l-gray-400" />
    </div>
  );
}

/** Down arrow for vertical flow */
function DownArr() {
  return (
    <div className="flex flex-col items-center my-1 shrink-0">
      <div className="h-3 w-px bg-gray-400" />
      <div className="w-0 h-0 border-l-[3px] border-l-transparent border-r-[3px] border-r-transparent border-t-[5px] border-t-gray-400" />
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
              { l: "Demucs Separation", c: C.conv },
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

          {/* ========== 1. DEMUCS ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">1. Source Separation (Demucs)</h2>
              <span className="text-[10px] text-muted-foreground">Hybrid Transformer, Meta AI</span>
            </div>

            <div className="flex flex-col lg:flex-row gap-6">
              {/* Spectral branch */}
              <div className="flex-1">
                <div className="text-[10px] font-medium text-blue-500 mb-1">Spectral Branch</div>
                <Flow>
                  <Block w={30} h={55} d={15} color={C.input} label="Input" dim="stereo" />
                  <Arr />
                  <Block w={28} h={50} d={14} color={C.conv} label="STFT" />
                  <Arr />
                  <Block w={30} h={48} d={16} color={C.conv} label="Conv2d" dim="48ch" />
                  <Arr />
                  <Block w={34} h={44} d={18} color={C.conv} label="Conv2d" dim="96ch" />
                  <Arr />
                  <Block w={38} h={40} d={22} color={C.conv} label="Conv2d" dim="192ch" />
                  <Arr />
                  <Block w={44} h={36} d={26} color={C.conv} label="Conv2d" dim="384ch" />
                </Flow>
              </div>

              {/* Temporal branch */}
              <div className="flex-1">
                <div className="text-[10px] font-medium text-sky-500 mb-1">Temporal Branch</div>
                <Flow>
                  <Block w={30} h={55} d={15} color={C.input} label="Input" dim="stereo" />
                  <Arr />
                  <Block w={30} h={48} d={16} color={C.encoder} label="1D Conv" dim="48ch" />
                  <Arr />
                  <Block w={34} h={44} d={18} color={C.encoder} label="1D Conv" dim="96ch" />
                  <Arr />
                  <Block w={38} h={40} d={22} color={C.encoder} label="1D Conv" dim="192ch" />
                  <Arr />
                  <Block w={44} h={36} d={26} color={C.encoder} label="GLU" dim="384ch" />
                </Flow>
              </div>
            </div>

            {/* Cross-attention + output */}
            <div className="flex items-center gap-2 mt-3">
              <DownArr />
              <Flow>
                <Block w={56} h={32} d={28} color={C.attn} label="Cross-Attn x5" dim="8 heads, d=384" />
                <Arr />
                <Block w={50} h={30} d={24} color={C.fusion} label="Mask Est." dim="sigmoid" />
                <Arr />
                <Block w={26} h={40} d={12} color={C.output} dim="vocals" />
                <Block w={26} h={40} d={12} color={C.output} dim="bass" />
                <Block w={26} h={40} d={12} color={C.output} dim="drums" />
                <Block w={26} h={40} d={12} color={C.output} dim="other" />
              </Flow>
            </div>
          </section>

          {/* ========== 2a. BASS V2 ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">2a. Bass Transcription (V2)</h2>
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
                <Block w={32} h={32} d={16} color={C.output} label="Onset" dim="768>384>40" />
                <Block w={32} h={32} d={16} color={C.output} label="Frame" dim="808>384>40" />
              </Flow>
              <div className="text-[9px] text-muted-foreground mt-1 ml-1">Output: 40 MIDI pitches (28-67)</div>
            </div>
          </section>

          {/* ========== 2b. VOCALS ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">2b. Vocal Transcription</h2>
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
              <Block w={30} h={32} d={16} color={C.output} label="Pitch" dim="1024>48" />
              <Block w={28} h={28} d={14} color={C.attn} label="Voiced" dim="1024>1" />
            </Flow>
            <div className="text-[9px] text-muted-foreground mt-1 ml-1">
              Each Conv+Res = Conv1d(k=3) + BatchNorm + ReLU + ResidualBlock with skip connection. Output: 48 MIDI pitches (36-84)
            </div>
          </section>

          {/* ========== 2c. DRUMS ========== */}
          <section className="bg-white rounded-xl border border-border p-5 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <h2 className="text-sm font-semibold">2c. Drum Transcription</h2>
              <span className="text-[10px] text-muted-foreground">WavLM + Dual Heads</span>
            </div>

            <Flow>
              <Block w={28} h={50} d={14} color={C.input} label="drums" dim="16kHz" />
              <Arr />
              <Block w={34} h={46} d={18} color={C.encoder} label="CNN Feat." dim="7 layers" />
              <Arr />
              <Block w={50} h={42} d={28} color={C.encoder} label="WavLM x12" dim="768-d, 8 heads" />
              <Arr />
              <Block w={30} h={34} d={16} color={C.output} label="Frame" dim="768>384>9" />
              <Block w={28} h={30} d={14} color={C.output} label="Onset" dim="768>192>9" />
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
              <h2 className="text-sm font-semibold">3. Post-Processing + Export</h2>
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
