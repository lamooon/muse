"use client";

import { Music, Mic, Drum, Guitar, Piano, Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { TranscriptionAPI, type StemFiles } from "@/lib/transcription-api";

interface StemSelectorProps {
  stems: Record<string, StemFiles>;
  selectedStem: string;
  onSelectStem: (stem: string) => void;
}

const STEM_CONFIG: Record<
  string,
  { icon: React.ElementType; label: string; color: string; bg: string }
> = {
  vocals: { icon: Mic, label: "Vocals", color: "text-pink-600", bg: "bg-pink-50" },
  bass: { icon: Guitar, label: "Bass", color: "text-amber-600", bg: "bg-amber-50" },
  drums: { icon: Drum, label: "Drums", color: "text-blue-600", bg: "bg-blue-50" },
  other: { icon: Music, label: "Other", color: "text-purple-600", bg: "bg-purple-50" },
  piano: { icon: Piano, label: "Piano", color: "text-emerald-600", bg: "bg-emerald-50" },
};

export function StemSelector({
  stems,
  selectedStem,
  onSelectStem,
}: StemSelectorProps) {
  const availableStems = Object.keys(stems);

  const handleDownload = async (stemName: string) => {
    const stemFiles = stems[stemName];
    if (stemFiles) {
      await TranscriptionAPI.downloadStem(stemFiles, stemName);
    }
  };

  return (
    <div className="bg-white rounded-xl border border-border p-5 shadow-sm">
      <h3 className="text-sm font-medium mb-4">Instrument Stems</h3>

      <div className="space-y-2">
        {availableStems.map((stemName) => {
          const config = STEM_CONFIG[stemName] || {
            icon: Music,
            label: stemName.charAt(0).toUpperCase() + stemName.slice(1),
            color: "text-gray-600",
            bg: "bg-gray-50",
          };
          const Icon = config.icon;
          const isSelected = selectedStem === stemName;
          const hasFiles =
            stems[stemName] && Object.keys(stems[stemName]).length > 0;

          return (
            <div
              key={stemName}
              className={`flex items-center justify-between p-3 rounded-lg transition-all cursor-pointer ${
                isSelected
                  ? "bg-[#fff0e6] border border-[#f50]/20"
                  : "hover:bg-muted/50 border border-transparent"
              }`}
              onClick={() => onSelectStem(stemName)}
            >
              <div className="flex items-center gap-3">
                <div
                  className={`w-8 h-8 rounded-md flex items-center justify-center ${
                    isSelected ? "bg-[#f50]" : config.bg
                  }`}
                >
                  <Icon
                    className={`w-4 h-4 ${
                      isSelected ? "text-white" : config.color
                    }`}
                  />
                </div>
                <div>
                  <p className="text-sm font-medium">{config.label}</p>
                  <div className="flex gap-1.5 mt-0.5">
                    {stems[stemName]?.midi && (
                      <span className="text-[10px] px-1.5 py-0.5 bg-muted rounded text-muted-foreground">
                        MIDI
                      </span>
                    )}
                    {stems[stemName]?.musicxml && (
                      <span className="text-[10px] px-1.5 py-0.5 bg-muted rounded text-muted-foreground">
                        XML
                      </span>
                    )}
                    {stems[stemName]?.pdf && (
                      <span className="text-[10px] px-1.5 py-0.5 bg-muted rounded text-muted-foreground">
                        PDF
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {hasFiles && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-8 w-8 p-0"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleDownload(stemName);
                  }}
                  title={`Download ${config.label} files`}
                >
                  <Download className="w-3.5 h-3.5 text-muted-foreground" />
                </Button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
