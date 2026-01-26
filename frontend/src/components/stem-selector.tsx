// src/components/stem-selector.tsx
"use client";

import { Music, Mic, Drum, Guitar, Piano } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { TranscriptionAPI, type StemFiles } from "@/lib/transcription-api";

interface StemSelectorProps {
  stems: Record<string, StemFiles>;
  selectedStem: string;
  onSelectStem: (stem: string) => void;
}

const STEM_CONFIG: Record<string, { icon: React.ElementType; label: string; color: string }> = {
  vocals: { icon: Mic, label: "Vocals", color: "text-pink-500" },
  bass: { icon: Guitar, label: "Bass", color: "text-amber-500" },
  drums: { icon: Drum, label: "Drums", color: "text-blue-500" },
  other: { icon: Music, label: "Other", color: "text-purple-500" },
  piano: { icon: Piano, label: "Piano", color: "text-green-500" },
};

export function StemSelector({ stems, selectedStem, onSelectStem }: StemSelectorProps) {
  const availableStems = Object.keys(stems);

  const handleDownload = async (stemName: string) => {
    const stemFiles = stems[stemName];
    if (stemFiles) {
      await TranscriptionAPI.downloadStem(stemFiles, stemName);
    }
  };

  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="text-sm font-medium">Instrument Stems</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex flex-wrap gap-2">
          {availableStems.map((stemName) => {
            const config = STEM_CONFIG[stemName] || {
              icon: Music,
              label: stemName.charAt(0).toUpperCase() + stemName.slice(1),
              color: "text-gray-500"
            };
            const Icon = config.icon;
            const isSelected = selectedStem === stemName;
            const hasFiles = stems[stemName] && Object.keys(stems[stemName]).length > 0;

            return (
              <div key={stemName} className="flex gap-1">
                <Button
                  variant={isSelected ? "default" : "outline"}
                  size="sm"
                  onClick={() => onSelectStem(stemName)}
                  disabled={!hasFiles}
                  className={`flex items-center gap-2 ${isSelected ? "" : config.color}`}
                >
                  <Icon className="w-4 h-4" />
                  {config.label}
                </Button>
                {hasFiles && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => handleDownload(stemName)}
                    title={`Download ${config.label} files`}
                  >
                    ↓
                  </Button>
                )}
              </div>
            );
          })}
        </div>

        {/* File indicators for selected stem */}
        {stems[selectedStem] && (
          <div className="mt-3 flex gap-2 text-xs text-muted-foreground">
            {stems[selectedStem].midi && (
              <span className="px-2 py-1 bg-muted rounded">MIDI ✓</span>
            )}
            {stems[selectedStem].musicxml && (
              <span className="px-2 py-1 bg-muted rounded">MusicXML ✓</span>
            )}
            {stems[selectedStem].pdf && (
              <span className="px-2 py-1 bg-muted rounded">PDF ✓</span>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}