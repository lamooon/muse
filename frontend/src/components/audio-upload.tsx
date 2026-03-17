"use client";

import type React from "react";
import { useState, useCallback } from "react";
import { Upload, File, X, CheckCircle, AlertCircle, Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { TranscriptionAPI, type TranscriptionResult } from "@/lib/transcription-api";

interface UploadedFile {
  file: File;
  status: "uploading" | "processing" | "completed" | "error";
  progress: number;
  transcriptionResult?: TranscriptionResult;
  error?: string;
}

interface AudioUploadProps {
  onTranscriptionComplete?: (result: TranscriptionResult) => void;
  onFileSelect?: (file: File) => void;
}

export function AudioUpload({
  onTranscriptionComplete,
  onFileSelect,
}: AudioUploadProps) {
  const [uploadedFile, setUploadedFile] = useState<UploadedFile | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const handleFileUpload = async (file: File) => {
    onFileSelect?.(file);

    setUploadedFile({
      file,
      status: "uploading",
      progress: 0,
    });

    try {
      const progressInterval = setInterval(() => {
        setUploadedFile((prev) => {
          if (!prev || prev.progress >= 90) {
            clearInterval(progressInterval);
            return prev;
          }
          return { ...prev, progress: prev.progress + 5 };
        });
      }, 200);

      const { job_id } = await TranscriptionAPI.upload(file);

      setUploadedFile((prev) =>
        prev ? { ...prev, status: "processing", progress: 90 } : null
      );

      clearInterval(progressInterval);

      const pollInterval = setInterval(async () => {
        try {
          const result = await TranscriptionAPI.pollStatus(job_id, file.name);
          if (result.status === "completed") {
            clearInterval(pollInterval);
            setUploadedFile((prev) =>
              prev
                ? {
                    ...prev,
                    status: "completed",
                    progress: 100,
                    transcriptionResult: result,
                  }
                : null
            );
            onTranscriptionComplete?.(result);
          }
        } catch (err) {
          console.error("Polling error", err);
          clearInterval(pollInterval);
          setUploadedFile((prev) =>
            prev
              ? { ...prev, status: "error", error: "Failed to check job status" }
              : null
          );
        }
      }, 3000);
    } catch (error) {
      console.error("Upload error", error);
      setUploadedFile((prev) =>
        prev
          ? {
              ...prev,
              status: "error",
              error:
                error instanceof Error ? error.message : "Transcription failed",
            }
          : null
      );
    }
  };

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragOver(false);
      const files = Array.from(e.dataTransfer.files);
      const audioFile = files.find(
        (file) =>
          file.name.toLowerCase().endsWith(".mp3") ||
          file.name.toLowerCase().endsWith(".wav") ||
          file.name.toLowerCase().endsWith(".flac")
      );
      if (audioFile) handleFileUpload(audioFile);
    },
    [] // eslint-disable-line react-hooks/exhaustive-deps
  );

  const removeFile = () => setUploadedFile(null);

  const downloadFiles = async () => {
    if (!uploadedFile?.transcriptionResult) return;
    const { transcriptionResult } = uploadedFile;

    if (transcriptionResult.zipUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.zipUrl,
        "transcription_results.zip"
      );
      return;
    }

    if (transcriptionResult.pdfUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.pdfUrl,
        `${transcriptionResult.originalFile}.pdf`
      );
    }
    if (transcriptionResult.midiUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.midiUrl,
        `${transcriptionResult.originalFile}.mid`
      );
    }
    if (transcriptionResult.musicXmlUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.musicXmlUrl,
        `${transcriptionResult.originalFile}.musicxml`
      );
    }
  };

  return (
    <>
      {!uploadedFile ? (
        /* Upload Dropzone */
        <div
          className={`border-2 border-dashed rounded-xl p-10 text-center transition-all ${
            isDragOver
              ? "border-[#f50] bg-[#fff0e6] dropzone-active"
              : "border-border hover:border-[#f50]/50 upload-gradient"
          }`}
          onDrop={handleDrop}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
        >
          <div className="w-14 h-14 rounded-full bg-[#fff0e6] flex items-center justify-center mx-auto mb-4">
            <Upload className="w-6 h-6 text-[#f50]" />
          </div>
          <p className="text-base font-medium mb-1">
            Drop your audio file here
          </p>
          <p className="text-sm text-muted-foreground mb-5">
            MP3, WAV, or FLAC up to 500MB
          </p>
          <Button
            onClick={() => document.getElementById("file-input")?.click()}
            className="bg-[#f50] hover:bg-[#e04d00] text-white"
          >
            Choose File
          </Button>
          <input
            id="file-input"
            type="file"
            accept=".mp3,.wav,.flac,audio/mpeg,audio/wav,audio/flac"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFileUpload(file);
            }}
          />
        </div>
      ) : (
        /* Upload status */
        <div className="bg-white rounded-xl border border-border p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-lg bg-[#fff0e6] flex items-center justify-center">
                <File className="w-5 h-5 text-[#f50]" />
              </div>
              <div>
                <p className="font-medium text-sm">{uploadedFile.file.name}</p>
                <p className="text-xs text-muted-foreground">
                  {(uploadedFile.file.size / 1024 / 1024).toFixed(1)} MB
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {uploadedFile.status === "completed" && (
                <CheckCircle className="w-5 h-5 text-emerald-500" />
              )}
              {uploadedFile.status === "error" && (
                <AlertCircle className="w-5 h-5 text-destructive" />
              )}
              <Button
                variant="ghost"
                size="sm"
                onClick={removeFile}
                className="h-8 w-8 p-0"
              >
                <X className="w-4 h-4" />
              </Button>
            </div>
          </div>

          {/* Progress */}
          {uploadedFile.status !== "completed" &&
            uploadedFile.status !== "error" && (
              <div className="space-y-2">
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span className="capitalize">{uploadedFile.status}...</span>
                  <span>{uploadedFile.progress}%</span>
                </div>
                <Progress value={uploadedFile.progress} className="h-1.5" />
              </div>
            )}

          {/* Error */}
          {uploadedFile.status === "error" && (
            <div className="p-3 bg-red-50 border border-red-200 rounded-lg">
              <p className="text-sm text-red-600">{uploadedFile.error}</p>
            </div>
          )}

          {/* Completed */}
          {uploadedFile.status === "completed" &&
            uploadedFile.transcriptionResult && (
              <Button
                onClick={downloadFiles}
                variant="outline"
                className="w-full"
              >
                <Download className="w-4 h-4 mr-2" />
                Download All Results (ZIP)
              </Button>
            )}
        </div>
      )}
    </>
  );
}
