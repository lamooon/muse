"use client";

import type React from "react";
import { useState, useCallback } from "react";
import { Upload, File, X, CheckCircle, AlertCircle, AlertTriangle, Download, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { TranscriptionAPI, type TranscriptionResult } from "@/lib/transcription-api";

interface UploadedFile {
  file: File;
  status: "uploading" | "processing" | "completed" | "completed_partial" | "error";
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
      // Simulate upload progress (0–10%) while the file is being sent
      const progressInterval = setInterval(() => {
        setUploadedFile((prev) => {
          if (!prev || prev.progress >= 10) {
            clearInterval(progressInterval);
            return prev;
          }
          return { ...prev, progress: prev.progress + 1 };
        });
      }, 200);

      const { job_id } = await TranscriptionAPI.upload(file);
      clearInterval(progressInterval);

      // Upload done — switch to processing, start polling backend for real progress
      setUploadedFile((prev) =>
        prev ? { ...prev, status: "processing", progress: 10 } : null
      );

      const pollInterval = setInterval(async () => {
        try {
          const result = await TranscriptionAPI.pollStatus(job_id, file.name);

          // Update instrument status during processing
          if (result.status === "processing" && result.instrumentStatus) {
            setUploadedFile((prev) =>
              prev
                ? { ...prev, transcriptionResult: result }
                : null
            );
          }

          // Terminal states: completed, completed_partial, error
          if (result.status === "completed" || result.status === "completed_partial") {
            clearInterval(pollInterval);
            setUploadedFile((prev) =>
              prev
                ? {
                    ...prev,
                    status: result.status as "completed" | "completed_partial",
                    progress: 100,
                    transcriptionResult: result,
                  }
                : null
            );
            onTranscriptionComplete?.(result);
          } else if (result.status === "error") {
            clearInterval(pollInterval);
            setUploadedFile((prev) =>
              prev
                ? {
                    ...prev,
                    status: "error",
                    error: result.error || "Processing failed",
                    transcriptionResult: result,
                  }
                : null
            );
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
              {uploadedFile.status === "completed_partial" && (
                <AlertTriangle className="w-5 h-5 text-amber-500" />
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

          {/* Per-instrument progress (during processing) */}
          {(uploadedFile.status === "uploading" || uploadedFile.status === "processing") && (
            <div className="space-y-2">
              {uploadedFile.status === "uploading" ? (
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>Uploading...</span>
                  <span>{uploadedFile.progress}%</span>
                </div>
              ) : uploadedFile.transcriptionResult?.instrumentStatus ? (
                <div className="space-y-1.5">
                  {Object.entries(uploadedFile.transcriptionResult.instrumentStatus).map(
                    ([inst, info]) => (
                      <div key={inst} className="flex items-center justify-between text-xs">
                        <span className="capitalize font-medium w-16">{inst}</span>
                        <span className={
                          info.status === "completed" ? "text-emerald-600" :
                          info.status === "failed" ? "text-red-500" :
                          info.status === "in_progress" ? "text-[#f50]" :
                          "text-muted-foreground"
                        }>
                          {info.status === "in_progress" && (
                            <Loader2 className="w-3 h-3 inline mr-1 animate-spin" />
                          )}
                          {info.status === "completed" && (
                            <CheckCircle className="w-3 h-3 inline mr-1" />
                          )}
                          {info.status === "failed" && (
                            <AlertCircle className="w-3 h-3 inline mr-1" />
                          )}
                          {info.status === "pending" ? "Waiting" :
                           info.status === "in_progress" ? "Processing" :
                           info.status === "completed" ? `Done${info.notes ? ` (${info.notes} notes)` : info.hits ? ` (${info.hits} hits)` : ""}` :
                           info.status === "failed" ? "Failed" : info.status}
                        </span>
                      </div>
                    )
                  )}
                </div>
              ) : (
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>Processing...</span>
                </div>
              )}
              <Progress value={uploadedFile.progress} className="h-1.5" />
            </div>
          )}

          {/* Error */}
          {uploadedFile.status === "error" && (
            <div className="space-y-2">
              <div className="p-3 bg-red-50 border border-red-200 rounded-lg">
                <p className="text-sm text-red-600">{uploadedFile.error}</p>
              </div>
              {uploadedFile.transcriptionResult?.instrumentStatus && (
                <div className="space-y-1">
                  {Object.entries(uploadedFile.transcriptionResult.instrumentStatus).map(
                    ([inst, info]) => (
                      <div key={inst} className="flex items-center justify-between text-xs">
                        <span className="capitalize font-medium w-16">{inst}</span>
                        <span className={info.status === "failed" ? "text-red-500" : "text-muted-foreground"}>
                          {info.status === "failed" ? info.error || "Failed" : info.status}
                        </span>
                      </div>
                    )
                  )}
                </div>
              )}
            </div>
          )}

          {/* Completed partial — warning + download */}
          {uploadedFile.status === "completed_partial" &&
            uploadedFile.transcriptionResult && (
              <div className="space-y-3">
                <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg space-y-1">
                  <div className="flex items-center gap-1.5">
                    <AlertTriangle className="w-4 h-4 text-amber-600" />
                    <p className="text-sm font-medium text-amber-700">Some instruments failed</p>
                  </div>
                  {uploadedFile.transcriptionResult.instrumentStatus &&
                    Object.entries(uploadedFile.transcriptionResult.instrumentStatus)
                      .filter(([, info]) => info.status === "failed")
                      .map(([inst, info]) => (
                        <p key={inst} className="text-xs text-amber-600 ml-5.5">
                          {inst}: {info.error || "Unknown error"}
                        </p>
                      ))}
                </div>
                <Button
                  onClick={downloadFiles}
                  variant="outline"
                  className="w-full"
                >
                  <Download className="w-4 h-4 mr-2" />
                  Download Available Results (ZIP)
                </Button>
              </div>
            )}

          {/* Completed - download */}
          {uploadedFile.status === "completed" &&
            uploadedFile.transcriptionResult && (
              <Button
                onClick={downloadFiles}
                variant="outline"
                className="w-full"
              >
                <Download className="w-4 h-4 mr-2" />
                Download ZIP
              </Button>
            )}
        </div>
      )}
    </>
  );
}
