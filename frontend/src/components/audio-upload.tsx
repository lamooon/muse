"use client"

import type React from "react"
import { useState, useCallback } from "react"
import { Upload, File, X, CheckCircle, AlertCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"
import { TranscriptionAPI, type TranscriptionResult } from "@/lib/transcription-api"

interface UploadedFile {
  file: File
  status: "uploading" | "processing" | "completed" | "error"
  progress: number
  transcriptionResult?: TranscriptionResult
  error?: string
}

interface AudioUploadProps {
  onTranscriptionComplete?: (result: TranscriptionResult) => void
  onFileSelect?: (file: File) => void;
}

export function AudioUpload({ onTranscriptionComplete, onFileSelect }: AudioUploadProps) {
  const [uploadedFile, setUploadedFile] = useState<UploadedFile | null>(null)
  const [isDragOver, setIsDragOver] = useState(false)

  // Handle upload logic
  const handleFileUpload = async (file: File) => {
    // 1. Notify parent immediately so AudioPlayer can get the blob
    onFileSelect?.(file);

    setUploadedFile({
      file,
      status: "uploading",
      progress: 0,
    });

    try {
      // Simulate progress bar (frontend‑side only)
      const progressInterval = setInterval(() => {
        setUploadedFile((prev) => {
          if (!prev || prev.progress >= 90) {
            clearInterval(progressInterval)
            return prev
          }
          return { ...prev, progress: prev.progress + 5 }
        })
      }, 200)

      // Upload → Django backend
      const { job_id } = await TranscriptionAPI.upload(file)

      setUploadedFile((prev) =>
        prev ? { ...prev, status: "processing", progress: 90 } : null
      )

      clearInterval(progressInterval)

      // Start polling for results
      const pollInterval = setInterval(async () => {
        try {
          const result = await TranscriptionAPI.pollStatus(job_id, file.name)
          if (result.status === "completed") {
            clearInterval(pollInterval)
            setUploadedFile((prev) =>
              prev
                ? { ...prev, status: "completed", progress: 100, transcriptionResult: result }
                : null
            )
            onTranscriptionComplete?.(result)
          }
        } catch (err) {
          console.error("Polling error", err)
          clearInterval(pollInterval)
          setUploadedFile((prev) =>
            prev ? { ...prev, status: "error", error: "Failed to check job status" } : null
          )
        }
      }, 3000)
    } catch (error) {
      console.error("Upload error", error)
      setUploadedFile((prev) =>
        prev
          ? {
            ...prev,
            status: "error",
            error:
              error instanceof Error ? error.message : "Transcription failed",
          }
          : null
      )
    }
  }

  // Handle drag & drop
  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(false)
    const files = Array.from(e.dataTransfer.files)
    const audioFile = files.find(
      (file) =>
        file.type.startsWith("audio/") ||
        file.name.toLowerCase().endsWith(".mp3") ||
        file.name.toLowerCase().endsWith(".wav")
    )

    if (audioFile) handleFileUpload(audioFile)
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const removeFile = () => {
    setUploadedFile(null)
  }

  const downloadFiles = async () => {
    if (!uploadedFile?.transcriptionResult) return
    const { transcriptionResult } = uploadedFile

    // Prefer ZIP download
    if (transcriptionResult.zipUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.zipUrl,
        "transcription_results.zip"
      )
      return
    }

    if (transcriptionResult.pdfUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.pdfUrl,
        `${transcriptionResult.originalFile}.pdf`
      )
    }
    if (transcriptionResult.midiUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.midiUrl,
        `${transcriptionResult.originalFile}.mid`
      )
    }
    if (transcriptionResult.musicXmlUrl) {
      await TranscriptionAPI.downloadFile(
        transcriptionResult.musicXmlUrl,
        `${transcriptionResult.originalFile}.musicxml`
      )
    }
  }

  return (
    <Card className="h-fit">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Upload className="w-5 h-5" />
          Upload Audio File
        </CardTitle>
      </CardHeader>
      <CardContent>
        {!uploadedFile ? (
          // Upload Dropzone
          <div
            className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${isDragOver ? "border-primary bg-primary/5" : "border-border hover:border-primary/50"
              }`}
            onDrop={handleDrop}
            onDragOver={(e) => {
              e.preventDefault()
              setIsDragOver(true)
            }}
            onDragLeave={() => setIsDragOver(false)}
          >
            <Upload className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
            <p className="text-lg font-medium mb-2">Drop your audio file here</p>
            <p className="text-sm text-muted-foreground mb-4">
              Supports MP3 & WAV files up to 50MB
            </p>
            <Button
              onClick={() => document.getElementById("file-input")?.click()}
              className="pulse-glow"
            >
              Choose File
            </Button>
            <input
              id="file-input"
              type="file"
              accept="audio/*,.mp3,.wav"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) handleFileUpload(file)
              }}
            />
          </div>
        ) : (
          // Uploaded File Info
          <div className="space-y-4">
            <div className="flex items-center justify-between p-4 bg-muted/50 rounded-lg">
              <div className="flex items-center gap-3">
                <File className="w-8 h-8 text-primary" />
                <div>
                  <p className="font-medium">{uploadedFile.file.name}</p>
                  <p className="text-sm text-muted-foreground">
                    {(uploadedFile.file.size / 1024 / 1024).toFixed(2)} MB
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {uploadedFile.status === "completed" && (
                  <CheckCircle className="w-5 h-5 text-green-500" />
                )}
                {uploadedFile.status === "error" && (
                  <AlertCircle className="w-5 h-5 text-red-500" />
                )}
                <Button variant="ghost" size="sm" onClick={removeFile}>
                  <X className="w-4 h-4" />
                </Button>
              </div>
            </div>

            {/* Progress */}
            {uploadedFile.status !== "completed" &&
              uploadedFile.status !== "error" && (
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <span className="capitalize">{uploadedFile.status}...</span>
                    <span>{uploadedFile.progress}%</span>
                  </div>
                  <Progress value={uploadedFile.progress} className="h-2" />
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
                <div className="space-y-3">
                  <div className="p-3 bg-green-50 border border-green-200 rounded-lg">
                    <p className="text-sm text-green-600 font-medium">
                      Transcription completed successfully!
                    </p>
                  </div>
                  <Button onClick={downloadFiles} className="w-full">
                    Download All Results (ZIP)
                  </Button>
                </div>
              )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}