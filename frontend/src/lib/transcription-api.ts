
export interface StemFiles {
  pdf?: string;
  midi?: string;
  musicxml?: string;
  audio?: string;
}

export interface InstrumentStatus {
  status: "pending" | "in_progress" | "completed" | "failed";
  notes?: number;
  hits?: number;
  chords?: number;
  error?: string;
}

export interface TranscriptionResult {
  id: string;
  status: "processing" | "completed" | "completed_partial" | "error";
  originalFile: string;
  stems?: Record<string, StemFiles>;
  error?: string;
  instrumentStatus?: Record<string, InstrumentStatus>;
  // Convenience accessors for "primary" stem (first available)
  pdfUrl?: string;
  midiUrl?: string;
  musicXmlUrl?: string;
  zipUrl?: string;
}

export const TranscriptionAPI = {
  /**
   * Upload audio file to Django backend
   */
  async upload(file: File): Promise<{ job_id: string }> {
    const formData = new FormData();
    formData.append("file", file);

    const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

    const res = await fetch(`${API_URL}/api/upload/`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const errorText = await res.text();
      let errorMsg = `Upload failed: ${res.status}`;
      try {
        const errorJson = JSON.parse(errorText);
        if (errorJson.error) errorMsg = errorJson.error;
      } catch {
        if (errorText) errorMsg = errorText;
      }
      throw new Error(errorMsg);
    }

    return await res.json();
  },

  /**
   * Poll status of transcription job
   */
  async pollStatus(jobId: string, originalFileName: string = "audio"): Promise<TranscriptionResult> {
    const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

    const res = await fetch(`${API_URL}/api/status/${jobId}/`);

    if (!res.ok) {
      if (res.status === 500) {
        const data = await res.json();
        return {
          id: jobId,
          status: "error",
          originalFile: originalFileName,
          error: data.error || "Processing failed",
        };
      }
      throw new Error("Failed to fetch status");
    }

    const data = await res.json();

    // Normalize backend status to frontend status
    // Backend uses "failed", frontend uses "error" to keep one failure path
    // Backend uses "queued" before processing starts, normalize to "processing"
    let frontendStatus: TranscriptionResult["status"] = data.status;
    if (data.status === "failed") {
      frontendStatus = "error";
    } else if (data.status === "queued") {
      frontendStatus = "processing";
    }

    // Transform Django response to our interface
    const result: TranscriptionResult = {
      id: jobId,
      status: frontendStatus,
      originalFile: originalFileName,
      stems: {},
      error: data.error,
      instrumentStatus: data.instrument_status,
      zipUrl: `${API_URL}/api/download/${jobId}/${jobId}.zip`,
    };

    if (data.summary?.transcriptions) {
      Object.entries(data.summary.transcriptions).forEach(([stemName, info]: [string, unknown]) => {
        const stemInfo = info as { has_midi?: boolean; has_xml?: boolean; has_pdf?: boolean };
        const stemFiles: StemFiles = {};

        // Construct URLs for available files
        // Endpoint: /api/download/<job_id>/<filename> (No trailing slash)
        // Note: Audio files are named "{stem}.wav" in the job directory
        // Full score has no dedicated audio file — the mix is in the AudioPlayer
        if (stemName !== "full_score") {
          stemFiles.audio = `${API_URL}/api/download/${jobId}/${stemName}.wav`;
        }

        if (stemInfo.has_midi) {
          stemFiles.midi = `${API_URL}/api/download/${jobId}/${stemName}.mid`;
        }
        if (stemInfo.has_xml) {
          stemFiles.musicxml = `${API_URL}/api/download/${jobId}/${stemName}.musicxml`;
        }
        if (stemInfo.has_pdf) {
          // Add ?disposition=inline for PDF viewing
          stemFiles.pdf = `${API_URL}/api/download/${jobId}/${stemName}.pdf?disposition=inline`;
        }

        if (result.stems) {
          result.stems[stemName] = stemFiles;
        }
      });
    }

    // Set convenience URLs from first available stem (prefer vocals > bass > drums)
    if (result.stems) {
      const primaryStem = result.stems.vocals || result.stems.bass || result.stems.drums
        || Object.values(result.stems).find((_, i) =>
          Object.keys(result.stems!)[i] !== "full_score"
        );
      if (primaryStem) {
        result.pdfUrl = primaryStem.pdf;
        result.midiUrl = primaryStem.midi;
        result.musicXmlUrl = primaryStem.musicxml;
      }
    }

    return result;
  },

  /**
   * Helper to trigger file download
   */
  async downloadFile(url: string, filename: string) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error("Download failed");
      const blob = await response.blob();
      const link = document.createElement("a");
      link.href = window.URL.createObjectURL(blob);
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.URL.revokeObjectURL(link.href);
    } catch (error) {
      console.error("Download failed:", error);
      throw error;
    }
  },

  /**
   * Download all files for a stem
   */
  async downloadStem(stem: StemFiles, stemName: string) {
    if (stem.midi) await this.downloadFile(stem.midi, `${stemName}.mid`);
    if (stem.musicxml) await this.downloadFile(stem.musicxml, `${stemName}.musicxml`);
    if (stem.pdf) await this.downloadFile(stem.pdf, `${stemName}.pdf`);
  },
};