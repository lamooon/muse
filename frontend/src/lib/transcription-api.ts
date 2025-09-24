export interface TranscriptionResult {
  id: string
  status: "pending" | "processing" | "completed" | "error"
  originalFile: string
  duration?: number
  midiUrl?: string
  musicXmlUrl?: string
  pdfUrl?: string
  metadata?: {
    tempo?: number
    timeSignature?: string
    key?: string
    instruments?: string[]
  }
  error?: string
}

const DJANGO_API =
  process.env.NEXT_PUBLIC_DJANGO_API_URL || "http://localhost:8000"

export class TranscriptionAPI {
  /**
   * Upload audio file to Django `/upload/`
   */
  static async upload(file: File): Promise<{ job_id: string }> {
    const formData = new FormData()
    formData.append("file", file)

    const res = await fetch(`${DJANGO_API}/upload/`, {
      method: "POST",
      body: formData,
    })

    if (!res.ok) {
      let msg = "Upload failed"
      try {
        const err = await res.json()
        msg = err.error || msg
      } catch (_) {}
      throw new Error(msg)
    }

    return res.json()
  }

  /**
   * Poll Django `/status/{job_id}/`
   * Converts Django response → TranscriptionResult
   */
  static async pollStatus(jobId: string): Promise<TranscriptionResult> {
    const res = await fetch(`${DJANGO_API}/status/${jobId}/`)
    if (!res.ok) throw new Error("Failed to fetch status")

    const data = await res.json()

    if (data.status !== "done") {
      return {
        id: jobId,
        status: "pending",
        originalFile: jobId,
      }
    }

    // Use the first available stem for now
    const stems = data.stems || {}
    const firstStem = Object.values(stems)[0] as any

    return {
      id: jobId,
      status: "completed",
      originalFile: jobId,
      midiUrl: firstStem?.midi,
      musicXmlUrl: firstStem?.musicxml,
      pdfUrl: firstStem?.pdf,
    }
  }

  /**
   * Download helper
   */
  static async downloadFile(url: string, filename: string): Promise<void> {
    const res = await fetch(url)
    if (!res.ok) throw new Error("Failed to download file")

    const blob = await res.blob()
    const downloadUrl = window.URL.createObjectURL(blob)

    const a = document.createElement("a")
    a.href = downloadUrl
    a.download = filename
    document.body.appendChild(a)
    a.click()
    a.remove()
    window.URL.revokeObjectURL(downloadUrl)
  }
}