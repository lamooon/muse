import { type NextRequest, NextResponse } from "next/server"

export async function GET(request: NextRequest, { params }: { params: { id: string } }) {
  try {
    const { id } = params

    // Mock status check - in production, this would query your transcription service
    const mockStatus = {
      id,
      status: "completed", // could be: "pending", "processing", "completed", "error"
      progress: 100,
      message: "Transcription completed successfully",
      estimatedTimeRemaining: 0,
    }

    return NextResponse.json(mockStatus)
  } catch (error) {
    console.error("Status check error:", error)
    return NextResponse.json({ error: "Failed to check transcription status" }, { status: 500 })
  }
}
