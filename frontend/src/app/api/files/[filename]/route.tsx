import { type NextRequest, NextResponse } from "next/server"

export async function GET(request: NextRequest, { params }: { params: { filename: string } }) {
  try {
    const { filename } = params

    // Mock file serving - in production, this would serve actual generated files
    if (filename.endsWith(".pdf")) {
      // Return a mock PDF response
      return new NextResponse("Mock PDF content", {
        headers: {
          "Content-Type": "application/pdf",
          "Content-Disposition": `attachment; filename="${filename}"`,
        },
      })
    }

    if (filename.endsWith(".mid")) {
      // Return a mock MIDI response
      return new NextResponse("Mock MIDI content", {
        headers: {
          "Content-Type": "audio/midi",
          "Content-Disposition": `attachment; filename="${filename}"`,
        },
      })
    }

    if (filename.endsWith(".musicxml")) {
      // Return a mock MusicXML response
      const mockMusicXML = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work>
    <work-title>Transcribed Music</work-title>
  </work>
  <identification>
    <creator type="software">MusicScribe AI</creator>
  </identification>
  <part-list>
    <score-part id="P1">
      <part-name>Piano</part-name>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key>
          <fifths>0</fifths>
        </key>
        <time>
          <beats>4</beats>
          <beat-type>4</beat-type>
        </time>
      </attributes>
      <note>
        <pitch>
          <step>C</step>
          <octave>4</octave>
        </pitch>
        <duration>4</duration>
        <type>quarter</type>
      </note>
    </measure>
  </part>
</score-partwise>`

      return new NextResponse(mockMusicXML, {
        headers: {
          "Content-Type": "application/xml",
          "Content-Disposition": `attachment; filename="${filename}"`,
        },
      })
    }

    return NextResponse.json({ error: "File not found" }, { status: 404 })
  } catch (error) {
    console.error("File serving error:", error)
    return NextResponse.json({ error: "Failed to serve file" }, { status: 500 })
  }
}
