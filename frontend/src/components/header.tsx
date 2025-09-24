import { Music } from "lucide-react"

export function Header() {
  return (
    <header className="border-b border-border bg-card/50 backdrop-blur-sm">
      <div className="container mx-auto px-4 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-primary rounded-lg flex items-center justify-center">
              <Music className="w-6 h-6 text-primary-foreground" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-foreground">MusicScribe</h1>
              <p className="text-sm text-muted-foreground">AI Music Transcription</p>
            </div>
          </div>

          <nav className="hidden md:flex items-center gap-6">
            <button className="text-sm text-muted-foreground hover:text-foreground transition-colors">
              Transcribe
            </button>
            <button className="text-sm text-muted-foreground hover:text-foreground transition-colors">Library</button>
            <button className="text-sm text-muted-foreground hover:text-foreground transition-colors">Settings</button>
          </nav>
        </div>
      </div>
    </header>
  )
}
