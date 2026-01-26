# Muse

**Muse** is a music transcription application featuring a Next.js frontend and a Django backend for AI-powered music analysis and score generation.

## Project Structure

- `backend/`: Django-based API for source separation, transcription, and MIDI generation.
- `frontend/`: Next.js application for interactive score viewing and playback.
- `onsets-and-frames/`: Submodule for music transcription (based on Hawthorne et al.'s implementation).

---

## Getting Started

### Backend Setup

1. **Python Environment**: Ensure you have Python 3.10+ installed.
2. **Install Dependencies**:
   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate  # MacOS/Linux
   # .venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```
3. **External Dependencies**: You may need to install `fluidsynth`, `fluid-soundfont-gm`, and `lilypond` for synthesis and score rendering.
   - MacOS: `brew install fluidsynth lilypond`
4. **Run Server**:
   ```bash
   python manage.py runserver
   ```

### Frontend Setup

1. **Install Node.js**: Ensure you have Node.js 18+ installed.
2. **Install Dependencies**:
   ```bash
   cd frontend
   npm install
   ```
3. **Run Development Server**:
   ```bash
   npm run dev
   ```
   The application will be available at `http://localhost:3000`.

---

## Credits

- Based on [onsets-and-frames](https://github.com/jongwook/onsets-and-frames.git) implementation.