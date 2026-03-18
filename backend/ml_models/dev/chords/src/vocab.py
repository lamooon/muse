"""
Chord vocabulary and label conversion utilities.

Supported vocabularies:
  majmin  - N + 12 major + 12 minor = 25 classes
             Standard MIR benchmark vocabulary (used in MIREX, most papers)
  majmin7 - N + 12 major + 12 minor + 12 dom7 = 37 classes
             Adds dominant 7th chords (common in pop/jazz)

Class index layout (majmin example):
  0       → N (no chord / silence)
  1–12    → C:maj, C#:maj, D:maj, D#:maj, E:maj, F:maj,
              F#:maj, G:maj, G#:maj, A:maj, A#:maj, B:maj
  13–24   → C:min, C#:min, D:min, D#:min, E:min, F:min,
              F#:min, G:min, G#:min, A:min, A#:min, B:min
  (majmin7 extends with 25–36 for dom7)

Annotation quality normalization:
  Qualities not in the vocabulary are folded into the closest class or N.
  Example: maj7 → maj, min7 → min, dim → N, aug → N
"""

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Enharmonic equivalents → canonical sharp form
ENHARMONIC = {
    'Db': 'C#', 'Eb': 'D#', 'Fb': 'E', 'Gb': 'F#',
    'Ab': 'G#', 'Bb': 'A#', 'Cb': 'B', 'E#': 'F', 'B#': 'C',
}

# Map annotation quality strings to internal quality tokens.
# Qualities missing from this map are treated as 'N' (unknown → no chord).
_QUALITY_TO_MAJMIN = {
    # major variants → maj
    'maj': 'maj', 'M': 'maj', '': 'maj',
    'maj7': 'maj', 'M7': 'maj', 'maj6': 'maj',
    '6': 'maj', 'add9': 'maj', '2': 'maj',
    'sus2': 'maj', 'sus4': 'maj', '5': 'maj',
    # 7th mapped to maj in 25-class vocab
    '7': 'maj', 'dom7': 'maj',
    # minor variants → min
    'min': 'min', 'm': 'min',
    'min7': 'min', 'm7': 'min', 'min6': 'min',
    'minmaj7': 'min', 'min9': 'min',
    # ignored / collapsed to N
    'dim': 'N', 'dim7': 'N', 'hdim7': 'N',
    'aug': 'N', 'aug7': 'N',
}

_QUALITY_TO_MAJMIN7 = {
    **_QUALITY_TO_MAJMIN,
    # override: dominant 7th gets its own class
    # Must map to '7' (not 'dom7') to match idx2chord keys like 'C:7'
    '7': '7',
    'dom7': '7',
}


class Vocabulary:
    """Bidirectional mapping between chord strings and integer class indices."""

    def __init__(self, vocab_type: str = 'majmin7'):
        if vocab_type not in ('majmin', 'majmin7'):
            raise ValueError(f"Unknown vocab_type '{vocab_type}'. Choose 'majmin' or 'majmin7'.")

        self.vocab_type = vocab_type
        self._quality_map = _QUALITY_TO_MAJMIN7 if vocab_type == 'majmin7' else _QUALITY_TO_MAJMIN

        # Build index → chord string
        self.idx2chord = ['N']
        for note in NOTE_NAMES:
            self.idx2chord.append(f'{note}:maj')
        for note in NOTE_NAMES:
            self.idx2chord.append(f'{note}:min')
        if vocab_type == 'majmin7':
            for note in NOTE_NAMES:
                self.idx2chord.append(f'{note}:7')

        # Build chord string → index
        self.chord2idx = {c: i for i, c in enumerate(self.idx2chord)}
        self.n_classes = len(self.idx2chord)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _canonical_note(self, note: str) -> str | None:
        """Normalize a note name to the canonical sharp form, e.g. 'Db' → 'C#'."""
        note = ENHARMONIC.get(note, note)
        if note not in NOTE_NAMES:
            return None
        return note

    def _parse_chord_string(self, chord_str: str) -> tuple[str | None, str]:
        """
        Parse a chord string into (root, quality).

        Handles formats:
          'C', 'C:maj', 'C:min', 'C:7', 'Cm', 'C7', 'Am7', 'N', 'X'
        """
        chord_str = chord_str.strip()

        if chord_str in ('N', 'X', 'n', 'x', 'None', 'none', ''):
            return None, 'N'

        # Split on ':' — standard MIREX/Isophonics format
        if ':' in chord_str:
            parts = chord_str.split(':', 1)
            root_str = parts[0]
            quality = parts[1]
            # Strip /bass notation (e.g. C:maj/5 → ignore bass)
            quality = quality.split('/')[0]
        else:
            # Try to extract root from beginning (1 or 2 chars)
            if len(chord_str) >= 2 and chord_str[1] in ('#', 'b'):
                root_str = chord_str[:2]
                quality = chord_str[2:]
            else:
                root_str = chord_str[:1]
                quality = chord_str[1:]
            # Common suffix shorthands: 'm' → 'min', 'm7' → 'min7'
            # But do NOT touch 'min' (already full) or 'maj' variants
            if quality == 'm':
                quality = 'min'
            elif quality.startswith('m') and not quality.startswith('min') and not quality.startswith('maj'):
                quality = 'min' + quality[1:]
            quality = quality.rstrip('/')

        root = self._canonical_note(root_str)
        return root, quality

    def chord_to_idx(self, chord_str: str) -> int:
        """Convert a chord annotation string to a class index."""
        root, quality = self._parse_chord_string(chord_str)

        if root is None:
            return 0  # N

        mapped_quality = self._quality_map.get(quality, 'N')

        if mapped_quality == 'N':
            return 0

        canonical = f'{root}:{mapped_quality}'
        return self.chord2idx.get(canonical, 0)

    def idx_to_chord(self, idx: int) -> str:
        """Convert a class index to a chord string."""
        if idx < 0 or idx >= self.n_classes:
            return 'N'
        return self.idx2chord[idx]

    def __len__(self) -> int:
        return self.n_classes

    def __repr__(self) -> str:
        return f'Vocabulary(type={self.vocab_type}, n_classes={self.n_classes})'
