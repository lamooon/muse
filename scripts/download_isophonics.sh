#!/bin/bash
# Download Isophonics Beatles chord annotations and organize for this repo.
#
# Usage:
#   bash scripts/download_isophonics.sh
#
# Result:
#   data/annotations/  ← one subfolder per album, containing .lab files
#
# You still need to supply your own Beatles audio files in data/audio/.
# The prepare.py script uses fuzzy matching, so your audio filenames
# don't need to match the annotation filenames exactly.

set -e

DEST="data/annotations"
TARBALL="beatles_annotations.tar.gz"
URL="http://isophonics.net/files/annotations/The%20Beatles%20Annotations.tar.gz"

echo "Downloading Isophonics Beatles annotations..."
curl -L -o "$TARBALL" "$URL"

echo "Extracting..."
tar xzf "$TARBALL"

echo "Organizing chord annotations into $DEST ..."
mkdir -p "$DEST"

# The tarball extracts to: chordlab/The Beatles/<album>/*.lab
# We copy only the chord .lab files, flattening one level
SRC_DIR="chordlab/The Beatles"

if [ ! -d "$SRC_DIR" ]; then
    echo "ERROR: Expected directory '$SRC_DIR' not found after extraction."
    echo "Check the tarball contents: tar tzf $TARBALL | head -20"
    exit 1
fi

cp -r "$SRC_DIR"/* "$DEST"/

# Cleanup — remove all extracted annotation types and tarball
rm -rf chordlab all beat keylab seglab "$TARBALL"

# Report
N_ALBUMS=$(find "$DEST" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
N_FILES=$(find "$DEST" -name '*.lab' | wc -l | tr -d ' ')
echo ""
echo "Done."
echo "  Albums:      $N_ALBUMS"
echo "  .lab files:  $N_FILES"
echo "  Location:    $DEST"
echo ""
echo "Next step: place your Beatles audio files under data/audio/, then run:"
echo "  python -m src.data.prepare --audio_dir data/audio --ann_dir data/annotations --output data/manifest.csv"
