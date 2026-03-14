#!/usr/bin/env python3
"""
Batch download Beatles album audio via yt-dlp search.

Matches the Isophonics annotation album structure so audio and annotations
can be paired automatically by prepare_dataset.py.

Usage:
    # Download all 13 albums
    python scripts/download_beatles.py

    # Download specific album(s)
    python scripts/download_beatles.py --albums "Abbey Road" "Let It Be"

    # Dry run — show what would be downloaded
    python scripts/download_beatles.py --dry-run

Requirements:
    pip install yt-dlp
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

# Map annotation folder names → (search query, track count)
# Track counts help verify completeness
ALBUMS = {
    "01_-_Please_Please_Me": ("The Beatles Please Please Me full album", 14),
    "02_-_With_the_Beatles": ("The Beatles With the Beatles full album", 14),
    "03_-_A_Hard_Day's_Night": ("The Beatles A Hard Day's Night full album", 13),
    "04_-_Beatles_for_Sale": ("The Beatles Beatles for Sale full album", 14),
    "05_-_Help!": ("The Beatles Help! full album", 14),
    "06_-_Rubber_Soul": ("The Beatles Rubber Soul full album", 14),
    "07_-_Revolver": ("The Beatles Revolver full album", 14),
    "08_-_Sgt._Pepper's_Lonely_Hearts_Club_Band": ("The Beatles Sgt. Pepper's Lonely Hearts Club Band full album", 13),
    "09_-_Magical_Mystery_Tour": ("The Beatles Magical Mystery Tour full album", 11),
    "10CD1_-_The_Beatles": ("The Beatles White Album disc 1 full album", 17),
    "10CD2_-_The_Beatles": ("The Beatles White Album disc 2 full album", 13),
    "11_-_Abbey_Road": ("The Beatles Abbey Road full album", 17),
    "12_-_Let_It_Be": ("The Beatles Let It Be full album", 12),
}


def get_annotation_tracks(ann_dir: str, album: str) -> list[str]:
    """Get track names from annotation .lab files for an album."""
    album_dir = os.path.join(ann_dir, album)
    if not os.path.isdir(album_dir):
        return []
    tracks = []
    for f in sorted(os.listdir(album_dir)):
        if f.endswith('.lab'):
            stem = os.path.splitext(f)[0]
            # Extract human-readable name: "01_-_I_Saw_Her_Standing_There" → "I Saw Her Standing There"
            parts = stem.split('_-_', 1)
            if len(parts) == 2:
                name = parts[1].replace('_', ' ')
            else:
                name = stem.replace('_', ' ')
            tracks.append((stem, name))
    return tracks


def download_track(search_query: str, output_path: str) -> bool:
    """Download a single track via yt-dlp search."""
    cmd = [
        'yt-dlp',
        '-x',                          # extract audio only
        '--audio-format', 'wav',       # convert to WAV
        '--audio-quality', '0',        # best quality
        '-o', output_path,
        '--no-playlist',
        '--default-search', 'ytsearch1',  # search YouTube, take first result
        search_query,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def download_album(album: str, ann_dir: str, audio_dir: str, dry_run: bool = False) -> tuple[int, int]:
    """Download all tracks for one album. Returns (success, skip) counts."""
    tracks = get_annotation_tracks(ann_dir, album)
    if not tracks:
        print(f"  No annotations found for {album}")
        return 0, 0

    album_dir = os.path.join(audio_dir, album)
    os.makedirs(album_dir, exist_ok=True)

    success, skipped = 0, 0
    for stem, name in tracks:
        wav_path = os.path.join(album_dir, stem + '.wav')

        # Skip if already downloaded
        if os.path.exists(wav_path):
            print(f"  [SKIP] {name} (already exists)")
            skipped += 1
            continue

        search = f"The Beatles {name} audio"

        if dry_run:
            print(f"  [DRY] Would search: {search}")
            success += 1
            continue

        print(f"  Downloading: {name}...")
        ok = download_track(search, wav_path)
        if ok:
            print(f"    → {wav_path}")
            success += 1
        else:
            print(f"    [FAIL] Could not download: {name}")
            skipped += 1

    return success, skipped


def main():
    parser = argparse.ArgumentParser(description='Batch download Beatles audio.')
    parser.add_argument('--albums', nargs='*', default=None,
                        help='Album name substrings to download (default: all).')
    parser.add_argument('--ann_dir', default='data/annotations_hf/annotations',
                        help='Path to Isophonics annotations.')
    parser.add_argument('--audio_dir', default='data/audio',
                        help='Output audio directory.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be downloaded without downloading.')
    args = parser.parse_args()

    # Check yt-dlp
    try:
        subprocess.run(['yt-dlp', '--version'], capture_output=True, check=True)
    except FileNotFoundError:
        print("Error: yt-dlp not found. Install with: pip install yt-dlp", file=sys.stderr)
        sys.exit(1)

    # Filter albums if specified
    albums_to_download = list(ALBUMS.keys())
    if args.albums:
        albums_to_download = [
            a for a in albums_to_download
            if any(sub.lower() in a.lower() for sub in args.albums)
        ]

    print(f"Downloading {len(albums_to_download)} albums to {args.audio_dir}/")
    if args.dry_run:
        print("(DRY RUN — no actual downloads)\n")

    total_success, total_skip = 0, 0
    for album in albums_to_download:
        search_query, expected_tracks = ALBUMS[album]
        print(f"\n{'='*60}")
        print(f"Album: {album} (expect ~{expected_tracks} tracks)")
        print(f"{'='*60}")

        s, sk = download_album(album, args.ann_dir, args.audio_dir, dry_run=args.dry_run)
        total_success += s
        total_skip += sk

    print(f"\n{'='*60}")
    print(f"Done: {total_success} downloaded, {total_skip} skipped")
    print(f"Audio: {args.audio_dir}/")


if __name__ == '__main__':
    main()
