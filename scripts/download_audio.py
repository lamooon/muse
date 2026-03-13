#!/usr/bin/env python3
"""
Download Beatles audio from YouTube via yt-dlp.

Usage:
    # Download a single album playlist
    python scripts/download_audio.py \
        --url "https://www.youtube.com/playlist?list=PLxxxxxx" \
        --album "The Beatles - Abbey Road"

    # Download individual songs (comma-separated URLs)
    python scripts/download_audio.py \
        --url "https://youtu.be/abc,https://youtu.be/def" \
        --album "The Beatles - A Hard Day's Night"

    # List downloaded audio
    python scripts/download_audio.py --list

Audio is saved as WAV to data/audio/{album_name}/.
yt-dlp must be installed: pip install yt-dlp
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def download_album(url: str, album: str, output_dir: str) -> None:
    """Download audio from a YouTube URL into output_dir/album/."""
    album_dir = os.path.join(output_dir, album)
    os.makedirs(album_dir, exist_ok=True)

    # Split comma-separated URLs
    urls = [u.strip() for u in url.split(',') if u.strip()]

    for u in urls:
        cmd = [
            'yt-dlp',
            '-x',                          # extract audio only
            '--audio-format', 'wav',       # convert to WAV
            '--audio-quality', '0',        # best quality
            '-o', os.path.join(album_dir, '%(title)s.%(ext)s'),
            '--no-playlist' if 'list=' not in u else '--yes-playlist',
            u,
        ]
        print(f"Downloading: {u}")
        print(f"  → {album_dir}/")
        subprocess.run(cmd, check=True)

    # Report what we got
    wav_files = [f for f in os.listdir(album_dir) if f.endswith('.wav')]
    print(f"\nDownloaded {len(wav_files)} files to {album_dir}/")
    for f in sorted(wav_files):
        print(f"  {f}")


def list_audio(output_dir: str) -> None:
    """List all downloaded audio files."""
    if not os.path.exists(output_dir):
        print(f"No audio directory found at {output_dir}")
        return

    total = 0
    for album in sorted(os.listdir(output_dir)):
        album_dir = os.path.join(output_dir, album)
        if not os.path.isdir(album_dir):
            continue
        wav_files = [f for f in os.listdir(album_dir) if f.endswith('.wav')]
        if wav_files:
            print(f"\n{album}/ ({len(wav_files)} files)")
            for f in sorted(wav_files):
                print(f"  {f}")
            total += len(wav_files)

    print(f"\nTotal: {total} audio files")


def main():
    parser = argparse.ArgumentParser(description='Download Beatles audio via yt-dlp.')
    parser.add_argument('--url', help='YouTube URL (playlist or video). Comma-separate multiple URLs.')
    parser.add_argument('--album', help='Album name (used as subfolder name).')
    parser.add_argument('--output_dir', default='data/audio', help='Root audio directory.')
    parser.add_argument('--list', action='store_true', help='List downloaded audio and exit.')
    args = parser.parse_args()

    if args.list:
        list_audio(args.output_dir)
        return

    if not args.url or not args.album:
        parser.error('--url and --album are required (unless using --list)')

    # Check yt-dlp is installed
    try:
        subprocess.run(['yt-dlp', '--version'], capture_output=True, check=True)
    except FileNotFoundError:
        print("Error: yt-dlp not found. Install it with: pip install yt-dlp", file=sys.stderr)
        sys.exit(1)

    download_album(args.url, args.album, args.output_dir)


if __name__ == '__main__':
    main()
