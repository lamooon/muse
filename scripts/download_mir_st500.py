"""
Download MIR-ST500 audio from YouTube links using yt-dlp.
Reads MIR-ST500_link.json and downloads audio for tracks
that don't already have local audio files.
"""

import os
import json
import subprocess
import sys
from pathlib import Path


def download_mir_st500_audio(
    link_json: str,
    output_dir: str,
    already_have_dir: str = None,
    max_tracks: int = None,
    format: str = "wav"
):
    """Download MIR-ST500 audio from YouTube links."""
    with open(link_json) as f:
        links = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Find which tracks we already have
    existing = set()
    if already_have_dir and os.path.isdir(already_have_dir):
        for d in os.listdir(already_have_dir):
            if os.path.isdir(os.path.join(already_have_dir, d)):
                existing.add(d)
    
    # Also check output dir for already-downloaded files
    for f in os.listdir(output_dir):
        stem = Path(f).stem
        if stem.startswith("mir_st500_"):
            song_id = stem.replace("mir_st500_", "")
            existing.add(song_id)
    
    to_download = {k: v for k, v in links.items() if k not in existing}
    
    if max_tracks:
        to_download = dict(list(to_download.items())[:max_tracks])
    
    print(f"Total links: {len(links)}")
    print(f"Already have: {len(existing)}")
    print(f"To download: {len(to_download)}")
    
    success = 0
    failed = 0
    errors = []
    
    for i, (song_id, url) in enumerate(to_download.items()):
        output_path = os.path.join(output_dir, f"mir_st500_{song_id}.%(ext)s")
        
        try:
            cmd = [
                sys.executable, "-m", "yt_dlp",
                "--extract-audio",
                "--audio-format", format,
                "--audio-quality", "0",
                "--output", output_path,
                "--no-playlist",
                "--quiet",
                "--no-warnings",
                url
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            
            if result.returncode == 0:
                success += 1
            else:
                failed += 1
                errors.append((song_id, url, result.stderr[:100]))
        except subprocess.TimeoutExpired:
            failed += 1
            errors.append((song_id, url, "Timeout"))
        except Exception as e:
            failed += 1
            errors.append((song_id, url, str(e)[:100]))
        
        if (i + 1) % 25 == 0:
            print(f"  Progress: {i+1}/{len(to_download)} "
                  f"(success: {success}, failed: {failed})")
    
    print(f"\nDownload complete: {success} success, {failed} failed")
    
    if errors:
        error_log = os.path.join(output_dir, "download_errors.json")
        with open(error_log, 'w') as f:
            json.dump([{"id": e[0], "url": e[1], "error": e[2]} for e in errors], f, indent=2)
        print(f"Error log: {error_log}")
    
    return success, failed


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download MIR-ST500 audio")
    parser.add_argument("--link-json", 
                        default="/Users/leehamin/Downloads/vocal/MIR-ST500/MIR repo/MIR-ST500_20210206/MIR-ST500_link.json")
    parser.add_argument("--output-dir",
                        default="/Users/leehamin/Downloads/vocal/data/raw/mir_st500_audio")
    parser.add_argument("--existing-dir",
                        default="/Users/leehamin/Downloads/vocal/MIR-ST500")
    parser.add_argument("--max-tracks", type=int, default=None)
    parser.add_argument("--format", default="wav")
    
    args = parser.parse_args()
    download_mir_st500_audio(
        args.link_json, args.output_dir,
        args.existing_dir, args.max_tracks, args.format
    )
