#!/usr/bin/env python3
"""
slakh_bass_extract_upload.py — Extract bass stems from Slakh tar.gz and upload to HF.

Two-pass strategy (reads 97GB tar twice, ~16 min total I/O):
  Pass 1: Stream metadata.yaml only → build {(split,track): stem_id} map in memory.
  Pass 2: Stream tar again → for each matching bass FLAC/MIDI, extract to tmp,
          upload to HF, delete immediately. Disk usage: ~1 track at a time.

CPU+GPU simultaneous mode:
  Training script uses local_files_only=True → skips files not yet cached.
  This script fills the HF cache while training runs on already-available data.

Usage:
    python slakh_bass_extract_upload.py             # all splits
    python slakh_bass_extract_upload.py --dry_run
    python slakh_bass_extract_upload.py --splits train validation test
"""

from __future__ import annotations
import os, sys, tarfile, yaml, json, argparse, logging, shutil, tempfile
from typing import Optional
from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
TAR_PATH     = "/Users/leehamin/Downloads/slakh2100_flac_redux.tar.gz"
HF_REPO      = "lamooon/u3571824-fyp-backup"
HF_PREFIX    = "bass_dataset_v4/slakh_bass"
LOG_FILE     = os.path.join(os.path.dirname(__file__), "slakh_uploaded.log")
MANIFEST_OUT = os.path.join(os.path.dirname(__file__), "slakh_bass_manifest_local.json")

BASS_CLASSES  = {"bass"}
BASS_PROGRAMS = set(range(32, 40))

# ── Resume log ────────────────────────────────────────────────────────────────
def load_uploaded() -> set:
    if not os.path.exists(LOG_FILE):
        return set()
    with open(LOG_FILE) as f:
        return set(l.strip() for l in f if l.strip())

def mark_uploaded(hf_path: str, fh):
    fh.write(hf_path + "\n")
    fh.flush()

# ── Bass stem detection ───────────────────────────────────────────────────────
def find_bass_stem(meta: dict) -> str | None:
    for sid, info in meta.get("stems", {}).items():
        cls  = info.get("inst_class", "").lower()
        prog = info.get("program_num", -1)
        if cls in BASS_CLASSES or (isinstance(prog, int) and prog in BASS_PROGRAMS):
            return sid
    return None

def parse_path(name: str):
    """Parse tar member name → (split, track, kind, filename) or None."""
    # e.g. slakh2100_flac_redux/train/Track00001/metadata.yaml
    #      slakh2100_flac_redux/train/Track00001/stems/S01.flac
    #      slakh2100_flac_redux/train/Track00001/MIDI/S01.mid
    parts = name.split("/")
    if len(parts) < 4 or parts[0] != "slakh2100_flac_redux":
        return None
    split, track = parts[1], parts[2]
    if not track.startswith("Track"):
        return None
    if len(parts) == 4 and parts[3] == "metadata.yaml":
        return split, track, "meta", "metadata.yaml"
    if len(parts) == 5 and parts[3] == "stems" and parts[4].endswith(".flac"):
        return split, track, "flac", parts[4]
    if len(parts) == 5 and parts[3] == "MIDI" and parts[4].endswith(".mid"):
        return split, track, "mid", parts[4]
    return None

# ── Pass 1: build stem map ────────────────────────────────────────────────────
def build_stem_map(splits: set) -> dict:
    """
    Stream tar, read all metadata.yaml → return {(split,track): stem_id}.
    Tracks without bass stem are excluded.
    """
    log.info("=== Pass 1: building bass stem map from metadata.yaml ===")
    stem_map = {}
    n_total = n_bass = 0

    with tarfile.open(TAR_PATH, "r:gz") as tar:
        for member in tar:
            parsed = parse_path(member.name)
            if parsed is None:
                continue
            split, track, kind, _ = parsed
            if split not in splits or kind != "meta":
                continue

            n_total += 1
            f = tar.extractfile(member)
            if not f:
                continue
            try:
                meta = yaml.safe_load(f.read())
                sid  = find_bass_stem(meta)
            except Exception:
                sid = None

            if sid:
                stem_map[(split, track)] = sid
                n_bass += 1

            if n_total % 100 == 0:
                log.info(f"  Scanned {n_total} tracks, {n_bass} have bass...")

    log.info(f"Pass 1 done: {n_bass}/{n_total} tracks have bass stems")
    return stem_map

# ── Pass 2: extract + upload ──────────────────────────────────────────────────
def extract_and_upload(stem_map: dict, splits: set, done: set, dry_run: bool):
    """
    Stream tar again. For each matching bass FLAC/MIDI/metadata.yaml:
    extract to tmpdir, upload to HF, delete. Max ~2 files on disk at once.
    """
    log.info("=== Pass 2: extract + upload bass stems ===")
    api    = HfApi()
    tmpdir = tempfile.mkdtemp(prefix="slakh_bass_")
    manifest = []

    # Track per-track state: what we have on disk
    # {(split,track): {"flac": path, "mid": path, "meta_bytes": bytes, "uploaded": bool}}
    state: dict = {}

    def flush_track(split, track, log_fh):
        key = (split, track)
        st  = state.get(key, {})
        sid = stem_map.get(key)
        if not sid:
            return

        files_to_upload = []
        if st.get("flac") and os.path.exists(st["flac"]):
            files_to_upload.append((st["flac"], f"{HF_PREFIX}/{split}/{track}/bass.flac"))
        if st.get("mid") and os.path.exists(st["mid"]):
            files_to_upload.append((st["mid"], f"{HF_PREFIX}/{split}/{track}/bass.mid"))
        if st.get("meta") and os.path.exists(st["meta"]):
            files_to_upload.append((st["meta"], f"{HF_PREFIX}/{split}/{track}/metadata.yaml"))

        for local, hf_path in files_to_upload:
            if hf_path in done:
                os.remove(local)
                continue
            if dry_run:
                log.info(f"  [DRY] {hf_path}")
                os.remove(local)
                continue
            try:
                api.upload_file(
                    path_or_fileobj=local,
                    path_in_repo=hf_path,
                    repo_id=HF_REPO,
                    repo_type="dataset",
                )
                mark_uploaded(hf_path, log_fh)
                done.add(hf_path)
            except Exception as e:
                log.warning(f"  ERR {hf_path}: {e}")
            finally:
                if os.path.exists(local):
                    os.remove(local)

        state.pop(key, None)

    n_uploaded = n_skip = 0

    with open(LOG_FILE, "a") as log_fh, tarfile.open(TAR_PATH, "r:gz") as tar:
        for member in tar:
            parsed = parse_path(member.name)
            if parsed is None:
                continue
            split, track, kind, fname = parsed

            if split not in splits:
                continue

            key = (split, track)
            sid = stem_map.get(key)
            if sid is None:
                continue  # no bass stem in this track

            # Check if already fully uploaded
            hf_flac = f"{HF_PREFIX}/{split}/{track}/bass.flac"
            hf_mid  = f"{HF_PREFIX}/{split}/{track}/bass.mid"
            hf_meta = f"{HF_PREFIX}/{split}/{track}/metadata.yaml"

            # ── metadata.yaml ────────────────────────────────────────────────
            if kind == "meta":
                if hf_meta not in done:
                    f = tar.extractfile(member)
                    if f:
                        local = os.path.join(tmpdir, f"{split}_{track}_metadata.yaml")
                        with open(local, "wb") as out:
                            out.write(f.read())
                        state.setdefault(key, {})["meta"] = local
                        # Add to manifest
                        manifest.append({
                            "split": split, "track": track, "stem_id": sid,
                            "hf_audio": hf_flac, "hf_midi": hf_mid,
                        })
                else:
                    n_skip += 1
                    manifest.append({
                        "split": split, "track": track, "stem_id": sid,
                        "hf_audio": hf_flac, "hf_midi": hf_mid,
                    })
                flush_track(split, track, log_fh)
                continue

            # ── stems/S*.flac ────────────────────────────────────────────────
            if kind == "flac" and fname == f"{sid}.flac":
                if hf_flac not in done:
                    local = os.path.join(tmpdir, f"{split}_{track}_bass.flac")
                    f = tar.extractfile(member)
                    if f:
                        with open(local, "wb") as out:
                            shutil.copyfileobj(f, out)
                    state.setdefault(key, {})["flac"] = local
                    n_uploaded += 1
                    if n_uploaded % 50 == 0:
                        log.info(f"  Progress: {n_uploaded} bass FLACs staged/uploaded")
                else:
                    n_skip += 1
                flush_track(split, track, log_fh)
                continue

            # ── MIDI/S*.mid ──────────────────────────────────────────────────
            if kind == "mid" and fname == f"{sid}.mid":
                if hf_mid not in done:
                    f = tar.extractfile(member)
                    if f:
                        local = os.path.join(tmpdir, f"{split}_{track}_bass.mid")
                        with open(local, "wb") as out:
                            shutil.copyfileobj(f, out)
                        state.setdefault(key, {})["mid"] = local
                else:
                    n_skip += 1
                flush_track(split, track, log_fh)

    shutil.rmtree(tmpdir, ignore_errors=True)
    log.info(f"Pass 2 done: {n_uploaded} new, {n_skip} skipped")
    return manifest

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--pass1_only", action="store_true", help="Only build stem map, don't upload")
    args = ap.parse_args()

    splits = set(args.splits)

    # Pass 1
    stem_map = build_stem_map(splits)

    log.info(f"Bass tracks found: {len(stem_map)} across {splits}")
    by_split = {}
    for (sp, tr) in stem_map:
        by_split.setdefault(sp, 0)
        by_split[sp] += 1
    for sp, n in sorted(by_split.items()):
        log.info(f"  {sp}: {n} bass tracks")

    if args.pass1_only:
        log.info("--pass1_only set, stopping after Pass 1.")
        return

    # Pass 2
    done     = load_uploaded()
    log.info(f"Resume: {len(done)} files already uploaded")
    manifest = extract_and_upload(stem_map, splits, done, args.dry_run)

    # Save manifest
    with open(MANIFEST_OUT, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"Manifest: {MANIFEST_OUT} ({len(manifest)} entries)")
    log.info("All done.")

if __name__ == "__main__":
    main()
