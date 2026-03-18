#!/usr/bin/env python3
"""
upload_t7_to_hf.py — Resumable upload of T7 bass datasets to HuggingFace.

Resume state is tracked in uploaded.log (fast, no HF API listing needed).
Delete uploaded.log to force a fresh upload.

Uploads:
  1. /Volumes/T7/bass_dataset_ready/IDMT/      → bass_dataset_v4/IDMT/
  2. /Volumes/T7/bass_dataset_ready/augmented/  → bass_dataset_v4/augmented/
     + bass MIDI from slakh/ (filename number → Track{N:05d})
  3. /Volumes/T7/dataset/bass/IDMT-SMT-BASS-*/  → bass_dataset_v4/IDMT/
  4. /Volumes/T7/dataset/bass/MDB-stem-synth/   → bass_dataset_v4/MDB/
  5. /Volumes/T7/dataset/slakh_bass/            → bass_dataset_v4/slakh_bass/
     bass.flac + metadata.yaml + bass MIDI (skips mix.flac)

Usage:
    python upload_t7_to_hf.py                  # full upload
    python upload_t7_to_hf.py --dry_run        # preview only
    python upload_t7_to_hf.py --skip_slakh     # skip large slakh section
"""

import os, sys, re, yaml, argparse, time
from huggingface_hub import HfApi

HF_REPO    = "lamooon/u3571824-fyp-backup"
REPO_TYPE  = "dataset"
HF_PREFIX  = "bass_dataset_v4"
LOG_FILE   = os.path.join(os.path.dirname(__file__), "uploaded.log")

T7_ROOT_BASS = "/Volumes/T7/bass_dataset_ready"
T7_DATASET   = "/Volumes/T7/dataset"


# ── Resume log ───────────────────────────────────────────────────────────────

def load_uploaded_log():
    if not os.path.exists(LOG_FILE):
        return set()
    with open(LOG_FILE) as f:
        return set(l.strip() for l in f if l.strip())

def mark_uploaded(hf_path: str, fh):
    fh.write(hf_path + "\n")
    fh.flush()


# ── Upload helper ─────────────────────────────────────────────────────────────

def do_upload(api, local, hf_path, dry_run, done, log_fh):
    if hf_path in done:
        return "skip"
    if dry_run:
        print(f"  [DRY] {hf_path}")
        return "dry"
    try:
        api.upload_file(path_or_fileobj=local, path_in_repo=hf_path,
                        repo_id=HF_REPO, repo_type=REPO_TYPE)
        mark_uploaded(hf_path, log_fh)
        return "ok"
    except Exception as ex:
        print(f"  ERR {hf_path}: {ex}")
        return "err"


def stat(u, s, e):
    return f"{u} uploaded, {s} skipped, {e} errors"


# ── MIDI helpers ──────────────────────────────────────────────────────────────

def find_bass_stem_id(meta_path):
    try:
        with open(meta_path) as f:
            meta = yaml.safe_load(f)
        for sid, stem in meta.get("stems", {}).items():
            inst = stem.get("inst_class", "").lower()
            prog = stem.get("program_num", -1)
            if inst == "bass" or (isinstance(prog, int) and 32 <= prog <= 39):
                return sid
    except Exception:
        pass
    return None


def find_bass_midi(track_name, split=None):
    """Search slakh/[split]/track_name for the bass stem MIDI."""
    splits = [split] if split else ["train", "validation", "test"]
    for sp in splits:
        meta = os.path.join(T7_DATASET, "slakh_bass", sp, track_name, "metadata.yaml")
        sid  = find_bass_stem_id(meta)
        if sid:
            mid = os.path.join(T7_DATASET, "slakh", sp, track_name, "MIDI", f"{sid}.mid")
            if os.path.exists(mid):
                return mid
    return None


# ── Sections ──────────────────────────────────────────────────────────────────

def upload_dir(api, src_dir, hf_base, done, log_fh, dry_run, label=""):
    u = s = e = 0
    if not os.path.isdir(src_dir):
        print(f"  WARNING: not found — {src_dir}")
        return 0
    for fname in sorted(os.listdir(src_dir)):
        local = os.path.join(src_dir, fname)
        if not os.path.isfile(local):
            continue
        r = do_upload(api, local, f"{hf_base}/{fname}", dry_run, done, log_fh)
        if r in ("ok","dry"): u += 1
        elif r == "skip": s += 1
        else: e += 1
    if label:
        print(f"  {label}: {stat(u,s,e)}")
    return u + s  # count processed


def upload_idmt(api, done, log_fh, dry_run):
    print("=== IDMT ===")
    # From bass_dataset_ready/IDMT/
    upload_dir(api, f"{T7_ROOT_BASS}/IDMT/annotation",
               f"{HF_PREFIX}/IDMT/annotation", done, log_fh, dry_run, "BDR annotation")
    upload_dir(api, f"{T7_ROOT_BASS}/IDMT/audio",
               f"{HF_PREFIX}/IDMT/audio", done, log_fh, dry_run, "BDR audio")
    # From dataset/bass/IDMT-SMT-BASS-SINGLE-TRACKS/ (may overlap, skips dups)
    base = f"{T7_DATASET}/bass/IDMT-SMT-BASS-SINGLE-TRACKS"
    upload_dir(api, f"{base}/annotation",
               f"{HF_PREFIX}/IDMT/annotation", done, log_fh, dry_run, "DST annotation")
    upload_dir(api, f"{base}/audio",
               f"{HF_PREFIX}/IDMT/audio", done, log_fh, dry_run, "DST audio")


def upload_mdb(api, done, log_fh, dry_run):
    print("=== MDB-stem-synth ===")
    base = f"{T7_DATASET}/bass/MDB-stem-synth"
    upload_dir(api, f"{base}/annotation_stems",
               f"{HF_PREFIX}/MDB/annotation_stems", done, log_fh, dry_run, "annotations")
    upload_dir(api, f"{base}/audio_stems",
               f"{HF_PREFIX}/MDB/audio_stems", done, log_fh, dry_run, "audio")


def upload_augmented(api, done, log_fh, dry_run):
    print("=== FL Studio augmented ===")
    aug_dir = f"{T7_ROOT_BASS}/augmented"
    if not os.path.isdir(aug_dir):
        print(f"  WARNING: not found — {aug_dir}"); return

    au = as_ = ae = mu = ms = me = 0
    midi_cache = {}   # track_num → midi_local_path or None

    for fname in sorted(os.listdir(aug_dir)):
        local = os.path.join(aug_dir, fname)
        if not os.path.isfile(local):
            continue
        r = do_upload(api, local, f"{HF_PREFIX}/augmented/{fname}",
                      dry_run, done, log_fh)
        if r in ("ok","dry"): au += 1
        elif r == "skip": as_ += 1
        else: ae += 1

        m = re.match(r'^(\d+)\s*[-–]', fname)
        if not m:
            continue
        n = int(m.group(1))
        if n not in midi_cache:
            track = f"Track{n:05d}"
            midi_cache[n] = find_bass_midi(track)

        mid = midi_cache.get(n)
        if mid:
            track = f"Track{n:05d}"
            hf_mid = f"{HF_PREFIX}/augmented_midi/{track}_bass.mid"
            r2 = do_upload(api, mid, hf_mid, dry_run, done, log_fh)
            if r2 in ("ok","dry"): mu += 1
            elif r2 == "skip": ms += 1
            else: me += 1

    print(f"  Audio:  {stat(au, as_, ae)}")
    print(f"  MIDI:   {stat(mu, ms, me)}")


def upload_slakh_bass(api, done, log_fh, dry_run):
    print("=== slakh_bass ===")
    slakh_bass = f"{T7_DATASET}/slakh_bass"

    for split in ["train", "validation", "test"]:
        split_dir = os.path.join(slakh_bass, split)
        if not os.path.isdir(split_dir):
            print(f"  WARNING: {split_dir} not found"); continue

        tracks = sorted(os.listdir(split_dir))
        print(f"  {split}: {len(tracks)} tracks", end=" ", flush=True)
        t0 = time.time(); u = s = e = 0

        for track in tracks:
            tdir = os.path.join(split_dir, track)
            if not os.path.isdir(tdir):
                continue

            for fname in ["bass.flac", "metadata.yaml"]:
                local = os.path.join(tdir, fname)
                if not os.path.exists(local):
                    continue
                r = do_upload(api, local,
                              f"{HF_PREFIX}/slakh_bass/{split}/{track}/{fname}",
                              dry_run, done, log_fh)
                if r in ("ok","dry"): u += 1
                elif r == "skip": s += 1
                else: e += 1

            # Bass MIDI
            mid = find_bass_midi(track, split)
            if mid:
                r = do_upload(api, mid,
                              f"{HF_PREFIX}/slakh_bass/{split}/{track}/bass.mid",
                              dry_run, done, log_fh)
                if r in ("ok","dry"): u += 1
                elif r == "skip": s += 1
                else: e += 1

        print(f"— {stat(u,s,e)} ({time.time()-t0:.0f}s)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run",    action="store_true")
    ap.add_argument("--skip_idmt",  action="store_true")
    ap.add_argument("--skip_mdb",   action="store_true")
    ap.add_argument("--skip_aug",   action="store_true")
    ap.add_argument("--skip_slakh", action="store_true")
    args = ap.parse_args()

    for path in [T7_ROOT_BASS, T7_DATASET]:
        if not os.path.isdir(path):
            print(f"ERROR: T7 path not found: {path}"); sys.exit(1)

    api  = HfApi()
    done = load_uploaded_log()
    print(f"Resume state: {len(done)} files already logged as uploaded")
    print(f"Target repo:  {HF_REPO} / {HF_PREFIX}/\n")

    with open(LOG_FILE, "a") as log_fh:
        if not args.skip_idmt:
            upload_idmt(api, done, log_fh, args.dry_run)
        if not args.skip_mdb:
            upload_mdb(api, done, log_fh, args.dry_run)
        if not args.skip_aug:
            upload_augmented(api, done, log_fh, args.dry_run)
        if not args.skip_slakh:
            upload_slakh_bass(api, done, log_fh, args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
