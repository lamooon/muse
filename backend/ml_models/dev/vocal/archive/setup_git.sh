#!/bin/bash
set -e

cd /Users/leehamin/Downloads/vocal

echo "[$(date)] Waiting for DALI download (PID 10603) to finish..."
while kill -0 10603 2>/dev/null; do
    sleep 60
done
echo "[$(date)] Download process finished."

echo "[$(date)] Initializing git repo..."
git init
git add -A
git status

echo "[$(date)] Creating initial commit..."
git commit -m "Initial commit: vocal melody transcription system

ROSVOT-style architecture (MERT encoder + U-Net + Conformer bottleneck)
for monophonic vocal melody transcription.

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"

echo "[$(date)] Creating private GitHub repo and pushing..."
gh repo create vocal --private --source=. --push

echo "[$(date)] Done! Repo pushed to GitHub."
