# =============================================================================
# Program      : 01_e0_setup_and_extract.py
# Version      : 2.1
# Description  : Experiment 0 — Project Setup and MAESTRO Test-Split Extraction.
#
#                Runs on Google Colab (free tier, CPU runtime).
#
#                Step 1  Mount Google Drive.
#                Step 2  Create the HAPA project directory tree in PROJECT_DIR
#                        under /content/drive/MyDrive/paper/HAPA/.
#                Step 3  Locate dataset files on Google Drive (pre-copied
#                        via scp from server — server too slow for Colab).
#                        Exits cleanly if either file is missing.
#                Step 4  Extract maestro_test_split.tar.gz to local Colab
#                        disk (/tmp/hapa/datasets/).  Skips if already done.
#                        Skips extraction if already extracted.
#                Step 5  Parse maestro-v3.0.0.json from the extracted tree,
#                        filter to the 177 test-split recordings, and
#                        discard any recording shorter than 12 s.
#                Step 6  Randomly sample 100 non-overlapping 10-second clips
#                        (one clip per recording, seed=42).  Store start/end
#                        offsets only — no audio is decoded here.
#                Step 7  Validate that every referenced WAV and MIDI file
#                        exists locally after extraction.
#                Step 8  Save manifest JSON locally and upload to PROJECT_DIR
#                        under manifests/maestro_test_clips.json.
#                Step 9  Save run-summary JSON to PROJECT_DIR under
#                        logs/01_e0_run_summary.json.
#
# INPUT (Google Drive /content/drive/MyDrive/datasets/maestro-v3.0.0/):
#                maestro_test_split.tar.gz       (~10.2 GB, pre-copied via scp)
#                maestro-v3.0.0-midi.zip         (~56 MB,  pre-copied via scp)
#
# OUTPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/):
#                manifests/maestro_test_clips.json
#                logs/01_e0_run_summary.json
#
# GPU Required : NO
#
# Dependencies : numpy, tqdm
#
# Change Log   :
#   v1.0  2026-08-22  Initial version (used full 101 GB zip — abandoned)
#   v2.0  2026-08-22  Use pre-staged maestro_test_split.tar.gz (10.2 GB);
#   v2.1  2026-08-22  Read datasets from Google Drive (scp pre-copy) instead
#                     of direct source.
# =============================================================================

# !pip install numpy tqdm

# -- stdlib -------------------------------------------------------------------
import json
import os
import random
import sys
import shutil
import tarfile
import time
from datetime import datetime

# -- third-party --------------------------------------------------------------
import numpy as np
from tqdm import tqdm

# -----------------------------------------------------------------------------
# WALL-CLOCK START
# -----------------------------------------------------------------------------
T_START = time.time()
print(f"[{datetime.now().strftime('%H:%M:%S')}] 01_e0_setup_and_extract  v2.1  START")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/paper/HAPA/"

SEED                   = 42
N_CLIPS                = 100
CLIP_DURATION          = 10.0
MIN_RECORDING_DURATION = 12.0

EXPECTED_SHA256 = "03d555967c0e4212a19758393886feba3e64d040edb3eeaa1d4e5d348fc11ead"

LOCAL_WORKDIR  = "/tmp/hapa"
LOCAL_DATASETS = os.path.join(LOCAL_WORKDIR, "datasets")
LOCAL_MAESTRO  = os.path.join(LOCAL_DATASETS, "maestro-v3.0.0")
for d in [LOCAL_WORKDIR, LOCAL_DATASETS]:
    os.makedirs(d, exist_ok=True)

PROJECT_SUBDIRS = ["manifests", "figures", "checkpoints", "results", "audio", "logs"]

# Dataset files are pre-copied to Google Drive via scp (server too slow for Colab)
DRIVE_DATASETS_DIR = "/content/drive/MyDrive/datasets/maestro-v3.0.0"
TAR_REMOTE         = "maestro_test_split.tar.gz"
MIDI_ZIP_REMOTE    = "maestro-v3.0.0-midi.zip"
TAR_LOCAL          = os.path.join(DRIVE_DATASETS_DIR, TAR_REMOTE)
MIDI_ZIP_LOCAL     = os.path.join(DRIVE_DATASETS_DIR, MIDI_ZIP_REMOTE)

TIMEOUT_SECONDS = 120
MAX_RETRIES     = 3

# -----------------------------------------------------------------------------
# Google Drive Helper Functions
# -----------------------------------------------------------------------------

def copy_to_project(local_filepath, remote_filename, remote_subdir=None):
    """Copy a local file to PROJECT_DIR (Google Drive)."""
    if remote_subdir:
        project_filepath = os.path.join(PROJECT_DIR, remote_subdir, remote_filename)
    else:
        project_filepath = os.path.join(PROJECT_DIR, remote_filename)
    os.makedirs(os.path.dirname(project_filepath), exist_ok=True)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            shutil.copy2(local_filepath, project_filepath)
            print(f"  [PROJECT_DIR] Saved -> {project_filepath}")
            return True
        except Exception as e:
            print(f"  [PROJECT_DIR] Copy attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(5)


def copy_from_project(remote_filename, local_filepath, remote_subdir=None,
                      verbose=True, skip_if_exists=True):
    """Copy a file from PROJECT_DIR (Google Drive) to local path."""
    if remote_subdir:
        project_filepath = os.path.join(PROJECT_DIR, remote_subdir, remote_filename)
    else:
        project_filepath = os.path.join(PROJECT_DIR, remote_filename)
    
    if not os.path.isfile(project_filepath):
        print(f"  [PROJECT_DIR] File not found: {project_filepath}")
        return False
    
    if skip_if_exists and os.path.exists(local_filepath):
        remote_size = os.path.getsize(project_filepath)
        local_size = os.path.getsize(local_filepath)
        if remote_size == local_size:
            print(f"  [PROJECT_DIR] Already local ({local_size / 1e9:.2f} GB) -- skipping.")
            return True
        print(f"  [PROJECT_DIR] Size mismatch -- re-copying.")
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            os.makedirs(os.path.dirname(local_filepath), exist_ok=True)
            shutil.copy2(project_filepath, local_filepath)
            print(f"  [PROJECT_DIR] Copied -> {local_filepath}")
            return True
        except Exception as e:
            print(f"  [PROJECT_DIR] Copy attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt == MAX_RETRIES:
                return False
            time.sleep(5)
    return False


def project_makedirs(path):
    """Ensure a directory exists in PROJECT_DIR."""
    os.makedirs(os.path.join(PROJECT_DIR, path), exist_ok=True)
    print(f"  [PROJECT_DIR] Created {path}")

# -----------------------------------------------------------------------------
# JSON PARSER  (handles MAESTRO v3 columnar format)
# -----------------------------------------------------------------------------

def parse_maestro_json(path):
    """
    Return flat list of record dicts from MAESTRO v3 JSON.
    Handles the columnar format {"field": {"0": val, "1": val, ...}, ...}
    by detecting numeric string keys in the inner dicts.
    """
    with open(path, "r") as f:
        meta = json.load(f)

    if isinstance(meta, list):
        return meta

    if not isinstance(meta, dict):
        raise ValueError(f"Unexpected JSON root type: {type(meta)}")

    first_val = next(iter(meta.values()))

    if isinstance(first_val, dict):
        sample_keys = list(first_val.keys())[:5]
        is_columnar = all(k.lstrip("-").isdigit() for k in sample_keys)
        if is_columnar:
            field_names = list(meta.keys())
            row_indices = list(next(iter(meta.values())).keys())
            return [
                {field: meta[field][idx] for field in field_names}
                for idx in row_indices
            ]
        return list(meta.values())

    raise ValueError(f"Cannot parse JSON: first_val type={type(first_val)}")

# -----------------------------------------------------------------------------
# STEP 1 -- MOUNT GOOGLE DRIVE
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 1  Mounting Google Drive ...")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    print("  Drive mounted at /content/drive")
except Exception as e:
    print(f"  [WARN] Drive mount failed or not in Colab: {e}")
    print("  Continuing -- Drive is not needed for this script.")

# -----------------------------------------------------------------------------
# STEP 2 -- CREATE PROJECT DIRECTORY TREE
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 2  Creating project directories ...")

os.makedirs(PROJECT_DIR, exist_ok=True)
for subdir in PROJECT_SUBDIRS:
    project_makedirs(subdir)

print(f"[{datetime.now().strftime('%H:%M:%S')}] STEP 2  Done.")

# -----------------------------------------------------------------------------
# STEP 3 -- LOCATE DATASET FILES ON GOOGLE DRIVE
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 3  Locating dataset files on Google Drive ...")
print(f"  Drive datasets dir : {DRIVE_DATASETS_DIR}")

errors = []
for label, path in [("maestro_test_split.tar.gz", TAR_LOCAL),
                     ("maestro-v3.0.0-midi.zip",   MIDI_ZIP_LOCAL)]:
    if os.path.exists(path):
        size_gb = os.path.getsize(path) / 1e9
        print(f"  FOUND  {label}  ({size_gb:.2f} GB)  ->  {path}")
    else:
        print(f"  MISSING  {label}  ->  {path}")
        errors.append(path)

if errors:
    print(f"\n[ERROR] {len(errors)} file(s) not found on Drive.")
    print("  Expected location: /content/drive/MyDrive/datasets/maestro-v3.0.0/")
    print("  Ensure the scp transfer completed and Drive is mounted.")
    sys.exit(1)

print(f"[{datetime.now().strftime('%H:%M:%S')}] STEP 3  Both files located -- OK.")

# -----------------------------------------------------------------------------
# STEP 4 -- EXTRACT TAR
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 4  Extracting tar ...")

extracted_flag = os.path.join(LOCAL_DATASETS, ".maestro_test_extracted")

if os.path.exists(extracted_flag):
    print("  Already extracted (flag found) -- skipping.")
else:
    with tarfile.open(TAR_LOCAL, "r:gz") as tf:
        members = tf.getmembers()
        with tqdm(total=len(members), desc="  Extracting", unit="file") as pbar:
            for member in members:
                tf.extract(member, LOCAL_DATASETS, filter="data")
                pbar.update(1)
    with open(extracted_flag, "w") as f:
        f.write(datetime.now().isoformat())
    print(f"  Done -> {LOCAL_MAESTRO}")

wav_count  = sum(1 for r, d, files in os.walk(LOCAL_MAESTRO)
                 for fn in files if fn.endswith(".wav"))
midi_count = sum(1 for r, d, files in os.walk(LOCAL_MAESTRO)
                 for fn in files if fn.endswith(".midi") or fn.endswith(".mid"))
print(f"  WAV files  on disk : {wav_count}")
print(f"  MIDI files on disk : {midi_count}")

# -----------------------------------------------------------------------------
# STEP 5 -- PARSE METADATA, FILTER TEST SPLIT
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 5  Parsing MAESTRO metadata ...")

metadata_path = os.path.join(LOCAL_MAESTRO, "maestro-v3.0.0.json")
if not os.path.exists(metadata_path):
    print(f"[ERROR] Metadata not found: {metadata_path}")
    sys.exit(1)

records     = parse_maestro_json(metadata_path)
test_all    = [r for r in records
               if str(r.get("split", "")).strip() == "test"]
test_usable = [r for r in test_all
               if float(r.get("duration", 0)) >= MIN_RECORDING_DURATION]

splits_found = sorted(set(str(r.get("split", "?")) for r in records))
print(f"  Total recordings   : {len(records)}")
print(f"  Split values found : {splits_found}")
print(f"  Test-split total   : {len(test_all)}")
print(f"  Usable (>= {MIN_RECORDING_DURATION:.0f} s)    : {len(test_usable)}")

if len(test_usable) == 0:
    print("[ERROR] No usable test recordings found. Check JSON parsing.")
    sys.exit(1)

# -----------------------------------------------------------------------------
# STEP 6 -- SAMPLE 100 x 10-SECOND CLIPS
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 6  Sampling {N_CLIPS} clips (seed={SEED}) ...")

rng = random.Random(SEED)

if len(test_usable) >= N_CLIPS:
    chosen = rng.sample(test_usable, N_CLIPS)
else:
    print(f"  [WARN] Only {len(test_usable)} usable recordings -- "
          f"sampling with replacement.")
    chosen = rng.choices(test_usable, k=N_CLIPS)

clips = []
for idx, rec in enumerate(chosen):
    duration  = float(rec["duration"])
    max_start = duration - CLIP_DURATION
    start_sec = round(rng.uniform(0.0, max_start), 3)
    end_sec   = round(start_sec + CLIP_DURATION, 3)
    clips.append({
        "clip_id"            : f"clip_{idx:03d}",
        "midi_filename"      : rec["midi_filename"],
        "audio_filename"     : rec.get("audio_filename", ""),
        "start_sec"          : start_sec,
        "end_sec"            : end_sec,
        "duration_full"      : duration,
        "canonical_composer" : rec.get("canonical_composer", ""),
        "canonical_title"    : rec.get("canonical_title", ""),
        "year"               : rec.get("year", ""),
        "split"              : "test",
    })

unique_recordings = len(set(c["midi_filename"] for c in clips))
print(f"  Sampled {len(clips)} clips from {unique_recordings} unique recordings.")

# -----------------------------------------------------------------------------
# STEP 7 -- VALIDATE FILE PRESENCE
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 7  Validating file presence ...")

missing = []
for clip in tqdm(clips, desc="  Checking", unit="clip"):
    midi_path  = os.path.join(LOCAL_MAESTRO, clip["midi_filename"])
    audio_path = os.path.join(LOCAL_MAESTRO, clip["audio_filename"])
    if not os.path.exists(midi_path):
        missing.append({"clip_id": clip["clip_id"], "type": "midi",
                        "path": midi_path})
    if clip["audio_filename"] and not os.path.exists(audio_path):
        missing.append({"clip_id": clip["clip_id"], "type": "audio",
                        "path": audio_path})

if missing:
    print(f"  [WARNING] {len(missing)} missing file(s):")
    for m in missing[:10]:
        print(f"    {m['type']:5s}  {m['path']}")
else:
    print(f"  All {len(clips) * 2} WAV + MIDI files present -- OK.")

# -----------------------------------------------------------------------------
# STEP 8 -- SAVE MANIFEST AND UPLOAD TO PROJECT_DIR
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 8  Saving manifest ...")

manifest = {
    "description"       : "MAESTRO v3.0.0 test-split 100x10s clip manifest",
    "created"           : datetime.now().isoformat(),
    "seed"              : SEED,
    "n_clips"           : N_CLIPS,
    "clip_duration_s"   : CLIP_DURATION,
    "min_rec_duration"  : MIN_RECORDING_DURATION,
    "source_tar"        : TAR_REMOTE,
    "source_sha256"     : EXPECTED_SHA256,
    "local_maestro_root": LOCAL_MAESTRO,
    "clips"             : clips,
}

local_manifest_dir  = os.path.join(LOCAL_WORKDIR, "manifests")
os.makedirs(local_manifest_dir, exist_ok=True)
local_manifest_path = os.path.join(local_manifest_dir, "maestro_test_clips.json")

with open(local_manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
print(f"  Saved locally: {local_manifest_path}")

copy_to_project(
    local_filepath  = local_manifest_path,
    remote_filename = "maestro_test_clips.json",
    remote_subdir   = "manifests",
)

# -----------------------------------------------------------------------------
# STEP 9 -- RUN SUMMARY -> PROJECT_DIR
# -----------------------------------------------------------------------------
T_END       = time.time()
elapsed_s   = round(T_END - T_START, 2)
elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_s))

summary = {
    "program"             : "01_e0_setup_and_extract.py",
    "version"             : "2.1",
    "start_time"          : datetime.fromtimestamp(T_START).isoformat(),
    "end_time"            : datetime.fromtimestamp(T_END).isoformat(),
    "elapsed_seconds"     : elapsed_s,
    "elapsed_hms"         : elapsed_str,
    "sha256_verified"     : "skipped-read-from-drive",
    "n_test_recordings"   : len(test_all),
    "n_usable_recordings" : len(test_usable),
    "n_clips_sampled"     : len(clips),
    "n_unique_recordings" : unique_recordings,
    "n_missing_files"     : len(missing),
    "missing_files"       : missing,
    "wav_count_on_disk"   : wav_count,
    "midi_count_on_disk"  : midi_count,
    "manifest_project_path"   : f"{PROJECT_DIR}/manifests/maestro_test_clips.json",
}

local_logs_dir     = os.path.join(LOCAL_WORKDIR, "logs")
os.makedirs(local_logs_dir, exist_ok=True)
local_summary_path = os.path.join(local_logs_dir, "01_e0_run_summary.json")

with open(local_summary_path, "w") as f:
    json.dump(summary, f, indent=2)

copy_to_project(
    local_filepath  = local_summary_path,
    remote_filename = "01_e0_run_summary.json",
    remote_subdir   = "logs",
)

# -----------------------------------------------------------------------------
# FINAL REPORT
# -----------------------------------------------------------------------------
print(f"\n{'='*65}")
print(f"  01_e0_setup_and_extract.py  v2.1  COMPLETE")
print(f"  Start      : {datetime.fromtimestamp(T_START).strftime('%H:%M:%S')}")
print(f"  End        : {datetime.fromtimestamp(T_END).strftime('%H:%M:%S')}")
print(f"  Elapsed    : {elapsed_str}  ({elapsed_s:.1f} s)")
print(f"  WAV/MIDI   : {wav_count} / {midi_count} files on disk")
print(f"  Clips      : {len(clips)} x {CLIP_DURATION:.0f} s  "
      f"({unique_recordings} unique recordings)")
print(f"  Missing    : {len(missing)} files")
print(f"  Manifest   : {PROJECT_DIR}/manifests/maestro_test_clips.json")
print(f"  Log        : {PROJECT_DIR}/logs/01_e0_run_summary.json")
print(f"{'='*65}\n")