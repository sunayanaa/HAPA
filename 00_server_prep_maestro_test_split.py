# =============================================================================
# Program      : server_prep_maestro_test_split.py
# Version      : 1.1
# Description  : ONE-TIME server-side prep script.
#
#                Run this via SSH directly on the server where the
#                MAESTRO v3.0.0 zip already lives.  No data needs to move
#                to or from any other machine.
#
#                What it does:
#                  Step 1  Open maestro-v3.0.0.zip and read its central
#                          directory (no full extraction — just the file list).
#                  Step 2  Parse maestro-v3.0.0.json (extracted from the zip
#                          in memory) to identify the 177 test-split entries.
#                  Step 3  Extract ONLY the test-split WAV and MIDI files
#                          plus the JSON/CSV metadata files into a staging
#                          directory.  Everything else in the 101 GB zip is
#                          ignored.
#                  Step 4  Repack the staging directory into a single
#                          maestro_test_split.tar.gz and save it alongside
#                          the original zip.
#                  Step 5  Print a verification summary (file count, sizes,
#                          SHA-256 of the tar.gz).
#                  Step 6  Clean up the staging directory to free disk space.
#
# INPUT  (local filesystem on server):
#                ./maestro-v3.0.0.zip
#
# OUTPUT (local filesystem on server):
#                ./maestro_test_split.tar.gz
#
# RUN:
#                python3 server_prep_maestro_test_split.py
#                — or detached:
#                nohup python3 server_prep_maestro_test_split.py \
#                      > prep_log.txt 2>&1 &
#
# GPU Required : NO
# Dependencies : Python stdlib only — no pip install needed.
#
# Change Log   :
#   v1.0  2026-08-22  Initial version
#   v1.1  2026-08-22  Fix JSON columnar-format detection (numeric-key check);
#                     fix server filesystem paths.
# =============================================================================

import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
ZIP_PATH     = Path("maestro-v3.0.0.zip")
OUTPUT_DIR   = Path(".")
STAGING_DIR  = Path("./_maestro_test_staging")
OUTPUT_TAR   = OUTPUT_DIR / "maestro_test_split.tar.gz"

# Set False to keep staging dir after packing (useful for debugging)
CLEANUP_STAGING = True

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def ts():
    return datetime.now().strftime("[%H:%M:%S]")


def human_size(n_bytes):
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def progress_bar(current, total, prefix="", width=40):
    filled = int(width * current / total) if total else 0
    bar    = "█" * filled + "░" * (width - filled)
    pct    = 100 * current / total if total else 0
    print(f"\r  {prefix} [{bar}] {pct:5.1f}%  "
          f"{human_size(current)}/{human_size(total)}", end="", flush=True)


def parse_maestro_json(raw_bytes):
    """
    Parse MAESTRO v3 JSON into a flat list of record dicts.

    MAESTRO v3 uses a columnar format:
        {
          "canonical_composer": {"0": "Bach", "1": "Beethoven", ...},
          "split":              {"0": "train", "1": "test", ...},
          ...
        }
    The outer dict has one key per field (~7 fields).
    The inner dicts are keyed by string integers ("0", "1", ...).

    The previous version incorrectly detected this as a record-keyed dict
    (where each outer value would itself be a record).  The fix is to check
    whether the inner dict's keys are numeric strings before deciding the
    format.
    """
    meta = json.loads(raw_bytes)

    # ── Case 1: already a flat list of dicts ─────────────────────────────────
    if isinstance(meta, list):
        return meta

    if not isinstance(meta, dict):
        raise ValueError(f"Unexpected JSON root type: {type(meta)}")

    first_val = next(iter(meta.values()))

    # ── Case 2: columnar — outer keys are field names,
    #            inner dicts are keyed by numeric strings ("0", "1", ...) ─────
    if isinstance(first_val, dict):
        sample_keys = list(first_val.keys())[:5]
        is_columnar = all(k.lstrip('-').isdigit() for k in sample_keys)

        if is_columnar:
            field_names = list(meta.keys())
            row_indices = list(next(iter(meta.values())).keys())
            records = [
                {field: meta[field][idx] for field in field_names}
                for idx in row_indices
            ]
            return records

        # ── Case 3: record-keyed — outer keys are record indices (unusual) ───
        # Each outer value is itself a full record dict.
        return list(meta.values())

    raise ValueError(
        f"Cannot parse JSON: first_val type is {type(first_val)}. "
        "Inspect the JSON manually."
    )


# ─────────────────────────────────────────────────────────────────────────────
# START
# ─────────────────────────────────────────────────────────────────────────────
T_START = time.time()
print(f"\n{ts()} server_prep_maestro_test_split.py  v1.1  START")
print(f"  ZIP      : {ZIP_PATH}")
print(f"  Output   : {OUTPUT_TAR}")
print(f"  Staging  : {STAGING_DIR}")

if not ZIP_PATH.exists():
    print(f"\n[ERROR] ZIP not found: {ZIP_PATH}")
    sys.exit(1)

zip_size = ZIP_PATH.stat().st_size
print(f"  ZIP size : {human_size(zip_size)}")

if OUTPUT_TAR.exists():
    existing_size = OUTPUT_TAR.stat().st_size
    print(f"\n[INFO] Output already exists: {OUTPUT_TAR}  "
          f"({human_size(existing_size)})")
    print("  Delete it and rerun if you want to regenerate.  Exiting.")
    sys.exit(0)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — READ ZIP CENTRAL DIRECTORY
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{ts()} STEP 1  Reading zip central directory …")

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    all_members = zf.namelist()
    zip_info    = {m: zf.getinfo(m) for m in all_members}

print(f"  Total members in zip : {len(all_members)}")

# Show a few members so the path prefix is visible
print("  First 5 members:")
for m in all_members[:5]:
    print(f"    {m}")

# Detect the internal path prefix (e.g. "maestro-v3.0.0/")
# The JSON file is always named maestro-v3.0.0.json
json_candidates = [m for m in all_members if m.endswith("maestro-v3.0.0.json")]
if not json_candidates:
    print("[ERROR] maestro-v3.0.0.json not found inside zip.")
    print("  Members (first 20):", all_members[:20])
    sys.exit(1)

JSON_MEMBER = json_candidates[0]
# Derive the prefix that precedes the year-based subdirectories
# e.g. "maestro-v3.0.0/" from "maestro-v3.0.0/maestro-v3.0.0.json"
ZIP_PREFIX = JSON_MEMBER[: JSON_MEMBER.rfind("/") + 1]  # e.g. "maestro-v3.0.0/"
print(f"  JSON member  : {JSON_MEMBER}")
print(f"  ZIP prefix   : '{ZIP_PREFIX}'")

CSV_CANDIDATES = [m for m in all_members if m.endswith("maestro-v3.0.0.csv")]
CSV_MEMBER = CSV_CANDIDATES[0] if CSV_CANDIDATES else None

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — PARSE JSON METADATA (in-memory)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{ts()} STEP 2  Parsing MAESTRO metadata from zip (in-memory) …")

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    raw_json = zf.read(JSON_MEMBER)

records      = parse_maestro_json(raw_json)
test_records = [r for r in records if str(r.get("split", "")).strip() == "test"]

print(f"  Total recordings in JSON : {len(records)}")
print(f"  Test-split recordings    : {len(test_records)}")

# Debug: show unique split values found
splits_found = sorted(set(str(r.get("split","?")) for r in records))
print(f"  Split values found       : {splits_found}")

if len(test_records) == 0:
    print("\n[ERROR] No test-split records found after parsing.")
    print("  First record for inspection:")
    print(" ", json.dumps(records[0] if records else {}, indent=4))
    sys.exit(1)

# ── Build set of zip members to extract ──────────────────────────────────────
wanted_members = set()

# Always include the metadata files
for m in [JSON_MEMBER, CSV_MEMBER]:
    if m:
        wanted_members.add(m)

missing_in_zip = []
for rec in test_records:
    for field in ("audio_filename", "midi_filename"):
        rel = rec.get(field, "")
        if not rel:
            continue
        # Try with prefix first, then without
        candidate_with    = f"{ZIP_PREFIX}{rel}"
        candidate_without = rel
        if candidate_with in zip_info:
            wanted_members.add(candidate_with)
        elif candidate_without in zip_info:
            wanted_members.add(candidate_without)
        else:
            missing_in_zip.append(rel)

if missing_in_zip:
    print(f"\n  [WARN] {len(missing_in_zip)} referenced file(s) not found in zip:")
    for m in missing_in_zip[:10]:
        print(f"    {m}")

total_uncompressed = sum(
    zip_info[m].file_size for m in wanted_members if m in zip_info
)
print(f"  Members to extract       : {len(wanted_members)}")
print(f"  Estimated size on disk   : {human_size(total_uncompressed)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — EXTRACT TEST-SPLIT FILES TO STAGING DIRECTORY
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{ts()} STEP 3  Extracting {len(wanted_members)} files to staging …")
print(f"  Staging dir : {STAGING_DIR}")
print("  Python must seek through the 101 GB zip to reach each member.")
print("  Expected time: 25–40 min on a typical VPS.\n")

STAGING_DIR.mkdir(parents=True, exist_ok=True)

sorted_members  = sorted(wanted_members)   # sequential reads where possible
extracted_count = 0
extracted_bytes = 0
n_total         = len(sorted_members)

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    for i, member in enumerate(sorted_members):
        try:
            zf.extract(member, STAGING_DIR)
            extracted_bytes += zip_info[member].file_size
            extracted_count += 1
        except Exception as e:
            print(f"\n  [WARN] Failed to extract {member}: {e}")

        if (i + 1) % 10 == 0 or (i + 1) == n_total:
            elapsed = time.time() - T_START
            rate    = extracted_bytes / elapsed if elapsed > 0 else 1
            eta_s   = (total_uncompressed - extracted_bytes) / rate
            progress_bar(extracted_bytes, total_uncompressed,
                         prefix=f"{extracted_count}/{n_total} files")
            print(f"  ETA ~{eta_s/60:.0f} min  ", end="", flush=True)

print(f"\n\n{ts()} STEP 3  Done — {extracted_count} files "
      f"({human_size(extracted_bytes)}).")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — REPACK INTO maestro_test_split.tar.gz
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{ts()} STEP 4  Repacking to {OUTPUT_TAR} …")
print("  Using gzip compression — expect 5–10 min.\n")

staged_files       = [f for f in STAGING_DIR.rglob("*") if f.is_file()]
total_staged_bytes = sum(f.stat().st_size for f in staged_files)
packed_bytes       = 0

with tarfile.open(OUTPUT_TAR, "w:gz") as tf:
    for i, fpath in enumerate(staged_files):
        arcname = str(fpath.relative_to(STAGING_DIR))
        tf.add(fpath, arcname=arcname)
        packed_bytes += fpath.stat().st_size
        if (i + 1) % 20 == 0 or (i + 1) == len(staged_files):
            progress_bar(packed_bytes, total_staged_bytes,
                         prefix=f"{i+1}/{len(staged_files)} files")

tar_size = OUTPUT_TAR.stat().st_size
print(f"\n\n{ts()} STEP 4  Done.")
print(f"  Output tar size : {human_size(tar_size)}")
print(f"  Compression     : "
      f"{human_size(total_staged_bytes)} → {human_size(tar_size)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — VERIFY
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{ts()} STEP 5  Verifying output …")

with tarfile.open(OUTPUT_TAR, "r:gz") as tf:
    tar_members = tf.getnames()

wav_count  = sum(1 for m in tar_members if m.endswith(".wav"))
midi_count = sum(1 for m in tar_members
                 if m.endswith(".midi") or m.endswith(".mid"))

print(f"  Members in tar   : {len(tar_members)}")
print(f"  WAV files        : {wav_count}  (expected: {len(test_records)})")
print(f"  MIDI files       : {midi_count} (expected: {len(test_records)})")
print(f"  Computing SHA-256 (~30 s) …")
sha = sha256_file(OUTPUT_TAR)
print(f"  SHA-256          : {sha}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — CLEAN UP STAGING
# ─────────────────────────────────────────────────────────────────────────────
if CLEANUP_STAGING:
    print(f"\n{ts()} STEP 6  Removing staging directory …")
    shutil.rmtree(STAGING_DIR)
    print("  Done.")
else:
    print(f"\n{ts()} STEP 6  Staging dir retained: {STAGING_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────
T_END     = time.time()
elapsed_s = T_END - T_START
h, rem    = divmod(int(elapsed_s), 3600)
m, s      = divmod(rem, 60)

print(f"\n{'='*65}")
print(f"  00_server_prep_maestro_test_split.py  v1.1  COMPLETE")
print(f"  Start    : {datetime.fromtimestamp(T_START).strftime('%H:%M:%S')}")
print(f"  End      : {datetime.fromtimestamp(T_END).strftime('%H:%M:%S')}")
print(f"  Elapsed  : {h:02d}:{m:02d}:{s:02d}")
print(f"  Output   : {OUTPUT_TAR}")
print(f"  Size     : {human_size(tar_size)}")
print(f"  SHA-256  : {sha}")
print(f"  WAV      : {wav_count}   MIDI : {midi_count}")
print(f"{'='*65}\n")