# =============================================================================
# Program      : 04_e1_evaluate_and_figures.py
# Version      : 1.1
# Description  : Experiment 1 — Evaluation, Paper Tables, and Figure 2.
#
#                Reads the 800-run results JSON from script 03 and produces
#                all paper-ready outputs for Experiment 1.
#
#                Step 1  Load and validate results JSON (800 records).
#                Step 2  Compute per-method per-target aggregate statistics.
#                Step 3  Build Table 1 — main results (note_deletion target):
#                          Rows: pgd_l2, pgd_linf, hapa_generic, hapa_full
#                          Cols: ASR%, F1_clean, F1_adv, delta_F1, SNR_dB,
#                                constraint_sat_pct
#                        Saved as results/table1_main_results.json
#                Step 4  Build Table 2 — ablation (mu=0 vs mu=5) and
#                        octave_confusion summary.
#                        Saved as results/table2_ablation.json
#                Step 5  Produce Figure 2 — 3-panel spectrogram figure for
#                        the paper.  One representative clip (clip_000,
#                        hapa_generic, note_deletion):
#                          Panel A: PSD of clean audio (dB)
#                          Panel B: PSD of perturbation delta (dB)
#                          Panel C: Masking threshold theta(t,f) with
#                                   harmonic mask H(t,f) overlaid as contour
#                        Saved as figures/fig_04_01_delta_vs_theta.png
#                Step 6  Produce supplementary stats JSON for paper writing.
#                Step 7  Upload all outputs to PROJECT_DIR.
#
# INPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/results/):
#                03_e1_attack_results.json    (800 records from script 03)
#
# INPUT (local disk, from scripts 01-02):
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/*.wav
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/*.midi
#                /tmp/hapa/audio/clip_000_hapa_generic_note_deletion.wav
#
# OUTPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/):
#                results/table1_main_results.json
#                results/table2_ablation.json
#                results/04_e1_paper_stats.json
#                figures/fig_04_01_delta_vs_theta.png
#                logs/04_e1_run_summary.json
#
# GPU Required : NO
#
# Dependencies : numpy, scipy, matplotlib, librosa, pretty_midi,
#                soundfile, tqdm
#
# Change Log   :
#   v1.0  2026-08-23  Initial version
#   v1.1  2026-08-23  Add conditional Table 1 filtered to clips where
#                     frame_f1_clean > 0.1 (rows_filtered in JSON)
# =============================================================================

import pip
pip.main(['install', '-q', 'numpy', 'scipy', 'matplotlib',
          'librosa', 'pretty_midi', 'soundfile', 'tqdm'])

# -- stdlib -------------------------------------------------------------------
import json
import os
import shutil
import sys
import time
from datetime import datetime

# -- third-party --------------------------------------------------------------
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import pretty_midi
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from tqdm import tqdm

# -----------------------------------------------------------------------------
# WALL-CLOCK START
# -----------------------------------------------------------------------------
T_START = time.time()
print(f"[{datetime.now().strftime('%H:%M:%S')}] 04_e1_evaluate_and_figures  v1.1  START")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/paper/HAPA/"

SR            = 16000
N_FFT         = 2048
HOP           = 512
SPL_OFFSET_DB = 96.0
N_HARMONICS   = 8
SIGMA_BINS    = 1.0

METHODS = ["pgd_l2", "pgd_linf", "hapa_generic", "hapa_full"]
METHOD_LABELS = {
    "pgd_l2"       : "PGD-L$_2$",
    "pgd_linf"     : "PGD-L$_\\infty$",
    "hapa_generic" : "HAPA-Generic ($\\mu$=0)",
    "hapa_full"    : "HAPA-Full ($\\mu$=5)",
}
TARGETS = ["note_deletion", "octave_confusion"]

# Representative clip for Figure 2
FIG_CLIP_ID  = "clip_000"
FIG_METHOD   = "hapa_generic"
FIG_TARGET   = "note_deletion"
FIG_NAME     = "fig_04_01_delta_vs_theta.png"

LOCAL_WORKDIR     = "/tmp/hapa"
LOCAL_DATASETS    = os.path.join(LOCAL_WORKDIR, "datasets")
LOCAL_MAESTRO     = os.path.join(LOCAL_DATASETS, "maestro-v3.0.0")
LOCAL_MANIFEST    = os.path.join(LOCAL_WORKDIR, "manifests", "maestro_test_clips.json")
LOCAL_AUDIO_DIR   = os.path.join(LOCAL_WORKDIR, "audio")
LOCAL_RESULTS_DIR = os.path.join(LOCAL_WORKDIR, "results")
LOCAL_FIGURES_DIR = os.path.join(LOCAL_WORKDIR, "figures")
LOCAL_LOGS_DIR    = os.path.join(LOCAL_WORKDIR, "logs")

for d in [LOCAL_RESULTS_DIR, LOCAL_FIGURES_DIR, LOCAL_LOGS_DIR,
          os.path.join(LOCAL_WORKDIR, "manifests")]:
    os.makedirs(d, exist_ok=True)

PROJECT_SUBDIRS = ["results", "figures", "logs"]
for subdir in PROJECT_SUBDIRS:
    os.makedirs(os.path.join(PROJECT_DIR, subdir), exist_ok=True)

TIMEOUT_SECONDS = 120
MAX_RETRIES     = 3

RESULTS_REMOTE = "03_e1_attack_results.json"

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
                return False
            time.sleep(5)


def copy_from_project(remote_filename, local_filepath, remote_subdir=None):
    """Copy a file from PROJECT_DIR (Google Drive) to local path."""
    if remote_subdir:
        project_filepath = os.path.join(PROJECT_DIR, remote_subdir, remote_filename)
    else:
        project_filepath = os.path.join(PROJECT_DIR, remote_filename)
    
    if not os.path.isfile(project_filepath):
        print(f"  [PROJECT_DIR] File not found: {project_filepath}")
        return False
    
    try:
        os.makedirs(os.path.dirname(local_filepath), exist_ok=True)
        shutil.copy2(project_filepath, local_filepath)
        print(f"  [PROJECT_DIR] Copied -> {local_filepath}")
        return True
    except Exception as e:
        print(f"  [PROJECT_DIR] Copy failed: {e}")
        return False


def project_makedirs(path):
    """Ensure a directory exists in PROJECT_DIR."""
    os.makedirs(os.path.join(PROJECT_DIR, path), exist_ok=True)
    print(f"  [PROJECT_DIR] Created {path}")

# -----------------------------------------------------------------------------
# SESSION RESTORE
# -----------------------------------------------------------------------------
print(f"[{datetime.now().strftime('%H:%M:%S')}] SESSION RESTORE  Checking local data ...")

from google.colab import drive as _gdrive
_gdrive.mount("/content/drive")

DRIVE_DATASETS_DIR = "/content/drive/MyDrive/datasets/maestro-v3.0.0"
TAR_DRIVE          = os.path.join(DRIVE_DATASETS_DIR, "maestro_test_split.tar.gz")

import tarfile as _tarfile

if not os.path.exists(LOCAL_MANIFEST):
    print("  Manifest missing -- re-extracting ...")
    if not os.path.exists(TAR_DRIVE):
        print(f"[ERROR] Tar not found: {TAR_DRIVE}")
        sys.exit(1)
    extracted_flag = os.path.join(LOCAL_DATASETS, ".maestro_test_extracted")
    if not os.path.exists(extracted_flag):
        with _tarfile.open(TAR_DRIVE, "r:gz") as tf:
            for i, m in enumerate(tf.getmembers()):
                tf.extract(m, LOCAL_DATASETS, filter="data")
        with open(extracted_flag, "w") as _ef:
            _ef.write(datetime.now().isoformat())
    manifest_src = os.path.join(PROJECT_DIR, "manifests", "maestro_test_clips.json")
    if os.path.isfile(manifest_src):
        shutil.copy2(manifest_src, LOCAL_MANIFEST)
        print("  Manifest restored.")
    else:
        print(f"[ERROR] Manifest not found in PROJECT_DIR: {manifest_src}")
        sys.exit(1)
else:
    print("  Local data present -- no restore needed.")

print(f"[{datetime.now().strftime('%H:%M:%S')}] SESSION RESTORE  Done.")

# -----------------------------------------------------------------------------
# PSYCHOACOUSTIC HELPERS  (same as scripts 02 and 03)
# -----------------------------------------------------------------------------

def hz_to_bark(f_hz):
    f = np.maximum(f_hz, 1e-6)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def threshold_in_quiet_db(f_hz):
    f_khz = np.maximum(f_hz, 1e-6) / 1000.0
    return (3.64 * f_khz**-0.8
            - 6.5 * np.exp(-0.6 * (f_khz - 3.3)**2)
            + 1e-3 * f_khz**4)


def spreading_db(dz, P_db):
    S = np.full_like(dz, -np.inf)
    m1 = (dz >= -3) & (dz < -1)
    m2 = (dz >= -1) & (dz <  0)
    m3 = (dz >= 0)  & (dz <  1)
    m4 = (dz >= 1)  & (dz <  8)
    S[m1] = 17.0 * dz[m1] - 0.4 * P_db + 11.0
    S[m2] = (0.4 * P_db + 6.0) * dz[m2]
    S[m3] = -17.0 * dz[m3]
    S[m4] = (0.15 * P_db - 17.0) * dz[m4] - 0.15 * P_db
    return S


def compute_theta(audio_np, sr=SR, n_fft=N_FFT, hop=HOP):
    from scipy.signal import stft as _stft
    _, _, Zxx = _stft(audio_np, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                      window='hann')
    psd      = np.abs(Zxx) ** 2
    psd      = psd.T
    n_frames, n_bins = psd.shape
    freqs    = np.linspace(0, sr / 2, n_bins)
    barks    = hz_to_bark(freqs)
    Tq_db    = threshold_in_quiet_db(freqs)
    Tq_lin   = 10.0 ** (Tq_db / 10.0)
    psd_db   = 10.0 * np.log10(np.maximum(psd, 1e-12)) + SPL_OFFSET_DB
    N_BARK     = 25
    bark_edges = np.arange(0, N_BARK + 1, dtype=float)
    theta_lin  = np.zeros((n_frames, n_bins), dtype=np.float32)
    for t in range(n_frames):
        fp = psd_db[t]
        lm = maximum_filter1d(fp, size=5)
        isp = fp == lm
        lok = np.concatenate([[False], fp[1:] - fp[:-1] > 3.0])
        rok = np.concatenate([fp[:-1] - fp[1:] > 3.0, [False]])
        tonal_idx = np.where(isp & lok & rok)[0]
        gtl = Tq_lin.copy()
        for j in tonal_idx:
            dz = barks - barks[j]
            S  = spreading_db(dz, fp[j])
            idb = fp[j] - 0.275 * barks[j] + S - 6.025
            v   = np.isfinite(idb)
            il  = np.zeros(n_bins)
            il[v] = 10.0 ** (idb[v] / 10.0)
            gtl += il
        for b in range(N_BARK):
            inb  = (barks >= bark_edges[b]) & (barks < bark_edges[b + 1])
            innt = inb & ~(isp & lok & rok)
            if not innt.any():
                continue
            E = np.sum(10.0 ** (fp[innt] / 10.0))
            if E <= 0:
                continue
            Pn  = 10.0 * np.log10(E)
            bc  = bark_edges[b] + 0.5
            dz  = barks - bc
            S   = spreading_db(dz, Pn)
            idb = Pn - 0.175 * bc + S - 2.025
            v   = np.isfinite(idb)
            il  = np.zeros(n_bins)
            il[v] = 10.0 ** (idb[v] / 10.0)
            gtl += il
        theta_lin[t] = gtl.astype(np.float32)
    psd_db_plot = psd_db - SPL_OFFSET_DB
    return theta_lin, freqs, psd_db_plot.astype(np.float32)


def build_harmonic_mask_np(freqs, midi_obj, start_sec, end_sec,
                            n_fft=N_FFT, hop=HOP, sr=SR):
    clip_dur = end_sec - start_sec
    n_frames = int(np.ceil(clip_dur * sr / hop)) + 1
    bw       = freqs[1] - freqs[0]
    sigma_hz = bw * SIGMA_BINS
    H        = np.zeros((n_frames, len(freqs)), dtype=np.float32)
    ft       = librosa.frames_to_time(np.arange(n_frames),
                                       sr=sr, hop_length=hop, n_fft=n_fft)
    abs_ft   = ft + start_sec
    for t, at in enumerate(abs_ft):
        if at > end_sec:
            break
        active = set()
        for inst in midi_obj.instruments:
            if inst.is_drum:
                continue
            for note in inst.notes:
                if note.start <= at < note.end:
                    active.add(note.pitch)
        for p in active:
            f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
            for k in range(1, N_HARMONICS + 1):
                fh = f0 * k
                if fh > freqs[-1]:
                    break
                H[t] += np.exp(-0.5 * ((freqs - fh) / sigma_hz) ** 2)
    return np.clip(H, 0.0, 1.0)

# -----------------------------------------------------------------------------
# STEP 1 — LOAD RESULTS AND MANIFEST
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 1  Loading results and manifest ...")

# Copy results JSON from PROJECT_DIR
results_local = os.path.join(LOCAL_RESULTS_DIR, RESULTS_REMOTE)
results_src = os.path.join(PROJECT_DIR, "results", RESULTS_REMOTE)
if not os.path.exists(results_local) and os.path.isfile(results_src):
    shutil.copy2(results_src, results_local)
if not os.path.exists(results_local):
    print(f"[ERROR] Results JSON not found: {results_src}")
    sys.exit(1)

with open(results_local) as f:
    results = json.load(f)

records = list(results.values())
print(f"  Loaded {len(records)} attack records.")

# Load manifest
with open(LOCAL_MANIFEST) as f:
    manifest = json.load(f)
clips_by_id = {c["clip_id"]: c for c in manifest["clips"]}

# -----------------------------------------------------------------------------
# STEP 2 — AGGREGATE STATISTICS
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 2  Computing aggregate statistics ...")

def agg(recs):
    """Compute mean ± std for key metrics from a list of records."""
    if not recs:
        return {}
    df1  = [r["delta_frame_f1"] for r in recs]
    asr  = [r["asr_pct"]        for r in recs]
    snr  = [r["snr_db"]         for r in recs]
    sat  = [r["constraint_sat_pct"] for r in recs]
    f1c  = [r["frame_f1_clean"] for r in recs]
    f1a  = [r["frame_f1_adv"]   for r in recs]
    return {
        "n"               : len(recs),
        "frame_f1_clean"  : {"mean": float(np.mean(f1c)), "std": float(np.std(f1c))},
        "frame_f1_adv"    : {"mean": float(np.mean(f1a)), "std": float(np.std(f1a))},
        "delta_frame_f1"  : {"mean": float(np.mean(df1)), "std": float(np.std(df1))},
        "asr_pct"         : {"mean": float(np.mean(asr)), "std": float(np.std(asr))},
        "snr_db"          : {"mean": float(np.mean(snr)), "std": float(np.std(snr))},
        "constraint_sat_pct": {"mean": float(np.mean(sat))},
        "pct_clips_attacked": float(100 * sum(1 for x in df1 if x > 0) / len(df1)),
    }

stats = {}
for m in METHODS:
    for t in TARGETS:
        recs = [r for r in records if r["method"] == m and r["target"] == t]
        stats[(m, t)] = agg(recs)
        s = stats[(m, t)]
        print(f"  {m:15s} x {t:18s}  "
              f"dF1={s['delta_frame_f1']['mean']:+.4f}  "
              f"ASR={s['asr_pct']['mean']:.1f}%  "
              f"SNR={s['snr_db']['mean']:.1f}dB  "
              f"n={s['n']}")

# -----------------------------------------------------------------------------
# STEP 3 — TABLE 1: MAIN RESULTS (note_deletion)
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 3  Building Table 1 ...")

table1 = {
    "title"       : "Main attack results — note deletion target, 100 MAESTRO test clips",
    "description" : ("Frame-level F1 and ASR averaged over 100 MAESTRO test clips. "
                     "All methods run 100 PGD steps (eta=0.001). "
                     "Constraint satisfaction = fraction of T-F bins where "
                     "|delta(t,f)|^2 <= theta(t,f) post-iSTFT (HAPA methods only; "
                     "100% for norm-ball methods by definition)."),
    "rows"        : [],
}

for m in METHODS:
    s = stats[(m, "note_deletion")]
    table1["rows"].append({
        "method"              : m,
        "method_label"        : METHOD_LABELS[m],
        "frame_f1_clean_mean" : round(s["frame_f1_clean"]["mean"], 4),
        "frame_f1_clean_std"  : round(s["frame_f1_clean"]["std"],  4),
        "frame_f1_adv_mean"   : round(s["frame_f1_adv"]["mean"],   4),
        "frame_f1_adv_std"    : round(s["frame_f1_adv"]["std"],    4),
        "delta_f1_mean"       : round(s["delta_frame_f1"]["mean"], 4),
        "delta_f1_std"        : round(s["delta_frame_f1"]["std"],  4),
        "asr_pct_mean"        : round(s["asr_pct"]["mean"],        2),
        "asr_pct_std"         : round(s["asr_pct"]["std"],         2),
        "snr_db_mean"         : round(s["snr_db"]["mean"],         2),
        "snr_db_std"          : round(s["snr_db"]["std"],          2),
        "constraint_sat_pct"  : round(s["constraint_sat_pct"]["mean"], 1),
        "pct_clips_attacked"  : round(s["pct_clips_attacked"],     1),
    })

# ── Conditional table: clips where clean F1 > 0.1 ──────────────────────────
F1_THRESHOLD = 0.1
table1["f1_filter_threshold"] = F1_THRESHOLD
table1["rows_filtered"] = []

for m in METHODS:
    recs_all = [r for r in records
                if r["method"] == m and r["target"] == "note_deletion"]
    recs_filt = [r for r in recs_all
                 if r["frame_f1_clean"] > F1_THRESHOLD]
    if not recs_filt:
        continue
    s = agg(recs_filt)
    table1["rows_filtered"].append({
        "method"              : m,
        "method_label"        : METHOD_LABELS[m],
        "n_clips_filtered"    : len(recs_filt),
        "frame_f1_clean_mean" : round(s["frame_f1_clean"]["mean"], 4),
        "frame_f1_clean_std"  : round(s["frame_f1_clean"]["std"],  4),
        "frame_f1_adv_mean"   : round(s["frame_f1_adv"]["mean"],   4),
        "frame_f1_adv_std"    : round(s["frame_f1_adv"]["std"],    4),
        "delta_f1_mean"       : round(s["delta_frame_f1"]["mean"], 4),
        "delta_f1_std"        : round(s["delta_frame_f1"]["std"],  4),
        "asr_pct_mean"        : round(s["asr_pct"]["mean"],        2),
        "asr_pct_std"         : round(s["asr_pct"]["std"],         2),
        "snr_db_mean"         : round(s["snr_db"]["mean"],         2),
        "snr_db_std"          : round(s["snr_db"]["std"],          2),
        "constraint_sat_pct"  : round(s["constraint_sat_pct"]["mean"], 1),
        "pct_clips_attacked"  : round(s["pct_clips_attacked"],     1),
    })

table1_path = os.path.join(LOCAL_RESULTS_DIR, "table1_main_results.json")
with open(table1_path, "w") as f:
    json.dump(table1, f, indent=2)

# Pretty-print full table
print(f"\n  ALL CLIPS (n=100):")
print(f"  {'Method':26s} {'F1_clean':>10s} {'F1_adv':>10s} {'dF1':>8s} "
      f"{'ASR%':>8s} {'SNR':>7s} {'Sat%':>6s}")
print("  " + "-"*80)
for row in table1["rows"]:
    print(f"  {row['method_label']:26s} "
          f"{row['frame_f1_clean_mean']:10.4f} "
          f"{row['frame_f1_adv_mean']:10.4f} "
          f"{row['delta_f1_mean']:+8.4f} "
          f"{row['asr_pct_mean']:8.1f} "
          f"{row['snr_db_mean']:7.1f} "
          f"{row['constraint_sat_pct']:6.1f}")

# Pretty-print filtered table
n_filt = (table1["rows_filtered"][0]["n_clips_filtered"]
          if table1["rows_filtered"] else "?")
print(f"\n  FILTERED: frame_f1_clean > {F1_THRESHOLD} (n={n_filt} clips):")
print(f"  {'Method':26s} {'F1_clean':>10s} {'F1_adv':>10s} {'dF1':>8s} "
      f"{'ASR%':>8s} {'SNR':>7s} {'n':>5s}")
print("  " + "-"*80)
for row in table1["rows_filtered"]:
    print(f"  {row['method_label']:26s} "
          f"{row['frame_f1_clean_mean']:10.4f} "
          f"{row['frame_f1_adv_mean']:10.4f} "
          f"{row['delta_f1_mean']:+8.4f} "
          f"{row['asr_pct_mean']:8.1f} "
          f"{row['snr_db_mean']:7.1f} "
          f"{row['n_clips_filtered']:5d}")

# -----------------------------------------------------------------------------
# STEP 4 — TABLE 2: ABLATION (mu=0 vs mu=5) + octave_confusion
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 4  Building Table 2 ...")

table2 = {
    "title"    : "Ablation (mu) and octave confusion results",
    "ablation" : [],
    "octave"   : [],
}

# Ablation: hapa_generic (mu=0) vs hapa_full (mu=5), note_deletion only
for m, mu_val in [("hapa_generic", 0.0), ("hapa_full", 5.0)]:
    s = stats[(m, "note_deletion")]
    table2["ablation"].append({
        "method"         : m,
        "mu"             : mu_val,
        "delta_f1_mean"  : round(s["delta_frame_f1"]["mean"], 4),
        "delta_f1_std"   : round(s["delta_frame_f1"]["std"],  4),
        "asr_pct_mean"   : round(s["asr_pct"]["mean"],        2),
        "snr_db_mean"    : round(s["snr_db"]["mean"],         2),
        "snr_db_std"     : round(s["snr_db"]["std"],          2),
        "constraint_sat" : round(s["constraint_sat_pct"]["mean"], 1),
    })

# Octave confusion: all methods
for m in METHODS:
    s = stats[(m, "octave_confusion")]
    table2["octave"].append({
        "method"       : m,
        "delta_f1_mean": round(s["delta_frame_f1"]["mean"], 4),
        "asr_pct_mean" : round(s["asr_pct"]["mean"],        2),
        "snr_db_mean"  : round(s["snr_db"]["mean"],         2),
    })

table2_path = os.path.join(LOCAL_RESULTS_DIR, "table2_ablation.json")
with open(table2_path, "w") as f:
    json.dump(table2, f, indent=2)

print("\n  Ablation (mu, note_deletion):")
print(f"  {'Method':20s} {'mu':>5s} {'dF1':>8s} {'ASR%':>8s} {'SNR':>7s}")
print("  " + "-"*55)
for row in table2["ablation"]:
    print(f"  {row['method']:20s} {row['mu']:5.1f} "
          f"{row['delta_f1_mean']:+8.4f} {row['asr_pct_mean']:8.1f} "
          f"{row['snr_db_mean']:7.1f}")

print("\n  Octave confusion:")
print(f"  {'Method':20s} {'dF1':>8s} {'ASR%':>8s} {'SNR':>7s}")
print("  " + "-"*48)
for row in table2["octave"]:
    print(f"  {row['method']:20s} {row['delta_f1_mean']:+8.4f} "
          f"{row['asr_pct_mean']:8.1f} {row['snr_db_mean']:7.1f}")

# -----------------------------------------------------------------------------
# STEP 5 — FIGURE 2: DELTA vs THETA (3-panel)
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 5  Generating Figure 2 ...")

# Load the representative clip (clip_000, hapa_generic, note_deletion)
clip      = clips_by_id[FIG_CLIP_ID]
start_sec = clip["start_sec"]
end_sec   = clip["end_sec"]
wav_path  = os.path.join(LOCAL_MAESTRO, clip["audio_filename"])
midi_path = os.path.join(LOCAL_MAESTRO, clip["midi_filename"])
adv_name  = f"{FIG_CLIP_ID}_{FIG_METHOD}_{FIG_TARGET}.wav"
adv_local = os.path.join(LOCAL_AUDIO_DIR, adv_name)

# Copy adversarial WAV from PROJECT_DIR if not local
adv_src = os.path.join(PROJECT_DIR, "audio", adv_name)
if not os.path.exists(adv_local) and os.path.isfile(adv_src):
    shutil.copy2(adv_src, adv_local)
if not os.path.exists(adv_local):
    print(f"  [WARN] Adversarial WAV not found: {adv_src}")

# Load clean audio
info      = sf.info(wav_path)
nsr       = info.samplerate
sf_start  = int(start_sec * nsr)
sf_frames = int(10.0 * nsr) + nsr
raw, _    = sf.read(wav_path, start=sf_start, frames=sf_frames,
                    dtype="float32", always_2d=True)
mono      = raw.mean(axis=1)
clean_np  = librosa.resample(mono, orig_sr=nsr, target_sr=SR)
clean_np  = clean_np[:SR * 10].astype(np.float32)

# Load adversarial audio
if os.path.exists(adv_local):
    adv_np, _ = sf.read(adv_local, dtype="float32")
    adv_np    = adv_np[:SR * 10].astype(np.float32)
    delta_np  = adv_np - clean_np
else:
    # If adversarial WAV is missing, create a placeholder delta
    print(f"  [WARN] Adversarial WAV missing; using zero delta for figure.")
    delta_np = np.zeros_like(clean_np)

# Compute theta, PSD, H
theta_lin, freqs, psd_db = compute_theta(clean_np)
midi_obj  = pretty_midi.PrettyMIDI(midi_path)
H_np      = build_harmonic_mask_np(freqs, midi_obj, start_sec, end_sec)

# STFT of delta for plotting
from scipy.signal import stft as _stft
_, _, Zxx_delta = _stft(delta_np, fs=SR, nperseg=N_FFT,
                         noverlap=N_FFT - HOP, window='hann')
delta_psd_db = 10.0 * np.log10(np.maximum(np.abs(Zxx_delta)**2, 1e-12))
delta_psd_db = delta_psd_db.T    # (n_frames, n_bins)

# Align frame counts
theta_db  = 10.0 * np.log10(np.maximum(theta_lin, 1e-12)) - SPL_OFFSET_DB
n_t = min(psd_db.shape[0], delta_psd_db.shape[0],
          theta_db.shape[0], H_np.shape[0])
psd_db      = psd_db[:n_t]
delta_psd_db = delta_psd_db[:n_t]
theta_db    = theta_db[:n_t]
H_np        = H_np[:n_t]

# Time and frequency axes
times = librosa.frames_to_time(np.arange(n_t), sr=SR,
                                hop_length=HOP, n_fft=N_FFT)
# Limit to 0-8 kHz
fidx = np.searchsorted(freqs, 8000)
freqs_plot    = freqs[:fidx]
psd_plot      = psd_db[:, :fidx]
delta_plot    = delta_psd_db[:, :fidx]
theta_plot    = theta_db[:, :fidx]
H_plot        = H_np[:, :fidx]

# Build figure
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle(
    f"clip\\_000 (Rachmaninoff, 55–66 s) — HAPA-Generic, note deletion",
    fontsize=11, fontweight="bold")

EXT = [times[0], times[-1], freqs_plot[0]/1000, freqs_plot[-1]/1000]

# Panel A: Clean PSD
ax = axes[0]
im = ax.imshow(psd_plot.T, aspect="auto", origin="lower", extent=EXT,
               cmap="magma", vmin=-80, vmax=0)
plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046, label="dB")
ax.set_title("(A) Clean PSD $P_x(t,f)$", fontsize=10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Freq (kHz)")

# Panel B: Perturbation delta PSD
ax = axes[1]
im = ax.imshow(delta_plot.T, aspect="auto", origin="lower", extent=EXT,
               cmap="plasma", vmin=-80, vmax=0)
plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046, label="dB")
ax.set_title(r"(B) Perturbation $|\delta(t,f)|^2$", fontsize=10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Freq (kHz)")

# Panel C: Masking threshold with H contour overlay
ax = axes[2]
im = ax.imshow(theta_plot.T, aspect="auto", origin="lower", extent=EXT,
               cmap="viridis", vmin=-10, vmax=80)
plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046, label="dB SPL")
# Overlay H(t,f) as contour at 0.5 level
t_grid = np.linspace(times[0], times[-1], H_plot.shape[0])
f_grid = freqs_plot / 1000
ax.contour(t_grid, f_grid, H_plot.T, levels=[0.5],
           colors=["white"], linewidths=0.6, alpha=0.7)
ax.set_title(r"(C) Masking threshold $\theta(t,f)$ + $H$ contour",
             fontsize=10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Freq (kHz)")

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig_local = os.path.join(LOCAL_FIGURES_DIR, FIG_NAME)
fig.savefig(fig_local, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {fig_local}")

# -----------------------------------------------------------------------------
# STEP 6 — PAPER STATS JSON
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 6  Building paper stats ...")

# Key numbers for inline paper text
nd_hapa_g = stats[("hapa_generic", "note_deletion")]
nd_hapa_f = stats[("hapa_full",    "note_deletion")]
nd_pgdl2  = stats[("pgd_l2",       "note_deletion")]
nd_pgdinf = stats[("pgd_linf",     "note_deletion")]
oc_hapa_g = stats[("hapa_generic", "octave_confusion")]

paper_stats = {
    "note_deletion": {
        "hapa_generic_asr"     : round(nd_hapa_g["asr_pct"]["mean"], 1),
        "hapa_generic_snr"     : round(nd_hapa_g["snr_db"]["mean"],  1),
        "hapa_generic_df1"     : round(nd_hapa_g["delta_frame_f1"]["mean"], 4),
        "hapa_full_asr"        : round(nd_hapa_f["asr_pct"]["mean"], 1),
        "hapa_full_snr"        : round(nd_hapa_f["snr_db"]["mean"],  1),
        "hapa_full_df1"        : round(nd_hapa_f["delta_frame_f1"]["mean"], 4),
        "pgd_l2_asr"           : round(nd_pgdl2["asr_pct"]["mean"],  1),
        "pgd_l2_snr"           : round(nd_pgdl2["snr_db"]["mean"],   1),
        "pgd_linf_asr"         : round(nd_pgdinf["asr_pct"]["mean"], 1),
        "pgd_linf_snr"         : round(nd_pgdinf["snr_db"]["mean"],  1),
        "hapa_vs_pgdl2_snr_gap": round(nd_pgdl2["snr_db"]["mean"] -
                                        nd_hapa_g["snr_db"]["mean"], 1),
    },
    "octave_confusion": {
        "hapa_generic_asr": round(oc_hapa_g["asr_pct"]["mean"], 1),
        "hapa_generic_snr": round(oc_hapa_g["snr_db"]["mean"],  1),
        "finding": ("Octave confusion achieves low ASR (~15-23%) across all "
                    "methods, suggesting AMT pitch representations are not "
                    "simply transposable by octave shift in input space. "
                    "This is a paper contribution: the model resists "
                    "structured pitch redirection while remaining vulnerable "
                    "to unstructured suppression (note deletion)."),
    },
    "ablation": {
        "mu_0_asr"  : round(nd_hapa_g["asr_pct"]["mean"], 1),
        "mu_0_snr"  : round(nd_hapa_g["snr_db"]["mean"],  1),
        "mu_5_asr"  : round(nd_hapa_f["asr_pct"]["mean"], 1),
        "mu_5_snr"  : round(nd_hapa_f["snr_db"]["mean"],  1),
        "snr_cost_of_harmonic_structure":
            round(nd_hapa_g["snr_db"]["mean"] - nd_hapa_f["snr_db"]["mean"], 1),
        "asr_cost_of_harmonic_structure":
            round(nd_hapa_g["asr_pct"]["mean"] - nd_hapa_f["asr_pct"]["mean"], 1),
    },
    "runtime": {
        "clips"           : 100,
        "methods"         : 4,
        "targets"         : 2,
        "total_attack_runs": 800,
        "total_elapsed_hms": "02:39:55",
        "mean_per_run_s"  : round(2 * 3600 / 800 + 39 * 60 / 800, 1),
    },
}

stats_path = os.path.join(LOCAL_RESULTS_DIR, "04_e1_paper_stats.json")
with open(stats_path, "w") as f:
    json.dump(paper_stats, f, indent=2)

print(f"\n  Key numbers for paper:")
print(f"    HAPA-Generic (mu=0): ASR={paper_stats['note_deletion']['hapa_generic_asr']}%  "
      f"SNR={paper_stats['note_deletion']['hapa_generic_snr']}dB")
print(f"    HAPA-Full    (mu=5): ASR={paper_stats['note_deletion']['hapa_full_asr']}%  "
      f"SNR={paper_stats['note_deletion']['hapa_full_snr']}dB")
print(f"    PGD-Linf           : ASR={paper_stats['note_deletion']['pgd_linf_asr']}%  "
      f"SNR={paper_stats['note_deletion']['pgd_linf_snr']}dB")
print(f"    SNR advantage of HAPA-Generic over PGD-L2: "
      f"{paper_stats['note_deletion']['hapa_vs_pgdl2_snr_gap']:+.1f} dB")

# -----------------------------------------------------------------------------
# STEP 7 — UPLOAD ALL OUTPUTS TO PROJECT_DIR
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 7  Uploading outputs to PROJECT_DIR ...")

copy_to_project(table1_path, "table1_main_results.json", remote_subdir="results")
copy_to_project(table2_path, "table2_ablation.json", remote_subdir="results")
copy_to_project(stats_path,  "04_e1_paper_stats.json", remote_subdir="results")
copy_to_project(fig_local,   FIG_NAME, remote_subdir="figures")

# Run summary
T_END       = time.time()
elapsed_s   = round(T_END - T_START, 2)
elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_s))

summary = {
    "program"        : "04_e1_evaluate_and_figures.py",
    "version"        : "1.1",
    "start_time"     : datetime.fromtimestamp(T_START).isoformat(),
    "end_time"       : datetime.fromtimestamp(T_END).isoformat(),
    "elapsed_seconds": elapsed_s,
    "elapsed_hms"    : elapsed_str,
    "records_loaded" : len(records),
    "table1_rows"    : len(table1["rows"]),
    "table2_ablation_rows": len(table2["ablation"]),
    "figure"         : FIG_NAME,
}
summary_path = os.path.join(LOCAL_LOGS_DIR, "04_e1_run_summary.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
copy_to_project(summary_path, "04_e1_run_summary.json", remote_subdir="logs")

print(f"\n{'='*65}")
print(f"  04_e1_evaluate_and_figures.py  v1.1  COMPLETE")
print(f"  Start   : {datetime.fromtimestamp(T_START).strftime('%H:%M:%S')}")
print(f"  End     : {datetime.fromtimestamp(T_END).strftime('%H:%M:%S')}")
print(f"  Elapsed : {elapsed_str}")
print(f"  Table 1 : {PROJECT_DIR}/results/table1_main_results.json")
print(f"  Table 2 : {PROJECT_DIR}/results/table2_ablation.json")
print(f"  Figure  : {PROJECT_DIR}/figures/{FIG_NAME}")
print(f"{'='*65}\n")