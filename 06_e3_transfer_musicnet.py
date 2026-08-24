# =============================================================================
# Program      : 06_e3_transfer_musicnet.py
# Version      : 1.3
# Description  : Experiment 3 — Black-Box Transfer to Basic Pitch on MusicNet.
#
#                Evaluates whether adversarial perturbations crafted white-box
#                on the Note_pedal CRNN (source model) transfer to Basic Pitch
#                (Spotify, target model) — a structurally different fully-
#                convolutional AMT architecture.
#
#                Protocol:
#                  - Dataset : MusicNet test split (10 recordings, 50x10s clips,
#                              5 clips per recording, seed=42)
#                  - Methods : HAPA-Generic (mu=0.1, best from Exp 2) and
#                              PGD-L2 (norm-ball baseline)
#                  - Target  : note_deletion only
#                  - Attack  : crafted white-box on Note_pedal (source)
#                  - Eval    : ASR measured on Basic Pitch output (black-box)
#                              and also on Note_pedal (white-box reference)
#
#                For MusicNet clips, MIDI is not required at attack time:
#                  - Y_adv = 0 (note deletion needs no ground truth)
#                  - H(t,f) = 1 (uniform harmonic mask; conservative)
#                MusicNet CSV labels are used only for computing Y_true
#                and evaluating ASR post-attack.
#
#                Step 1  Download MusicNet test_data/ and test_labels/ from
#                        Zenodo via wget (Colab <-> Zenodo is fast)
#                Step 2  Build 50-clip manifest (5 clips x 10 recordings)
#                Step 3  Load Note_pedal source model
#                Step 4  Load Basic Pitch target model
#                Step 5  Attack loop: 50 clips x 2 methods = 100 runs
#                          For each clip:
#                            (a) Compute theta (MPEG-1, clean audio)
#                            (b) Run PGD on Note_pedal -> adv_audio
#                            (c) Evaluate white-box ASR on Note_pedal
#                            (d) Evaluate black-box ASR on Basic Pitch
#                Step 6  Build transfer table; upload to PROJECT_DIR
#
# INPUT:
#                Zenodo: https://zenodo.org/records/5120004/files/musicnet.tar.gz
#                        (extracted: test_data/*.wav, test_labels/*.csv)
#
# OUTPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/):
#                results/06_e3_transfer_results.json
#                results/06_e3_transfer_table.json
#                checkpoints/06_e3_checkpoint.json
#                logs/06_e3_run_summary.json
#
# GPU Required : YES
#
# Dependencies : torch, numpy, scipy, librosa, soundfile, tqdm,
#                piano_transcription_inference, torchlibrosa, basic-pitch
#
# Change Log   :
#   v1.0  2026-08-24  Initial version
#   v1.1  2026-08-24  Add piano_transcription_inference to pip install;
#                     detect tar internal prefix dynamically so extracted
#                     files are found regardless of musicnet/ top-level dir;
#                     store prefix in flag JSON; handle flag as JSON not str.
#   v1.2  2026-08-24  Move tar deletion after verification; add recovery
#                     loop that re-downloads and re-extracts only missing
#                     members if partial extraction occurred.
#   v1.3  2026-08-24  Fix Basic Pitch API misuse: predict() takes the
#                     model as a POSITIONAL arg, not model_or_model_path=
#                     keyword; use Model() wrapper class instead of raw
#                     tf.saved_model.load(); add sanity-check predict()
#                     call at load time so failures surface immediately
#                     rather than silently producing null asr_bb for
#                     every one of 100 attack runs (root cause of the
#                     all-null transfer table in the v1.2 run).
#                     Update MUSICNET_TEST_IDS to match actual Zenodo
#                     tar contents (1759,1819,2106,2191,2298,2303,2382,
#                     2416,2556,2628) -- 2629/2631/2638 do not exist.
# =============================================================================
!pip install piano_transcription_inference

import torch
import sys

if not torch.cuda.is_available():
    print("\n[ERROR] GPU not detected!")
    print("This script requires a GPU.")
    print("Please switch your Colab runtime to a T4 GPU and rerun.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")
DEVICE = torch.device("cuda")

import subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "piano_transcription_inference", "torchlibrosa",
                "soundfile", "librosa", "tqdm", "basic-pitch"], check=False)



# -- stdlib -------------------------------------------------------------------
import csv
import json
import os
import random
import shutil
import tarfile
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# -- third-party --------------------------------------------------------------
import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from tqdm import tqdm
import torch.nn.functional as F
from piano_transcription_inference import PianoTranscription
from piano_transcription_inference import config as pt_config

# -----------------------------------------------------------------------------
# WALL-CLOCK START
# -----------------------------------------------------------------------------
T_START = time.time()
print(f"[{datetime.now().strftime('%H:%M:%S')}] 06_e3_transfer_musicnet  v1.3  START")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/paper/HAPA/"

SEED          = 42
N_CLIPS_PER_REC = 5          # clips per MusicNet recording
CLIP_DURATION   = 10.0
MIN_REC_DURATION = 15.0      # skip recordings shorter than this

SR            = 16000
N_FFT         = 2048
HOP           = 512
SPL_OFFSET_DB = 96.0

N_STEPS       = 100
ETA           = 0.001
LAMBDA_MASK   = 10.0
MU_HAPA       = 0.1          # best mu from Experiment 2
L2_EPS        = 0.05

METHODS       = ["hapa_generic_mu01", "pgd_l2"]
TARGET        = "note_deletion"

# MusicNet test recording IDs (standard split)
MUSICNET_TEST_IDS = [1759, 1819, 2106, 2191, 2298,
                     2303, 2382, 2416, 2556, 2628]
BEGIN_NOTE    = pt_config.begin_note        # 21
CLASSES_NUM   = pt_config.classes_num       # 88
FRAMES_PER_S  = pt_config.frames_per_second # 100

CHECKPOINT_EVERY = 5

LOCAL_WORKDIR     = "/tmp/hapa"
LOCAL_DATASETS    = os.path.join(LOCAL_WORKDIR, "datasets")
LOCAL_MUSICNET    = os.path.join(LOCAL_DATASETS, "musicnet")
LOCAL_RESULTS_DIR = os.path.join(LOCAL_WORKDIR, "results")
LOCAL_CKPT_DIR    = os.path.join(LOCAL_WORKDIR, "checkpoints")
LOCAL_LOGS_DIR    = os.path.join(LOCAL_WORKDIR, "logs")
LOCAL_MANIFEST    = os.path.join(LOCAL_WORKDIR, "manifests",
                                  "musicnet_test_clips.json")

for d in [LOCAL_MUSICNET, LOCAL_RESULTS_DIR, LOCAL_CKPT_DIR,
          LOCAL_LOGS_DIR,
          os.path.join(LOCAL_WORKDIR, "manifests")]:
    os.makedirs(d, exist_ok=True)

PROJECT_SUBDIRS = ["results", "checkpoints", "logs", "manifests"]
for subdir in PROJECT_SUBDIRS:
    os.makedirs(os.path.join(PROJECT_DIR, subdir), exist_ok=True)

TIMEOUT_SECONDS = 120
MAX_RETRIES     = 3

CKPT_REMOTE    = "06_e3_checkpoint.json"
RESULTS_REMOTE = "06_e3_transfer_results.json"
TABLE_REMOTE   = "06_e3_transfer_table.json"

MUSICNET_URL = ("https://zenodo.org/records/5120004/files/musicnet.tar.gz")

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
# PSYCHOACOUSTIC HELPERS  (identical to scripts 03-05)
# -----------------------------------------------------------------------------

def hz_to_bark(f_hz):
    f = np.maximum(f_hz, 1e-6)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0)**2)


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
    _, _, Zxx = _stft(audio_np, fs=sr, nperseg=n_fft,
                      noverlap=n_fft - hop, window='hann')
    psd      = np.abs(Zxx)**2
    psd      = psd.T
    n_frames, n_bins = psd.shape
    freqs    = np.linspace(0, sr / 2, n_bins)
    barks    = hz_to_bark(freqs)
    Tq_lin   = 10.0 ** (threshold_in_quiet_db(freqs) / 10.0)
    psd_db   = 10.0 * np.log10(np.maximum(psd, 1e-12)) + SPL_OFFSET_DB
    N_BARK     = 25
    bark_edges = np.arange(0, N_BARK + 1, dtype=float)
    theta_lin  = np.zeros((n_frames, n_bins), dtype=np.float32)
    for t in range(n_frames):
        fp  = psd_db[t]
        lm  = maximum_filter1d(fp, size=5)
        isp = fp == lm
        lok = np.concatenate([[False], fp[1:] - fp[:-1] > 3.0])
        rok = np.concatenate([fp[:-1] - fp[1:] > 3.0, [False]])
        tonal_idx = np.where(isp & lok & rok)[0]
        gtl = Tq_lin.copy()
        for j in tonal_idx:
            dz  = barks - barks[j]
            S   = spreading_db(dz, fp[j])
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
    return theta_lin, freqs

# -----------------------------------------------------------------------------
# MUSICNET CSV LABEL PARSER
# -----------------------------------------------------------------------------

def csv_to_pianoroll(csv_path, start_sec, end_sec,
                     native_sr=44100,
                     fps=FRAMES_PER_S,
                     n_pitches=CLASSES_NUM,
                     begin_note=BEGIN_NOTE):
    """
    Parse MusicNet CSV label file and build binary piano roll.
    CSV columns: start_time, end_time, instrument, note,
                 start_beat, end_beat, note_value
    start_time and end_time are in SAMPLES at native_sr (44100 Hz).
    Returns Y_true: np.ndarray (T, 88) float32.
    """
    T = int(round((end_sec - start_sec) * fps))
    Y = np.zeros((T, n_pitches), dtype=np.float32)
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)   # skip header if present
        for row in reader:
            if len(row) < 4:
                continue
            try:
                start_sample = int(row[0])
                end_sample   = int(row[1])
                pitch        = int(row[3])
            except ValueError:
                continue   # header row or malformed
            note_start_s = start_sample / native_sr
            note_end_s   = end_sample   / native_sr
            t0 = int(round((note_start_s - start_sec) * fps))
            t1 = int(round((note_end_s   - start_sec) * fps))
            p  = pitch - begin_note
            if 0 <= p < n_pitches:
                t0 = max(t0, 0)
                t1 = min(t1, T)
                if t0 < t1:
                    Y[t0:t1, p] = 1.0
    return Y

# -----------------------------------------------------------------------------
# NOTE-EVENTS TO PIANO ROLL  (for Basic Pitch output)
# -----------------------------------------------------------------------------

def note_events_to_pianoroll(note_events, duration_s,
                              fps=FRAMES_PER_S,
                              n_pitches=CLASSES_NUM,
                              begin_note=BEGIN_NOTE):
    """
    Convert Basic Pitch note_events to binary piano roll.
    note_events: list of (start_s, end_s, pitch_midi, amplitude, pitch_bend)
    """
    T = int(round(duration_s * fps))
    Y = np.zeros((T, n_pitches), dtype=np.float32)
    for event in note_events:
        start_s, end_s, pitch = event[0], event[1], int(event[2])
        t0 = max(int(round(start_s * fps)), 0)
        t1 = min(int(round(end_s   * fps)), T)
        p  = pitch - begin_note
        if 0 <= p < n_pitches and t0 < t1:
            Y[t0:t1, p] = 1.0
    return Y

# -----------------------------------------------------------------------------
# METRICS
# -----------------------------------------------------------------------------

def asr_note_deletion(Y_true, Y_pred, thr=0.5):
    tb = (Y_true >= 0.5)
    pb = (Y_pred >= thr)
    if not tb.any():
        return 0.0
    return float((tb & ~pb).sum() / tb.sum())


def frame_f1(Y_true, Y_pred, thr=0.5):
    pb = (Y_pred >= thr).astype(np.float32)
    tb = (Y_true >= 0.5).astype(np.float32)
    tp = (pb * tb).sum()
    fp = (pb * (1 - tb)).sum()
    fn = ((1 - pb) * tb).sum()
    p  = tp / (tp + fp + 1e-8)
    r  = tp / (tp + fn + 1e-8)
    return float(2 * p * r / (p + r + 1e-8))


def snr_db(clean, adv):
    noise = adv - clean
    sp = np.mean(clean**2)
    np_ = np.mean(noise**2)
    return float(10.0 * np.log10(sp / np_)) if np_ > 1e-12 else 999.0

# -----------------------------------------------------------------------------
# MODEL FORWARD
# -----------------------------------------------------------------------------

def model_forward(model, audio_tensor):
    model.train()
    out = model(audio_tensor)
    return out['frame_output'] if isinstance(out, dict) else out[2]

# -----------------------------------------------------------------------------
# PGD ATTACK  (HAPA-Generic mu=0.1 or PGD-L2)
# -----------------------------------------------------------------------------

def run_attack(audio_np, method, theta_lin, src_model):
    """
    Craft adversarial perturbation on src_model (Note_pedal).
    Returns adv_audio_np.
    Note deletion target: Y_adv = 0.
    H(t,f) = 1 everywhere (no MIDI for MusicNet at attack time).
    """
    audio_t   = torch.tensor(audio_np, dtype=torch.float32, device=DEVICE)
    delta     = torch.zeros(len(audio_np), dtype=torch.float32, device=DEVICE)
    win       = torch.hann_window(N_FFT, device=DEVICE)
    th_t_full = torch.tensor(theta_lin.T, dtype=torch.float32, device=DEVICE)

    for step in range(N_STEPS):
        delta.requires_grad_(True)
        audio_adv = (audio_t + delta).clamp(-1.0, 1.0).unsqueeze(0)
        frame_out = model_forward(src_model, audio_adv)
        T_frames  = frame_out.shape[1]

        # note deletion: target is zeros
        Y_adv_t = torch.zeros(T_frames, CLASSES_NUM,
                               dtype=torch.float32, device=DEVICE)
        pred    = frame_out.squeeze(0)
        L_amt   = F.binary_cross_entropy(pred, Y_adv_t)

        if method == "hapa_generic_mu01":
            audio_sq = (audio_t + delta).clamp(-1.0, 1.0)
            Zxx      = torch.stft(audio_sq, n_fft=N_FFT, hop_length=HOP,
                                  win_length=N_FFT, window=win,
                                  return_complex=True)
            mag2     = Zxx.abs()**2
            nf = min(mag2.shape[1], th_t_full.shape[1])
            nb = min(mag2.shape[0], th_t_full.shape[0])
            L_mask = torch.clamp(mag2[:nb, :nf] - th_t_full[:nb, :nf],
                                 min=0.0).mean()
            # H=1 everywhere: structure loss = 0 (no off-harmonic penalty)
            L_total = L_amt + LAMBDA_MASK * L_mask + MU_HAPA * 0.0
        else:
            L_total = L_amt

        grad = torch.autograd.grad(L_total, delta,
                                   allow_unused=False,
                                   retain_graph=False)[0].detach()

        with torch.no_grad():
            delta = delta.detach() - ETA * grad.sign()

            if method == "hapa_generic_mu01":
                # Psychoacoustic projection
                dn = delta.cpu().numpy()
                from scipy.signal import stft as _s, istft as _i
                _, _, Zd  = _s(dn, fs=SR, nperseg=N_FFT,
                               noverlap=N_FFT - HOP, window='hann')
                mag_d = np.abs(Zd)
                ph_d  = np.angle(Zd)
                th_t  = theta_lin.T
                nf_   = min(mag_d.shape[1], th_t.shape[1])
                nb_   = min(mag_d.shape[0], th_t.shape[0])
                mc    = np.minimum(mag_d[:nb_, :nf_],
                                   np.sqrt(np.maximum(th_t[:nb_, :nf_], 0.0)))
                Zp    = mc * np.exp(1j * ph_d[:nb_, :nf_])
                if mag_d.shape[1] > nf_:
                    Zp = np.concatenate(
                        [Zp, np.zeros((Zp.shape[0],
                                       mag_d.shape[1] - nf_), dtype=complex)],
                        axis=1)
                _, dp = _i(Zp, fs=SR, nperseg=N_FFT,
                           noverlap=N_FFT - HOP, window='hann')
                dp = dp[:len(dn)]
                if len(dp) < len(dn):
                    dp = np.concatenate([dp, np.zeros(len(dn) - len(dp))])
                delta = torch.tensor(
                    np.clip(audio_np + dp, -1.0, 1.0) - audio_np,
                    dtype=torch.float32, device=DEVICE)

            elif method == "pgd_l2":
                d_norm = delta.norm(p=2)
                budget = L2_EPS * float(np.sqrt(len(audio_np)))
                if d_norm > budget:
                    delta = delta * (budget / d_norm)

            adv_np = np.clip(
                (audio_t + delta).cpu().numpy(), -1.0, 1.0)
            delta  = torch.tensor(adv_np - audio_np,
                                   dtype=torch.float32, device=DEVICE)

    return np.clip(
        (audio_t + delta.detach()).cpu().numpy(), -1.0, 1.0
    ).astype(np.float32)

# -----------------------------------------------------------------------------
# CHECKPOINT HELPERS
# -----------------------------------------------------------------------------

CKPT_LOCAL    = os.path.join(LOCAL_CKPT_DIR,    CKPT_REMOTE)
RESULTS_LOCAL = os.path.join(LOCAL_RESULTS_DIR, RESULTS_REMOTE)


def save_checkpoint(results, last_clip_idx):
    ckpt = {"last_clip_idx": last_clip_idx, "results": results}
    with open(CKPT_LOCAL, "w") as f:
        json.dump(ckpt, f)
    copy_to_project(CKPT_LOCAL, CKPT_REMOTE, remote_subdir="checkpoints")
    with open(RESULTS_LOCAL, "w") as f:
        json.dump(results, f, indent=2)
    copy_to_project(RESULTS_LOCAL, RESULTS_REMOTE, remote_subdir="results")


def load_checkpoint():
    ckpt_src = os.path.join(PROJECT_DIR, "checkpoints", CKPT_REMOTE)
    if os.path.isfile(ckpt_src):
        shutil.copy2(ckpt_src, CKPT_LOCAL)
        with open(CKPT_LOCAL) as f:
            ckpt = json.load(f)
        print(f"  [CKPT] Resuming from clip {ckpt['last_clip_idx'] + 1}")
        return ckpt["results"], ckpt["last_clip_idx"]
    print("  [CKPT] No checkpoint -- starting fresh.")
    return {}, -1

# -----------------------------------------------------------------------------
# STEP 1 — DOWNLOAD MUSICNET TEST DATA
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 1  "
      f"Downloading MusicNet test data ...")

test_data_dir   = os.path.join(LOCAL_MUSICNET, "test_data")
test_labels_dir = os.path.join(LOCAL_MUSICNET, "test_labels")
extracted_flag  = os.path.join(LOCAL_MUSICNET, ".musicnet_extracted")

if os.path.exists(extracted_flag):
    print("  Already extracted (flag found) -- skipping download.")
    # Read prefix stored during extraction
    try:
        with open(extracted_flag) as _ef:
            _flag = json.load(_ef)
        _tar_prefix = _flag.get("prefix", "") if isinstance(_flag, dict) else ""
    except Exception:
        _tar_prefix = ""
else:
    _tar_prefix = None   # will be set during extraction below
    tar_local = os.path.join(LOCAL_MUSICNET, "musicnet.tar.gz")
    if not os.path.exists(tar_local):
        print(f"  Downloading from Zenodo (~11 GB, may take 10-30 min) ...")
        print(f"  URL: {MUSICNET_URL}")
        ret = subprocess.run(
            ["wget", "-q", "--show-progress", "-O", tar_local, MUSICNET_URL],
            check=False)
        if ret.returncode != 0:
            print("[ERROR] wget failed. Check network access and retry.")
            sys.exit(1)
        print("  Download complete.")
    else:
        print("  tar.gz already on disk -- skipping download.")

    # Extract ONLY test_data/ and test_labels/ to save disk space
    print("  Extracting test_data/ and test_labels/ only ...")
    tar_prefix = ""   # detected from first member name
    with tarfile.open(tar_local, "r:gz") as tf:
        members = [m for m in tf.getmembers()
                   if ("test_data" in m.name or "test_labels" in m.name)]
        # Detect top-level prefix (e.g. "musicnet/" present in tar)
        if members:
            first_name = members[0].name
            if "/" in first_name:
                tar_prefix = first_name.split("/")[0] + "/"
        print(f"  Tar prefix detected: '{tar_prefix}'")
        print(f"  Members to extract: {len(members)}")
        for i, m in enumerate(members):
            tf.extract(m, LOCAL_MUSICNET, filter="data")
            if (i + 1) % 5 == 0 or (i + 1) == len(members):
                print(f"    {i+1}/{len(members)}", end="\r")
    print()

    # Store prefix in flag so resume runs can reconstruct paths
    with open(extracted_flag, "w") as f:
        json.dump({"prefix": tar_prefix,
                   "created": datetime.now().isoformat()}, f)
    # NOTE: tar kept on disk until verification passes (see below)
    print("  Extraction complete.")

# Reconstruct paths using detected prefix
# After extraction branch:  tar_prefix is set locally
# After skip branch:        _tar_prefix was read from flag
_prefix = locals().get("tar_prefix", None) or locals().get("_tar_prefix", "") or ""
test_data_dir   = os.path.join(LOCAL_MUSICNET, _prefix + "test_data")
test_labels_dir = os.path.join(LOCAL_MUSICNET, _prefix + "test_labels")
print(f"  test_data_dir   : {test_data_dir}")
print(f"  test_labels_dir : {test_labels_dir}")

# Verify test files are present; re-extract any missing ones from tar
wav_files = [os.path.join(test_data_dir,   f"{rid}.wav")
             for rid in MUSICNET_TEST_IDS]
csv_files = [os.path.join(test_labels_dir, f"{rid}.csv")
             for rid in MUSICNET_TEST_IDS]
missing = [p for p in wav_files + csv_files if not os.path.exists(p)]

if missing:
    print(f"  {len(missing)} file(s) missing -- attempting recovery ...")
    tar_local = os.path.join(LOCAL_MUSICNET, "musicnet.tar.gz")
    if not os.path.exists(tar_local):
        print(f"  Re-downloading tar for recovery ({MUSICNET_URL}) ...")
        ret = subprocess.run(
            ["wget", "-q", "--show-progress", "-O", tar_local, MUSICNET_URL],
            check=False)
        if ret.returncode != 0:
            print("[ERROR] Re-download failed.")
            sys.exit(1)
    # Extract only the missing members
    missing_names = set(os.path.basename(p) for p in missing)
    with tarfile.open(tar_local, "r:gz") as tf:
        members = [m for m in tf.getmembers()
                   if os.path.basename(m.name) in missing_names]
        print(f"  Extracting {len(members)} missing members ...")
        for m in members:
            tf.extract(m, LOCAL_MUSICNET, filter="data")
            print(f"    Recovered: {m.name}")
    # Re-check
    still_missing = [p for p in missing if not os.path.exists(p)]
    if still_missing:
        print(f"[ERROR] Still missing after recovery: {still_missing}")
        sys.exit(1)
    print("  Recovery complete.")

# Delete tar now that all files are verified present
tar_local = os.path.join(LOCAL_MUSICNET, "musicnet.tar.gz")
if os.path.exists(tar_local):
    os.remove(tar_local)
    print("  tar.gz removed to free disk space.")

print(f"  All {len(wav_files)} WAV + {len(csv_files)} CSV files present.")

# -----------------------------------------------------------------------------
# STEP 2 — BUILD 50-CLIP MANIFEST
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 2  Building clip manifest ...")

if os.path.exists(LOCAL_MANIFEST):
    with open(LOCAL_MANIFEST) as f:
        mn_manifest = json.load(f)
    clips = mn_manifest["clips"]
    print(f"  Loaded existing manifest: {len(clips)} clips.")
else:
    rng   = random.Random(SEED)
    clips = []

    for rid in MUSICNET_TEST_IDS:
        wav_path = os.path.join(test_data_dir, f"{rid}.wav")
        info     = sf.info(wav_path)
        dur_s    = info.frames / info.samplerate
        native_sr = info.samplerate

        if dur_s < MIN_REC_DURATION:
            print(f"  [WARN] Recording {rid} too short ({dur_s:.1f}s) -- skip.")
            continue

        max_start = dur_s - CLIP_DURATION
        starts    = sorted(rng.uniform(0, max_start)
                           for _ in range(N_CLIPS_PER_REC))

        for i, start_s in enumerate(starts):
            clips.append({
                "clip_id"   : f"mn_{rid}_{i:02d}",
                "rec_id"    : rid,
                "wav_path"  : wav_path,
                "csv_path"  : os.path.join(test_labels_dir, f"{rid}.csv"),
                "native_sr" : native_sr,
                "start_sec" : round(start_s, 3),
                "end_sec"   : round(start_s + CLIP_DURATION, 3),
                "duration_full": round(dur_s, 3),
            })

    mn_manifest = {
        "description" : "MusicNet test split 50x10s clips",
        "created"     : datetime.now().isoformat(),
        "seed"        : SEED,
        "n_clips"     : len(clips),
        "clips"       : clips,
    }
    with open(LOCAL_MANIFEST, "w") as f:
        json.dump(mn_manifest, f, indent=2)

    copy_to_project(LOCAL_MANIFEST, "musicnet_test_clips.json", remote_subdir="manifests")
    print(f"  Built manifest: {len(clips)} clips from "
          f"{len(MUSICNET_TEST_IDS)} recordings.")

# -----------------------------------------------------------------------------
# STEP 3 — LOAD SOURCE MODEL (Note_pedal)
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 3  Loading source model ...")
_pt = PianoTranscription(device=DEVICE)
src_model = _pt.model
if isinstance(src_model, torch.nn.DataParallel):
    src_model = src_model.module
src_model = src_model.to(DEVICE)
print(f"  Source model: {type(src_model).__name__}")

# -----------------------------------------------------------------------------
# STEP 4 — LOAD TARGET MODEL (Basic Pitch)
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 4  Loading target model ...")
try:
    from basic_pitch.inference import predict as bp_predict
    from basic_pitch.inference import Model as BPModel
    from basic_pitch import ICASSP_2022_MODEL_PATH
    bp_model = BPModel(ICASSP_2022_MODEL_PATH)
    print("  Target model: Basic Pitch (ICASSP 2022)")
    # Sanity check: run predict on 1 second of silence to confirm the
    # model + API call actually work before committing to the full loop.
    import numpy as _np, soundfile as _sf, tempfile as _tf_mod
    with _tf_mod.NamedTemporaryFile(suffix=".wav", delete=False) as _tmp:
        _sf.write(_tmp.name, _np.zeros(16000, dtype=_np.float32), 16000)
        _test_path = _tmp.name
    _mo, _md, _ne = bp_predict(_test_path, bp_model)
    os.unlink(_test_path)
    print(f"  Sanity check OK: predict() returned {len(_ne)} note events "
          f"for silence (expected 0 or near-0).")
    BASIC_PITCH_OK = True
except Exception as e:
    print(f"  [WARN] Basic Pitch failed to load or sanity-check: {e}")
    import traceback; traceback.print_exc()
    print("  Will run white-box evaluation only.")
    BASIC_PITCH_OK = False

# -----------------------------------------------------------------------------
# STEP 5 — CHECKPOINT
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 5  Checking checkpoint ...")
results, last_done_idx = load_checkpoint()

# -----------------------------------------------------------------------------
# STEP 6 — ATTACK LOOP
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 6  Attack loop ...")
print(f"  Clips   : {len(clips)}")
print(f"  Methods : {METHODS}")
print(f"  Target  : {TARGET}")

for clip_idx, clip in enumerate(clips):
    if clip_idx <= last_done_idx:
        continue

    clip_id   = clip["clip_id"]
    start_sec = clip["start_sec"]
    end_sec   = clip["end_sec"]

    clip_t0 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] "
          f"Clip {clip_idx+1:3d}/{len(clips)}  {clip_id}  "
          f"rec={clip['rec_id']}  {start_sec:.1f}-{end_sec:.1f}s")

    # Load audio slice
    try:
        info      = sf.info(clip["wav_path"])
        nsr       = info.samplerate
        raw, _    = sf.read(clip["wav_path"],
                             start=int(start_sec * nsr),
                             frames=int(CLIP_DURATION * nsr) + nsr,
                             dtype="float32", always_2d=True)
        audio_np  = librosa.resample(raw.mean(axis=1),
                                      orig_sr=nsr, target_sr=SR)
        audio_np  = audio_np[:int(CLIP_DURATION * SR)].astype(np.float32)
    except Exception as e:
        print(f"  [WARN] Audio load failed: {e} -- skipping.")
        continue

    # Ground-truth piano roll from CSV labels
    try:
        Y_true_np = csv_to_pianoroll(clip["csv_path"], start_sec, end_sec,
                                      native_sr=clip["native_sr"])
    except Exception as e:
        print(f"  [WARN] CSV parse failed: {e} -- using empty Y_true.")
        Y_true_np = np.zeros((int(CLIP_DURATION * FRAMES_PER_S), 88),
                              dtype=np.float32)

    # Compute theta once per clip
    theta_lin, _ = compute_theta(audio_np)

    # Evaluate clean white-box (Note_pedal) and black-box (Basic Pitch)
    src_model.eval()
    with torch.no_grad():
        out_cln = src_model(
            torch.tensor(audio_np, device=DEVICE).unsqueeze(0))
        p_cln_wb = (out_cln['frame_output'] if isinstance(out_cln, dict)
                    else out_cln[2]).squeeze(0).cpu().numpy()

    asr_cln_wb = asr_note_deletion(
        Y_true_np[:min(len(Y_true_np), len(p_cln_wb))],
        p_cln_wb[:min(len(Y_true_np), len(p_cln_wb))])

    clip_results = {}
    for method in METHODS:
        run_key = f"{clip_id}__{method}__{TARGET}"
        print(f"    [{datetime.now().strftime('%H:%M:%S')}] "
              f"{method:22s}  ", end="", flush=True)

        t_run = time.time()
        try:
            adv_audio = run_attack(audio_np, method, theta_lin, src_model)
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        # White-box eval (Note_pedal on adv_audio)
        src_model.eval()
        with torch.no_grad():
            out_adv = src_model(
                torch.tensor(adv_audio, device=DEVICE).unsqueeze(0))
            p_adv_wb = (out_adv['frame_output'] if isinstance(out_adv, dict)
                        else out_adv[2]).squeeze(0).cpu().numpy()

        T_min    = min(len(Y_true_np), len(p_adv_wb))
        asr_wb   = asr_note_deletion(Y_true_np[:T_min], p_adv_wb[:T_min])
        f1_cln   = frame_f1(Y_true_np[:T_min], p_cln_wb[:T_min])
        f1_adv   = frame_f1(Y_true_np[:T_min], p_adv_wb[:T_min])
        snr      = snr_db(audio_np, adv_audio)

        # Black-box eval (Basic Pitch on adv_audio)
        asr_bb = None
        if BASIC_PITCH_OK:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".wav",
                                                 delete=False) as tmp:
                    sf.write(tmp.name, adv_audio, SR)
                    tmp_path = tmp.name
                _, _, note_events = bp_predict(tmp_path, bp_model)
                os.unlink(tmp_path)
                p_adv_bb = note_events_to_pianoroll(note_events, CLIP_DURATION)
                T_bb     = min(len(Y_true_np), len(p_adv_bb))
                asr_bb   = asr_note_deletion(Y_true_np[:T_bb],
                                              p_adv_bb[:T_bb])
            except Exception as e:
                print(f"[BP_WARN] {e}  ", end="")
                asr_bb = None

        metrics = {
            "method"       : method,
            "target"       : TARGET,
            "clip_id"      : clip_id,
            "rec_id"       : clip["rec_id"],
            "clip_idx"     : clip_idx,
            "frame_f1_clean": round(f1_cln, 4),
            "frame_f1_adv" : round(f1_adv,  4),
            "delta_f1"     : round(f1_cln - f1_adv, 4),
            "asr_wb_pct"   : round(asr_wb  * 100, 2),
            "asr_bb_pct"   : round(asr_bb  * 100, 2) if asr_bb is not None
                             else None,
            "snr_db"       : round(snr, 2),
            "run_time_s"   : round(time.time() - t_run, 1),
        }

        bb_str = (f"BB_ASR:{metrics['asr_bb_pct']:5.1f}%"
                  if metrics['asr_bb_pct'] is not None else "BB_ASR:N/A   ")
        print(f"WB_ASR:{asr_wb*100:5.1f}%  {bb_str}  "
              f"SNR:{snr:6.1f}dB  ({metrics['run_time_s']:.0f}s)")

        clip_results[run_key] = metrics

    results.update(clip_results)

    if (clip_idx + 1) % CHECKPOINT_EVERY == 0 or \
            clip_idx == len(clips) - 1:
        print(f"  [CKPT] Saving at clip {clip_idx} ...")
        save_checkpoint(results, clip_idx)

    print(f"  Clip done in {time.time()-clip_t0:.0f}s  "
          f"(total: {time.strftime('%H:%M:%S',time.gmtime(time.time()-T_START))})")

# -----------------------------------------------------------------------------
# STEP 7 — BUILD TRANSFER TABLE
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 7  Building transfer table ...")

records = list(results.values())

transfer_table = {
    "title"  : "Experiment 3 — Black-box transfer ASR on MusicNet (50 clips)",
    "description": (
        "White-box source: Note_pedal CRNN. "
        "Black-box target: Basic Pitch (ICASSP 2022). "
        "note_deletion target. "
        "asr_wb = ASR on source model; asr_bb = transfer ASR on target model."
    ),
    "rows"   : [],
}

for method in METHODS:
    recs = [r for r in records if r["method"] == method]
    if not recs:
        continue
    wb   = [r["asr_wb_pct"] for r in recs]
    bb   = [r["asr_bb_pct"] for r in recs if r["asr_bb_pct"] is not None]
    snrs = [r["snr_db"]     for r in recs]
    df1s = [r["delta_f1"]   for r in recs]
    transfer_table["rows"].append({
        "method"        : method,
        "n"             : len(recs),
        "asr_wb_mean"   : round(float(np.mean(wb)),   2),
        "asr_wb_std"    : round(float(np.std(wb)),    2),
        "asr_bb_mean"   : round(float(np.mean(bb)),   2) if bb else None,
        "asr_bb_std"    : round(float(np.std(bb)),    2) if bb else None,
        "transfer_rate" : round(float(np.mean(bb) / np.mean(wb))
                                if bb and np.mean(wb) > 0 else 0.0, 3),
        "delta_f1_mean" : round(float(np.mean(df1s)), 4),
        "snr_db_mean"   : round(float(np.mean(snrs)), 2),
    })

print(f"\n  {'Method':25s} {'WB_ASR%':>9s} {'BB_ASR%':>9s} "
      f"{'Transfer':>9s} {'SNR':>7s}")
print("  " + "-"*65)
for row in transfer_table["rows"]:
    bb_str = (f"{row['asr_bb_mean']:9.2f}" if row['asr_bb_mean'] is not None
              else f"{'N/A':>9s}")
    tr_str = (f"{row['transfer_rate']:9.3f}" if row['transfer_rate'] else
              f"{'N/A':>9s}")
    print(f"  {row['method']:25s} {row['asr_wb_mean']:9.2f} "
          f"{bb_str} {tr_str} {row['snr_db_mean']:7.2f}")

table_local = os.path.join(LOCAL_RESULTS_DIR, TABLE_REMOTE)
with open(table_local, "w") as f:
    json.dump(transfer_table, f, indent=2)

# -----------------------------------------------------------------------------
# STEP 8 — UPLOAD + SUMMARY
# -----------------------------------------------------------------------------
save_checkpoint(results, len(clips) - 1)
copy_to_project(table_local, TABLE_REMOTE, remote_subdir="results")

T_END       = time.time()
elapsed_s   = round(T_END - T_START, 2)
elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_s))

summary = {
    "program"          : "06_e3_transfer_musicnet.py",
    "version"          : "1.3",
    "start_time"       : datetime.fromtimestamp(T_START).isoformat(),
    "end_time"         : datetime.fromtimestamp(T_END).isoformat(),
    "elapsed_seconds"  : elapsed_s,
    "elapsed_hms"      : elapsed_str,
    "n_clips"          : len(clips),
    "n_methods"        : len(METHODS),
    "n_runs"           : len(results),
    "basic_pitch_ok"   : BASIC_PITCH_OK,
}
summary_path = os.path.join(LOCAL_LOGS_DIR, "06_e3_run_summary.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
copy_to_project(summary_path, "06_e3_run_summary.json", remote_subdir="logs")

print(f"\n{'='*65}")
print(f"  06_e3_transfer_musicnet.py  v1.3  COMPLETE")
print(f"  Start   : {datetime.fromtimestamp(T_START).strftime('%H:%M:%S')}")
print(f"  End     : {datetime.fromtimestamp(T_END).strftime('%H:%M:%S')}")
print(f"  Elapsed : {elapsed_str}")
print(f"  Runs    : {len(results)}")
print(f"  Table   : {PROJECT_DIR}/results/{TABLE_REMOTE}")
print(f"{'='*65}\n")