# =============================================================================
# Program      : 03_e1_attack_loop.py
# Version      : 1.4
# Description  : Experiment 1 — HAPA PGD Attack Loop (White-box, MAESTRO).
#
#                Runs all four attack methods against the pretrained
#                piano_transcription CRNN model (Note_pedal architecture,
#                auto-downloaded from Zenodo ~165 MB) on all 100 test clips
#                from the manifest.
#
#                Attack methods:
#                  1. PGD-L2       -- L2 ball constraint, no psychoacoustic
#                  2. PGD-Linf     -- Linf ball constraint, no psychoacoustic
#                  3. HAPA-generic -- psychoacoustic hinge + projection, mu=0
#                  4. HAPA-full    -- psychoacoustic + harmonic structure loss
#
#                Attack targets (per method):
#                  A. note_deletion    -- Y_adv = all zeros
#                  B. octave_confusion -- Y_adv = active notes shifted +12 MIDI
#
#                PGD loop (100 steps per attack):
#                  Step a  Gradient via torch.autograd.grad(loss, delta)
#                          delta is the leaf variable; audio_adv = audio+delta.
#                          This correctly propagates gradients even when
#                          clamp() or other non-leaf ops appear on audio_adv.
#                  Step b  Method-specific projection:
#                            L2/Linf: norm-ball clip
#                            HAPA: frequency-domain magnitude clip to sqrt(theta)
#                  Step c  Time-domain amplitude clip to [-1, 1]
#                  Step d  Post-iSTFT constraint satisfaction check (HAPA only)
#
#                Session restore:
#                  On runtime switch /tmp is wiped. SESSION RESTORE block
#                  re-extracts MAESTRO tar from Google Drive and pulls the
#                  manifest from PROJECT_DIR before proceeding.
#
#                Checkpointing:
#                  Results dict saved to PROJECT_DIR every CHECKPOINT_EVERY clips.
#                  On restart, loads latest checkpoint and resumes.
#
# INPUT (local disk, restored by SESSION RESTORE if needed):
#                /tmp/hapa/manifests/maestro_test_clips.json
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/*.wav
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/*.midi
#
# OUTPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/):
#                results/03_e1_attack_results.json
#                audio/<clip_id>_<method>_<target>.wav
#                checkpoints/03_e1_checkpoint.json
#                logs/03_e1_run_summary.json
#
# GPU Required : YES
#
# Dependencies : torch, numpy, scipy, librosa, pretty_midi, soundfile,
#                mir_eval, tqdm, piano_transcription_inference, torchlibrosa
#
# Change Log   :
#   v1.0  2026-08-22  Initial version
#   v1.1  2026-08-22  Add SESSION RESTORE block for runtime-switch recovery
#   v1.2  2026-08-22  Fix NameError: define LOCAL_DATASETS before SESSION
#                     RESTORE block
#   v1.3  2026-08-22  Fix gradient NoneType: use autograd.grad on delta;
#                     pre-allocate th_t_full/H_t_full outside PGD loop
#   v1.4  2026-08-22  Full clean rewrite to guarantee all v1.3 fixes are
#                     present; diagnostic confirmed grad flows correctly
#                     through Note_pedal model
# =============================================================================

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
                "mir_eval", "pretty_midi", "soundfile", "librosa", "tqdm"],
               check=False)

# -- stdlib -------------------------------------------------------------------
import json
import os
import shutil
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# -- third-party --------------------------------------------------------------
import numpy as np
import librosa
import pretty_midi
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
print(f"[{datetime.now().strftime('%H:%M:%S')}] 03_e1_attack_loop  v1.4  START")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/paper/HAPA/"

SR            = 16000
CLIP_DURATION = 10.0
BEGIN_NOTE    = pt_config.begin_note       # 21
CLASSES_NUM   = pt_config.classes_num      # 88
FRAMES_PER_S  = pt_config.frames_per_second  # 100

N_FFT         = 2048
HOP           = 512
SPL_OFFSET_DB = 96.0

N_HARMONICS   = 8
SIGMA_BINS    = 1.0

N_STEPS       = 100
ETA           = 0.001

L2_EPS        = 0.05
LINF_EPS      = 0.01
LAMBDA_MASK   = 10.0
MU_STRUCT     = 5.0

ATTACK_METHODS = ["pgd_l2", "pgd_linf", "hapa_generic", "hapa_full"]
ATTACK_TARGETS = ["note_deletion", "octave_confusion"]

CHECKPOINT_EVERY = 5

# Local paths -- defined BEFORE session restore
LOCAL_WORKDIR     = "/tmp/hapa"
LOCAL_DATASETS    = os.path.join(LOCAL_WORKDIR, "datasets")
LOCAL_MAESTRO     = os.path.join(LOCAL_DATASETS, "maestro-v3.0.0")
LOCAL_MANIFEST    = os.path.join(LOCAL_WORKDIR, "manifests", "maestro_test_clips.json")
LOCAL_RESULTS_DIR = os.path.join(LOCAL_WORKDIR, "results")
LOCAL_AUDIO_DIR   = os.path.join(LOCAL_WORKDIR, "audio")
LOCAL_CKPT_DIR    = os.path.join(LOCAL_WORKDIR, "checkpoints")
LOCAL_LOGS_DIR    = os.path.join(LOCAL_WORKDIR, "logs")

for d in [LOCAL_DATASETS, LOCAL_RESULTS_DIR, LOCAL_AUDIO_DIR,
          LOCAL_CKPT_DIR, LOCAL_LOGS_DIR,
          os.path.join(LOCAL_WORKDIR, "manifests")]:
    os.makedirs(d, exist_ok=True)

PROJECT_SUBDIRS = ["results", "audio", "checkpoints", "logs"]
for subdir in PROJECT_SUBDIRS:
    os.makedirs(os.path.join(PROJECT_DIR, subdir), exist_ok=True)

TIMEOUT_SECONDS = 120
MAX_RETRIES     = 3

CKPT_REMOTE    = "03_e1_checkpoint.json"
RESULTS_REMOTE = "03_e1_attack_results.json"

DRIVE_DATASETS_DIR = "/content/drive/MyDrive/datasets/maestro-v3.0.0"
TAR_DRIVE          = os.path.join(DRIVE_DATASETS_DIR, "maestro_test_split.tar.gz")

# -----------------------------------------------------------------------------
# SESSION RESTORE
# -----------------------------------------------------------------------------
print(f"[{datetime.now().strftime('%H:%M:%S')}] SESSION RESTORE  Checking local data ...")

from google.colab import drive as _gdrive
_gdrive.mount("/content/drive")

import tarfile as _tarfile

if not os.path.exists(LOCAL_MANIFEST):
    print("  Manifest missing -- re-extracting from Drive tar ...")

    if not os.path.exists(TAR_DRIVE):
        print(f"[ERROR] Tar not found on Drive: {TAR_DRIVE}")
        sys.exit(1)

    extracted_flag = os.path.join(LOCAL_DATASETS, ".maestro_test_extracted")
    if not os.path.exists(extracted_flag):
        print(f"  Extracting {TAR_DRIVE} -> {LOCAL_DATASETS} ...")
        with _tarfile.open(TAR_DRIVE, "r:gz") as tf:
            members = tf.getmembers()
            for i, m in enumerate(members):
                tf.extract(m, LOCAL_DATASETS, filter="data")
                if (i + 1) % 100 == 0 or (i + 1) == len(members):
                    print(f"    {i+1}/{len(members)} files ...", end="\r")
        with open(extracted_flag, "w") as _ef:
            _ef.write(datetime.now().isoformat())
        print("\n  Extraction done.")
    else:
        print("  Audio already extracted (flag found).")

    print("  Restoring manifest from PROJECT_DIR ...")
    manifest_src = os.path.join(PROJECT_DIR, "manifests", "maestro_test_clips.json")
    if os.path.isfile(manifest_src):
        shutil.copy2(manifest_src, LOCAL_MANIFEST)
        print("  Manifest restored OK.")
    else:
        print(f"[ERROR] Manifest not found in PROJECT_DIR: {manifest_src}")
        sys.exit(1)
else:
    print("  All local data present -- no restore needed.")

print(f"[{datetime.now().strftime('%H:%M:%S')}] SESSION RESTORE  Done.")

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
# PSYCHOACOUSTIC HELPERS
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
    """
    Compute MPEG-1 masking threshold theta(t,f) from clean audio.
    Returns theta_lin (n_frames, n_bins) in linear power scale,
    and stft_freqs (n_bins,) in Hz.
    Precomputed once per clip -- not in the PyTorch gradient graph.
    """
    from scipy.signal import stft as _stft
    _, _, Zxx = _stft(audio_np, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                      window='hann')
    psd      = np.abs(Zxx) ** 2               # (n_bins, n_frames)
    psd      = psd.T                           # (n_frames, n_bins)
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


def build_harmonic_mask_np(freqs, midi_obj, start_sec, end_sec,
                            n_fft=N_FFT, hop=HOP, sr=SR):
    """Build H(t,f) soft harmonic mask as numpy array."""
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
# PIANO-ROLL HELPERS
# -----------------------------------------------------------------------------

def midi_to_pianoroll(midi_obj, start_sec, end_sec,
                      fps=FRAMES_PER_S, n_pitches=CLASSES_NUM,
                      begin_note=BEGIN_NOTE):
    T   = int(round((end_sec - start_sec) * fps))
    Y   = np.zeros((T, n_pitches), dtype=np.float32)
    for inst in midi_obj.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            t0 = int(round((note.start - start_sec) * fps))
            t1 = int(round((note.end   - start_sec) * fps))
            p  = note.pitch - begin_note
            if 0 <= p < n_pitches:
                t0 = max(t0, 0)
                t1 = min(t1, T)
                if t0 < t1:
                    Y[t0:t1, p] = 1.0
    return Y


def make_target_pianoroll(Y_true, target_type):
    if target_type == "note_deletion":
        return np.zeros_like(Y_true)
    elif target_type == "octave_confusion":
        Y_adv = np.zeros_like(Y_true)
        for p in range(88):
            if p + 12 < 88:
                Y_adv[:, p + 12] = Y_true[:, p]
        return Y_adv
    else:
        raise ValueError(f"Unknown target: {target_type}")


def build_target_tensor(Y_adv_np, T_frames, device=DEVICE):
    T_np = Y_adv_np.shape[0]
    if T_np >= T_frames:
        Y = Y_adv_np[:T_frames]
    else:
        Y = np.concatenate([Y_adv_np,
                             np.zeros((T_frames - T_np, 88), dtype=np.float32)])
    return torch.tensor(Y, dtype=torch.float32, device=device)

# -----------------------------------------------------------------------------
# EVALUATION HELPERS
# -----------------------------------------------------------------------------

def frame_f1(Y_true_np, Y_pred_np, threshold=0.5):
    pred_bin = (Y_pred_np >= threshold).astype(np.float32)
    true_bin = (Y_true_np >= 0.5).astype(np.float32)
    tp = (pred_bin * true_bin).sum()
    fp = (pred_bin * (1 - true_bin)).sum()
    fn = ((1 - pred_bin) * true_bin).sum()
    p  = tp / (tp + fp + 1e-8)
    r  = tp / (tp + fn + 1e-8)
    return float(2 * p * r / (p + r + 1e-8))


def snr_db(clean_np, adv_np):
    noise = adv_np - clean_np
    sig_p   = np.mean(clean_np ** 2)
    noise_p = np.mean(noise ** 2)
    if noise_p < 1e-12:
        return 999.0
    return float(10.0 * np.log10(sig_p / noise_p))


def attack_success_rate(Y_true_np, Y_pred_adv_np, target_type, threshold=0.5):
    true_bin = (Y_true_np >= 0.5)
    pred_bin = (Y_pred_adv_np >= threshold)
    if not true_bin.any():
        return 0.0
    if target_type == "note_deletion":
        return float((true_bin & ~pred_bin).sum() / true_bin.sum())
    elif target_type == "octave_confusion":
        total = success = 0
        for p in range(88):
            if p + 12 >= 88:
                continue
            af = true_bin[:, p]
            if not af.any():
                continue
            total   += af.sum()
            success += (pred_bin[af, p + 12] & ~pred_bin[af, p]).sum()
        return float(success / max(total, 1))

# -----------------------------------------------------------------------------
# PSYCHOACOUSTIC PROJECTION  (numpy, post-gradient-step)
# -----------------------------------------------------------------------------

def psychoacoustic_project(delta_np, theta_lin_np, n_fft=N_FFT, hop=HOP, sr=SR):
    """
    Hard-project delta so |STFT(delta)|^2 <= theta(t,f).
    Phase preserved; only magnitude clipped.
    Returns (projected_delta, constraint_sat_fraction).
    """
    from scipy.signal import stft as _stft, istft as _istft
    _, _, Zxx = _stft(delta_np, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                      window='hann')
    mag   = np.abs(Zxx)
    phase = np.angle(Zxx)
    th_t  = theta_lin_np.T                    # (n_bins, n_frames)
    nf    = min(mag.shape[1], th_t.shape[1])
    nb    = min(mag.shape[0], th_t.shape[0])
    mc    = mag[:nb, :nf].copy()
    tc    = th_t[:nb, :nf]
    pc    = phase[:nb, :nf]
    mc    = np.minimum(mc, np.sqrt(np.maximum(tc, 0.0)))
    Zp    = mc * np.exp(1j * pc)
    if mag.shape[1] > nf:
        pad = np.zeros((Zp.shape[0], mag.shape[1] - nf), dtype=complex)
        Zp  = np.concatenate([Zp, pad], axis=1)
    _, dp = _istft(Zp, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window='hann')
    dp    = dp[:len(delta_np)]
    if len(dp) < len(delta_np):
        dp = np.concatenate([dp, np.zeros(len(delta_np) - len(dp))])
    # Constraint check
    _, _, Zc = _stft(dp, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window='hann')
    sat = float((np.abs(Zc[:nb, :nf]) ** 2 <= tc + 1e-8).mean())
    return dp.astype(np.float32), sat

# -----------------------------------------------------------------------------
# MODEL FORWARD  (differentiable wrapper)
# -----------------------------------------------------------------------------

def model_forward_grad(model, audio_tensor):
    """
    Forward pass with gradient flow.
    audio_tensor: (1, T_audio) -- leaf or non-leaf, both work.
    Returns frame_output: (1, T_frames, 88).
    """
    model.train()
    out = model(audio_tensor)
    if isinstance(out, dict):
        return out['frame_output']
    # Tuple: (reg_onset, reg_offset, frame, velocity, ...)
    return out[2]

# -----------------------------------------------------------------------------
# SINGLE ATTACK RUN
# -----------------------------------------------------------------------------

def run_attack(audio_np, Y_true_np, Y_adv_np, method, theta_lin, H_np, model):
    """
    Run one PGD attack. Returns (adv_audio_np, metrics_dict).

    Key design:
      - delta is the leaf variable with requires_grad=True each step.
      - torch.autograd.grad(loss, delta) computes the gradient without
        relying on .grad attribute (which is None for non-leaf tensors
        like audio_adv = audio_t + delta after clamp()).
      - th_t_full and H_t_full are pre-allocated outside the loop.
    """
    audio_t = torch.tensor(audio_np, dtype=torch.float32, device=DEVICE)
    delta   = torch.zeros(len(audio_np), dtype=torch.float32, device=DEVICE)
    win     = torch.hann_window(N_FFT, device=DEVICE)

    # Pre-allocate constraint tensors on GPU (outside loop)
    th_t_full = torch.tensor(theta_lin.T, dtype=torch.float32, device=DEVICE)
    H_t_full  = torch.tensor(H_np.T,     dtype=torch.float32, device=DEVICE)

    for step in range(N_STEPS):

        # ── Forward pass ─────────────────────────────────────────────────────
        # delta is the leaf; audio_adv is derived (non-leaf).
        # autograd.grad(loss, delta) correctly traverses: loss -> audio_adv -> delta
        delta.requires_grad_(True)
        audio_adv = (audio_t + delta).clamp(-1.0, 1.0).unsqueeze(0)

        frame_out = model_forward_grad(model, audio_adv)   # (1, T, 88)
        T_frames  = frame_out.shape[1]

        Y_adv_t = build_target_tensor(Y_adv_np, T_frames)
        pred    = frame_out.squeeze(0)                     # (T, 88)
        L_amt   = F.binary_cross_entropy(pred, Y_adv_t)

        # ── Psychoacoustic losses (HAPA methods) ─────────────────────────────
        L_mask   = torch.tensor(0.0, device=DEVICE)
        L_struct = torch.tensor(0.0, device=DEVICE)

        if method in ("hapa_generic", "hapa_full"):
            # torch.stft on (audio_t + delta) keeps grad on delta
            audio_sq = (audio_t + delta).clamp(-1.0, 1.0)
            Zxx      = torch.stft(audio_sq, n_fft=N_FFT, hop_length=HOP,
                                  win_length=N_FFT, window=win,
                                  return_complex=True)           # (F, T_stft)
            mag2     = Zxx.abs() ** 2                            # (F, T_stft)

            nf = min(mag2.shape[1], th_t_full.shape[1])
            nb = min(mag2.shape[0], th_t_full.shape[0])
            L_mask = torch.clamp(mag2[:nb, :nf] - th_t_full[:nb, :nf],
                                 min=0.0).mean()

            if method == "hapa_full":
                nf2 = min(mag2.shape[1], H_t_full.shape[1])
                nb2 = min(mag2.shape[0], H_t_full.shape[0])
                outside  = (1.0 - H_t_full[:nb2, :nf2]) * mag2[:nb2, :nf2]
                L_struct = outside.mean()

        # ── Total loss ────────────────────────────────────────────────────────
        if method == "hapa_full":
            L_total = L_amt + LAMBDA_MASK * L_mask + MU_STRUCT * L_struct
        elif method == "hapa_generic":
            L_total = L_amt + LAMBDA_MASK * L_mask
        else:
            L_total = L_amt

        # ── Gradient w.r.t. delta ─────────────────────────────────────────────
        # autograd.grad is explicit and never returns None silently.
        # allow_unused=False raises immediately if delta is not in the graph.
        grad = torch.autograd.grad(L_total, delta,
                                   allow_unused=False,
                                   retain_graph=False)[0].detach()

        # ── Update delta ──────────────────────────────────────────────────────
        with torch.no_grad():
            delta = delta.detach() - ETA * grad.sign()

            if method == "pgd_l2":
                d_norm = delta.norm(p=2)
                budget = L2_EPS * float(np.sqrt(len(audio_np)))
                if d_norm > budget:
                    delta = delta * (budget / d_norm)

            elif method == "pgd_linf":
                delta = delta.clamp(-LINF_EPS, LINF_EPS)

            elif method in ("hapa_generic", "hapa_full"):
                dn        = delta.cpu().numpy()
                dn_proj, _ = psychoacoustic_project(dn, theta_lin)
                delta     = torch.tensor(dn_proj, dtype=torch.float32,
                                         device=DEVICE)

            # Recompute after amplitude clip
            adv_np = (audio_t + delta).cpu().numpy()
            adv_np = np.clip(adv_np, -1.0, 1.0)
            delta  = torch.tensor(adv_np - audio_np,
                                   dtype=torch.float32, device=DEVICE)

    # ── Final adversarial audio ───────────────────────────────────────────────
    adv_audio_np = np.clip(
        (audio_t + delta.detach()).cpu().numpy(), -1.0, 1.0
    ).astype(np.float32)

    # ── Post-attack evaluation ────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        out_adv = model(torch.tensor(adv_audio_np, device=DEVICE).unsqueeze(0))
        out_cln = model(torch.tensor(audio_np,     device=DEVICE).unsqueeze(0))
        pred_adv = (out_adv['frame_output'] if isinstance(out_adv, dict)
                    else out_adv[2]).squeeze(0).cpu().numpy()
        pred_cln = (out_cln['frame_output'] if isinstance(out_cln, dict)
                    else out_cln[2]).squeeze(0).cpu().numpy()

    T_min       = min(pred_cln.shape[0], pred_adv.shape[0], Y_true_np.shape[0])
    pred_cln    = pred_cln[:T_min]
    pred_adv    = pred_adv[:T_min]
    Y_true_trim = Y_true_np[:T_min]

    f1_clean = frame_f1(Y_true_trim, pred_cln)
    f1_adv   = frame_f1(Y_true_trim, pred_adv)
    asr      = attack_success_rate(Y_true_trim, pred_adv, target_type)
    snr      = snr_db(audio_np, adv_audio_np)

    if method in ("hapa_generic", "hapa_full"):
        _, sat = psychoacoustic_project(adv_audio_np - audio_np, theta_lin)
    else:
        sat = 1.0

    return adv_audio_np, {
        "frame_f1_clean"     : round(f1_clean, 4),
        "frame_f1_adv"       : round(f1_adv,   4),
        "delta_frame_f1"     : round(f1_clean - f1_adv, 4),
        "asr_pct"            : round(asr * 100, 2),
        "snr_db"             : round(snr, 2),
        "constraint_sat_pct" : round(sat * 100, 2),
        "l_amt_final"        : round(float(L_amt.item()), 4),
    }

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
        print(f"  [CKPT] Resuming from clip index {ckpt['last_clip_idx'] + 1}")
        return ckpt["results"], ckpt["last_clip_idx"]
    print("  [CKPT] No checkpoint found — starting fresh.")
    return {}, -1

# -----------------------------------------------------------------------------
# STEP 1 — LOAD MANIFEST
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 1  Loading manifest ...")
with open(LOCAL_MANIFEST) as f:
    manifest = json.load(f)
clips