# =============================================================================
# Program      : 05_e2_ablation_sweep.py
# Version      : 1.0
# Description  : Experiment 2 — Harmonic Structure Loss Ablation (mu sweep).
#
#                Runs HAPA with mu=0.1 and mu=1.0 on the same 100 MAESTRO
#                test clips as script 03, note_deletion target only.
#                Combined with mu=0 (hapa_generic) and mu=5 (hapa_full)
#                from script 03, this gives a 4-point Pareto curve of
#                attack effectiveness vs perceptual distortion.
#
#                The full ablation table (mu=0, 0.1, 1.0, 5.0) is assembled
#                in Step 5 by merging with the script 03 results JSON.
#
#                Step 1  SESSION RESTORE + manifest load
#                Step 2  Load model (cached checkpoint, no re-download)
#                Step 3  Load checkpoint (resume support)
#                Step 4  Attack loop: 2 mu values x 100 clips x note_deletion
#                Step 5  Merge with script 03 results; build ablation table
#                Step 6  Upload all outputs to PROJECT_DIR
#
# INPUT (local disk / PROJECT_DIR):
#                /tmp/hapa/manifests/maestro_test_clips.json
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/*.wav
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/*.midi
#                PROJECT_DIR results/03_e1_attack_results.json  (for mu=0 and mu=5)
#
# OUTPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/):
#                results/05_e2_ablation_results.json   (mu=0.1 and mu=1.0)
#                results/05_e2_ablation_table.json     (merged 4-point table)
#                checkpoints/05_e2_checkpoint.json
#                logs/05_e2_run_summary.json
#
# GPU Required : YES
#
# Dependencies : torch, numpy, scipy, librosa, pretty_midi, soundfile, tqdm,
#                piano_transcription_inference, torchlibrosa
#
# Change Log   :
#   v1.0  2026-08-23  Initial version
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
                "pretty_midi", "soundfile", "librosa", "tqdm"], check=False)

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
print(f"[{datetime.now().strftime('%H:%M:%S')}] 05_e2_ablation_sweep  v1.0  START")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/paper/HAPA/"

SR            = 16000
CLIP_DURATION = 10.0
BEGIN_NOTE    = pt_config.begin_note
CLASSES_NUM   = pt_config.classes_num
FRAMES_PER_S  = pt_config.frames_per_second

N_FFT         = 2048
HOP           = 512
SPL_OFFSET_DB = 96.0
N_HARMONICS   = 8
SIGMA_BINS    = 1.0

N_STEPS       = 100
ETA           = 0.001
LAMBDA_MASK   = 10.0   # fixed; only mu varies

# The two NEW mu values; mu=0 and mu=5 come from script 03
MU_VALUES     = [0.1, 1.0]
TARGET        = "note_deletion"   # ablation on primary target only

CHECKPOINT_EVERY = 5

LOCAL_WORKDIR     = "/tmp/hapa"
LOCAL_DATASETS    = os.path.join(LOCAL_WORKDIR, "datasets")
LOCAL_MAESTRO     = os.path.join(LOCAL_DATASETS, "maestro-v3.0.0")
LOCAL_MANIFEST    = os.path.join(LOCAL_WORKDIR, "manifests",
                                  "maestro_test_clips.json")
LOCAL_RESULTS_DIR = os.path.join(LOCAL_WORKDIR, "results")
LOCAL_CKPT_DIR    = os.path.join(LOCAL_WORKDIR, "checkpoints")
LOCAL_LOGS_DIR    = os.path.join(LOCAL_WORKDIR, "logs")

for d in [LOCAL_RESULTS_DIR, LOCAL_CKPT_DIR, LOCAL_LOGS_DIR,
          os.path.join(LOCAL_WORKDIR, "manifests")]:
    os.makedirs(d, exist_ok=True)

PROJECT_SUBDIRS = ["results", "checkpoints", "logs"]
for subdir in PROJECT_SUBDIRS:
    os.makedirs(os.path.join(PROJECT_DIR, subdir), exist_ok=True)

TIMEOUT_SECONDS = 120
MAX_RETRIES     = 3

CKPT_REMOTE    = "05_e2_checkpoint.json"
RESULTS_REMOTE = "05_e2_ablation_results.json"
TABLE_REMOTE   = "05_e2_ablation_table.json"
EXP1_REMOTE    = "03_e1_attack_results.json"

DRIVE_DATASETS_DIR = "/content/drive/MyDrive/datasets/maestro-v3.0.0"
TAR_DRIVE          = os.path.join(DRIVE_DATASETS_DIR,
                                   "maestro_test_split.tar.gz")

# -----------------------------------------------------------------------------
# SESSION RESTORE
# -----------------------------------------------------------------------------
print(f"[{datetime.now().strftime('%H:%M:%S')}] SESSION RESTORE ...")

from google.colab import drive as _gdrive
_gdrive.mount("/content/drive")

import tarfile as _tarfile

if not os.path.exists(LOCAL_MANIFEST):
    print("  Manifest missing -- re-extracting ...")
    extracted_flag = os.path.join(LOCAL_DATASETS, ".maestro_test_extracted")
    if not os.path.exists(extracted_flag):
        with _tarfile.open(TAR_DRIVE, "r:gz") as tf:
            for m in tf.getmembers():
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
    print("  Local data present.")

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
# PSYCHOACOUSTIC + HARMONIC MASK  (identical to scripts 03/04)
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


def build_harmonic_mask_np(freqs, midi_obj, start_sec, end_sec,
                            n_fft=N_FFT, hop=HOP, sr=SR):
    clip_dur = end_sec - start_sec
    n_frames = int(np.ceil(clip_dur * sr / hop)) + 1
    bw       = freqs[1] - freqs[0]
    sigma_hz = bw * SIGMA_BINS
    H        = np.zeros((n_frames, len(freqs)), dtype=np.float32)
    ft       = librosa.frames_to_time(np.arange(n_frames),
                                       sr=sr, hop_length=hop, n_fft=n_fft)
    for t, at in enumerate(ft + start_sec):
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
                H[t] += np.exp(-0.5 * ((freqs - fh) / sigma_hz)**2)
    return np.clip(H, 0.0, 1.0)

# -----------------------------------------------------------------------------
# PIANO-ROLL HELPERS
# -----------------------------------------------------------------------------

def midi_to_pianoroll(midi_obj, start_sec, end_sec):
    T = int(round((end_sec - start_sec) * FRAMES_PER_S))
    Y = np.zeros((T, CLASSES_NUM), dtype=np.float32)
    for inst in midi_obj.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            t0 = max(int(round((note.start - start_sec) * FRAMES_PER_S)), 0)
            t1 = min(int(round((note.end   - start_sec) * FRAMES_PER_S)), T)
            p  = note.pitch - BEGIN_NOTE
            if 0 <= p < CLASSES_NUM and t0 < t1:
                Y[t0:t1, p] = 1.0
    return Y


def build_target_tensor(Y_np, T_frames):
    T_np = Y_np.shape[0]
    if T_np >= T_frames:
        Y = Y_np[:T_frames]
    else:
        Y = np.concatenate([Y_np,
                             np.zeros((T_frames - T_np, 88),
                                       dtype=np.float32)])
    return torch.tensor(Y, dtype=torch.float32, device=DEVICE)

# -----------------------------------------------------------------------------
# METRICS
# -----------------------------------------------------------------------------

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


def asr_note_deletion(Y_true, Y_pred_adv, thr=0.5):
    tb = (Y_true >= 0.5)
    pb = (Y_pred_adv >= thr)
    if not tb.any():
        return 0.0
    return float((tb & ~pb).sum() / tb.sum())


def psychoacoustic_sat(delta_np, theta_lin, n_fft=N_FFT, hop=HOP, sr=SR):
    from scipy.signal import stft as _stft
    _, _, Zxx = _stft(delta_np, fs=sr, nperseg=n_fft,
                      noverlap=n_fft - hop, window='hann')
    mag2 = np.abs(Zxx)**2
    th_t = theta_lin.T
    nf   = min(mag2.shape[1], th_t.shape[1])
    nb   = min(mag2.shape[0], th_t.shape[0])
    return float((mag2[:nb, :nf] <= th_t[:nb, :nf] + 1e-8).mean())

# -----------------------------------------------------------------------------
# MODEL FORWARD
# -----------------------------------------------------------------------------

def model_forward(model, audio_tensor):
    model.train()
    out = model(audio_tensor)
    return out['frame_output'] if isinstance(out, dict) else out[2]

# -----------------------------------------------------------------------------
# SINGLE ATTACK RUN  (HAPA with variable mu)
# -----------------------------------------------------------------------------

def run_hapa(audio_np, Y_true_np, mu_struct, theta_lin, H_np, model):
    """HAPA attack with given mu_struct. note_deletion target always."""
    audio_t   = torch.tensor(audio_np, dtype=torch.float32, device=DEVICE)
    delta     = torch.zeros(len(audio_np), dtype=torch.float32, device=DEVICE)
    win       = torch.hann_window(N_FFT, device=DEVICE)
    th_t_full = torch.tensor(theta_lin.T, dtype=torch.float32, device=DEVICE)
    H_t_full  = torch.tensor(H_np.T,     dtype=torch.float32, device=DEVICE)
    Y_adv_np  = np.zeros((Y_true_np.shape[0], 88), dtype=np.float32)

    for step in range(N_STEPS):
        delta.requires_grad_(True)
        audio_adv = (audio_t + delta).clamp(-1.0, 1.0).unsqueeze(0)
        frame_out = model_forward(model, audio_adv)
        T_frames  = frame_out.shape[1]
        Y_adv_t   = build_target_tensor(Y_adv_np, T_frames)
        pred      = frame_out.squeeze(0)
        L_amt     = F.binary_cross_entropy(pred, Y_adv_t)

        # Psychoacoustic hinge
        audio_sq = (audio_t + delta).clamp(-1.0, 1.0)
        Zxx      = torch.stft(audio_sq, n_fft=N_FFT, hop_length=HOP,
                              win_length=N_FFT, window=win,
                              return_complex=True)
        mag2     = Zxx.abs()**2
        nf  = min(mag2.shape[1], th_t_full.shape[1])
        nb  = min(mag2.shape[0], th_t_full.shape[0])
        L_mask = torch.clamp(mag2[:nb, :nf] - th_t_full[:nb, :nf],
                             min=0.0).mean()

        # Harmonic structure loss (scaled by mu_struct)
        L_struct = torch.tensor(0.0, device=DEVICE)
        if mu_struct > 0:
            nf2 = min(mag2.shape[1], H_t_full.shape[1])
            nb2 = min(mag2.shape[0], H_t_full.shape[0])
            L_struct = ((1.0 - H_t_full[:nb2, :nf2]) *
                        mag2[:nb2, :nf2]).mean()

        L_total = L_amt + LAMBDA_MASK * L_mask + mu_struct * L_struct

        grad = torch.autograd.grad(L_total, delta,
                                   allow_unused=False,
                                   retain_graph=False)[0].detach()

        with torch.no_grad():
            delta = delta.detach() - ETA * grad.sign()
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
            adv_np = np.clip(audio_np + dp, -1.0, 1.0)
            delta  = torch.tensor(adv_np - audio_np,
                                   dtype=torch.float32, device=DEVICE)

    adv_audio = np.clip(
        (audio_t + delta.detach()).cpu().numpy(), -1.0, 1.0
    ).astype(np.float32)

    model.eval()
    with torch.no_grad():
        out_adv = model(torch.tensor(adv_audio,  device=DEVICE).unsqueeze(0))
        out_cln = model(torch.tensor(audio_np,   device=DEVICE).unsqueeze(0))
        p_adv = (out_adv['frame_output'] if isinstance(out_adv, dict)
                 else out_adv[2]).squeeze(0).cpu().numpy()
        p_cln = (out_cln['frame_output'] if isinstance(out_cln, dict)
                 else out_cln[2]).squeeze(0).cpu().numpy()

    T_min   = min(p_cln.shape[0], p_adv.shape[0], Y_true_np.shape[0])
    p_cln   = p_cln[:T_min]
    p_adv   = p_adv[:T_min]
    Y_t     = Y_true_np[:T_min]

    sat = psychoacoustic_sat(adv_audio - audio_np, theta_lin)

    return adv_audio, {
        "frame_f1_clean"     : round(frame_f1(Y_t, p_cln), 4),
        "frame_f1_adv"       : round(frame_f1(Y_t, p_adv), 4),
        "delta_frame_f1"     : round(frame_f1(Y_t, p_cln) -
                                     frame_f1(Y_t, p_adv), 4),
        "asr_pct"            : round(asr_note_deletion(Y_t, p_adv) * 100, 2),
        "snr_db"             : round(snr_db(audio_np, adv_audio), 2),
        "constraint_sat_pct" : round(sat * 100, 2),
        "mu_struct"          : mu_struct,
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
        print(f"  [CKPT] Resuming from clip {ckpt['last_clip_idx'] + 1}")
        return ckpt["results"], ckpt["last_clip_idx"]
    print("  [CKPT] No checkpoint -- starting fresh.")
    return {}, -1

# -----------------------------------------------------------------------------
# STEP 1 — MANIFEST
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 1  Loading manifest ...")
with open(LOCAL_MANIFEST) as f:
    manifest = json.load(f)
clips = manifest["clips"]
print(f"  {len(clips)} clips.")

# -----------------------------------------------------------------------------
# STEP 2 — MODEL
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 2  Loading model ...")
_pt = PianoTranscription(device=DEVICE)
model = _pt.model
if isinstance(model, torch.nn.DataParallel):
    model = model.module
model = model.to(DEVICE)
print(f"  Model: {type(model).__name__}")

# -----------------------------------------------------------------------------
# STEP 3 — CHECKPOINT
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 3  Checking checkpoint ...")
results, last_done_idx = load_checkpoint()

# -----------------------------------------------------------------------------
# STEP 4 — ATTACK LOOP
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 4  Attack loop ...")
print(f"  mu values : {MU_VALUES}")
print(f"  Target    : {TARGET}")
print(f"  Clips     : {len(clips)} (from idx {last_done_idx + 1})")

for clip_idx, clip in enumerate(clips):
    if clip_idx <= last_done_idx:
        continue

    clip_id   = clip["clip_id"]
    start_sec = clip["start_sec"]
    end_sec   = clip["end_sec"]
    wav_path  = os.path.join(LOCAL_MAESTRO, clip["audio_filename"])
    midi_path = os.path.join(LOCAL_MAESTRO, clip["midi_filename"])

    clip_t0 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] "
          f"Clip {clip_idx+1:3d}/100  {clip_id}  "
          f"{clip['canonical_composer'].split(',')[0]:20s}  "
          f"{start_sec:.1f}-{end_sec:.1f}s")

    # Load audio
    try:
        info      = sf.info(wav_path)
        nsr       = info.samplerate
        raw, _    = sf.read(wav_path,
                             start=int(start_sec * nsr),
                             frames=int(CLIP_DURATION * nsr) + nsr,
                             dtype="float32", always_2d=True)
        audio_np  = librosa.resample(raw.mean(axis=1),
                                      orig_sr=nsr, target_sr=SR)
        audio_np  = audio_np[:int(CLIP_DURATION * SR)].astype(np.float32)
    except Exception as e:
        print(f"  [WARN] Audio load failed: {e} -- skipping.")
        continue

    # Load MIDI
    try:
        midi_obj  = pretty_midi.PrettyMIDI(midi_path)
        Y_true_np = midi_to_pianoroll(midi_obj, start_sec, end_sec)
    except Exception as e:
        print(f"  [WARN] MIDI load failed: {e} -- skipping.")
        continue

    # Precompute theta and H once per clip
    theta_lin, stft_freqs = compute_theta(audio_np)
    H_np = build_harmonic_mask_np(stft_freqs, midi_obj, start_sec, end_sec)
    n_t  = min(theta_lin.shape[0], H_np.shape[0])
    theta_lin = theta_lin[:n_t]
    H_np      = H_np[:n_t]

    clip_results = {}
    for mu in MU_VALUES:
        method_key = f"hapa_mu{str(mu).replace('.','')}"
        run_key    = f"{clip_id}__{method_key}__{TARGET}"
        print(f"    [{datetime.now().strftime('%H:%M:%S')}] "
              f"mu={mu:<5}  ", end="", flush=True)

        t_run = time.time()
        try:
            _, metrics = run_hapa(audio_np, Y_true_np, mu,
                                   theta_lin, H_np, model)
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        metrics.update({
            "method"    : method_key,
            "target"    : TARGET,
            "clip_id"   : clip_id,
            "clip_idx"  : clip_idx,
            "run_time_s": round(time.time() - t_run, 1),
        })
        print(f"dF1:{metrics['delta_frame_f1']:+.3f}  "
              f"ASR:{metrics['asr_pct']:5.1f}%  "
              f"SNR:{metrics['snr_db']:6.1f}dB  "
              f"({metrics['run_time_s']:.0f}s)")
        clip_results[run_key] = metrics

    results.update(clip_results)

    if (clip_idx + 1) % CHECKPOINT_EVERY == 0 or clip_idx == len(clips) - 1:
        print(f"  [CKPT] Saving at clip {clip_idx} ...")
        save_checkpoint(results, clip_idx)

    print(f"  Clip done in {time.time()-clip_t0:.0f}s  "
          f"(total: {time.strftime('%H:%M:%S', time.gmtime(time.time()-T_START))})")

# -----------------------------------------------------------------------------
# STEP 5 — BUILD 4-POINT ABLATION TABLE (merge with script 03 results)
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 5  Building ablation table ...")

# Copy script 03 results from PROJECT_DIR
exp1_local = os.path.join(LOCAL_RESULTS_DIR, EXP1_REMOTE)
exp1_src = os.path.join(PROJECT_DIR, "results", EXP1_REMOTE)
if not os.path.exists(exp1_local) and os.path.isfile(exp1_src):
    shutil.copy2(exp1_src, exp1_local)
if not os.path.exists(exp1_local):
    print(f"[ERROR] Script 03 results not found: {exp1_src}")
    sys.exit(1)

with open(exp1_local) as f:
    exp1 = json.load(f)

# Extract mu=0 (hapa_generic) and mu=5 (hapa_full) from script 03
def extract_mu(exp1_dict, method_name, target="note_deletion"):
    recs = [v for v in exp1_dict.values()
            if v["method"] == method_name and v["target"] == target]
    if not recs:
        return None
    return {
        "delta_frame_f1": {"mean": float(np.mean([r["delta_frame_f1"] for r in recs])),
                           "std" : float(np.std( [r["delta_frame_f1"] for r in recs]))},
        "asr_pct"       : {"mean": float(np.mean([r["asr_pct"]        for r in recs])),
                           "std" : float(np.std( [r["asr_pct"]        for r in recs]))},
        "snr_db"        : {"mean": float(np.mean([r["snr_db"]         for r in recs])),
                           "std" : float(np.std( [r["snr_db"]         for r in recs]))},
        "constraint_sat_pct": {"mean": float(np