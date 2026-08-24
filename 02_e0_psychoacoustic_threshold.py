# =============================================================================
# Program      : 02_e0_psychoacoustic_threshold.py
# Version      : 1.2
# Description  : Experiment 0 — Psychoacoustic Threshold and Harmonic Mask
#                Sanity Check.
#
#                Computes the MPEG-1 Layer 1 psychoacoustic masking threshold
#                theta(t,f) and the harmonic mask H(t,f) for 3 randomly chosen
#                clips from the manifest produced by script 01.  This is the
#                visual sanity check before any attack code is written.
#
#                Step 1  Load manifest; pick 3 clips (indices 0, 33, 66).
#                Step 2  For each clip:
#                          (a) Load and resample WAV to 16 kHz mono.
#                          (b) Slice the 10-second window.
#                          (c) Compute STFT -> PSD P_x(t,f).
#                          (d) Run MPEG-1 psychoacoustic model to get theta(t,f).
#                          (e) Parse aligned MIDI; build harmonic mask H(t,f)
#                              (first 8 harmonics, Gaussian sigma=1 bin).
#                Step 3  Produce Figure 1 — a 3-row x 3-column figure:
#                          Col 1: PSD of clean audio  (log scale, dB)
#                          Col 2: Harmonic mask H(t,f) (linear, 0-1)
#                          Col 3: Masking threshold theta(t,f) (dB)
#                        Saved as fig_02_01_psd_hmask_threshold.png (dpi=300).
#                Step 4  Save per-clip theta and H arrays as .npz to PROJECT_DIR
#                        (manifests/clip_NNN_threshold.npz) for reuse in
#                        later scripts without recomputing.
#                Step 5  Save run-summary JSON to PROJECT_DIR logs/.
#
# INPUT (local disk, populated by script 01):
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/<file>.wav
#                /tmp/hapa/datasets/maestro-v3.0.0/<year>/<file>.midi
#                /tmp/hapa/manifests/maestro_test_clips.json
#
# OUTPUT (PROJECT_DIR: /content/drive/MyDrive/paper/HAPA/):
#                figures/fig_02_01_psd_hmask_threshold.png
#                manifests/clip_000_threshold.npz
#                manifests/clip_033_threshold.npz
#                manifests/clip_066_threshold.npz
#                logs/02_e0_run_summary.json
#
# GPU Required : NO
#
# Dependencies : numpy, scipy, matplotlib, librosa, pretty_midi,
#                soundfile, tqdm
#
# Change Log   :
#   v1.0  2026-08-22  Initial version
#   v1.2  2026-08-22  Add SPL calibration offset (+96 dB) so masker levels
#                     match MPEG-1 model assumptions; return dBFS PSD for
#                     plotting; widen theta colormap to -10..100 dB SPL.
# =============================================================================

!pip install numpy scipy matplotlib librosa pretty_midi soundfile tqdm

# -- stdlib -------------------------------------------------------------------
import json
import os
import sys
import shutil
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
print(f"[{datetime.now().strftime('%H:%M:%S')}] 02_e0_psychoacoustic_threshold  v1.2  START")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/paper/HAPA/"

SR          = 16000     # resample all audio to 16 kHz for speed
N_FFT       = 2048      # STFT window size
HOP         = 512       # STFT hop size
N_HARMONICS = 8         # harmonic mask: first 8 partials
SIGMA_BINS  = 1.0       # Gaussian width in STFT bins

# 3 representative clips from the 100-clip manifest
SANITY_INDICES = [0, 33, 66]

LOCAL_WORKDIR     = "/tmp/hapa"
LOCAL_MAESTRO     = os.path.join(LOCAL_WORKDIR, "datasets", "maestro-v3.0.0")
LOCAL_MANIFEST    = os.path.join(LOCAL_WORKDIR, "manifests", "maestro_test_clips.json")
LOCAL_FIGURES_DIR = os.path.join(LOCAL_WORKDIR, "figures")
LOCAL_NPZ_DIR     = os.path.join(LOCAL_WORKDIR, "manifests")
os.makedirs(LOCAL_FIGURES_DIR, exist_ok=True)
os.makedirs(LOCAL_NPZ_DIR, exist_ok=True)

TIMEOUT_SECONDS = 120
MAX_RETRIES     = 3

FIG_NAME = "fig_02_01_psd_hmask_threshold.png"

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
            print(f"  [PROJECT_DIR] Already local -- skipping.")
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
# PSYCHOACOUSTIC MODEL — MPEG-1 Layer 1
# -----------------------------------------------------------------------------

def hz_to_bark(f_hz):
    """Map frequency (Hz) to Bark scale."""
    f = np.maximum(f_hz, 1e-6)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def threshold_in_quiet_db(f_hz):
    """
    Absolute threshold of hearing T_q(f) in dB SPL.
    Formula from ISO 226 approximation used in MPEG-1 psychoacoustic model.
    """
    f_khz = np.maximum(f_hz, 1e-6) / 1000.0
    return (3.64  * (f_khz ** -0.8)
            - 6.5 * np.exp(-0.6 * (f_khz - 3.3) ** 2)
            + 1e-3 * (f_khz ** 4))


def spreading_function_db(dz_bark, P_masker_db):
    """
    MPEG-1 spreading function S(dz) in dB.
    dz_bark = z_i - z_j  (listener bin minus masker bin, in Bark).
    P_masker_db: masker power in dB (used for slope scaling).
    Vectorised over dz_bark; P_masker_db is scalar.
    """
    S = np.full_like(dz_bark, -np.inf, dtype=np.float64)

    m1 = (dz_bark >= -3) & (dz_bark < -1)
    m2 = (dz_bark >= -1) & (dz_bark <  0)
    m3 = (dz_bark >= 0)  & (dz_bark <  1)
    m4 = (dz_bark >= 1)  & (dz_bark <  8)

    S[m1] = 17.0 * dz_bark[m1] - 0.4 * P_masker_db + 11.0
    S[m2] = (0.4 * P_masker_db + 6.0) * dz_bark[m2]
    S[m3] = -17.0 * dz_bark[m3]
    S[m4] = (0.15 * P_masker_db - 17.0) * dz_bark[m4] - 0.15 * P_masker_db

    return S


def compute_masking_threshold(audio, sr, n_fft=2048, hop=512):
    """
    Compute the MPEG-1 Layer 1 global masking threshold theta(t, f).

    Returns
    -------
    theta_db  : np.ndarray  shape (n_frames, n_bins)  threshold in dB
    psd_db    : np.ndarray  shape (n_frames, n_bins)  PSD of input in dB
    freqs     : np.ndarray  shape (n_bins,)            frequency of each bin (Hz)
    times     : np.ndarray  shape (n_frames,)          centre time of each frame (s)
    """
    # ── STFT ────────────────────────────────────────────────────────────────
    stft    = librosa.stft(audio, n_fft=n_fft, hop_length=hop,
                           window="hann", center=True)
    psd     = np.abs(stft) ** 2                    # power spectrogram (linear)
    n_frames, n_bins = psd.T.shape                 # (frames, bins)
    psd     = psd.T                                # -> (frames, bins)

    freqs   = librosa.fft_frequencies(sr=sr, n_fft=n_fft)   # (n_bins,)
    times   = librosa.frames_to_time(
                  np.arange(n_frames), sr=sr, hop_length=hop, n_fft=n_fft)

    # Convert PSD to dB SPL.
    # STFT output is in arbitrary float units (normalised to [-1, 1]).
    # Calibrate to approximate dB SPL using the 16-bit digital audio
    # convention: 0 dBFS = 96 dB SPL (2^16 dynamic range -> 20*log10(65536)).
    # Without this offset, masker levels are ~-30 to -10 dB instead of
    # the 40-80 dB SPL the MPEG-1 spreading functions assume, which causes
    # masking reach to collapse to near-zero above the masker frequency.
    SPL_OFFSET_DB = 96.0
    psd_db  = 10.0 * np.log10(np.maximum(psd, 1e-12)) + SPL_OFFSET_DB

    # Keep uncalibrated (dBFS) version for plotting — the figure shows
    # relative spectral structure, not absolute SPL.
    psd_db_plot = psd_db - SPL_OFFSET_DB

    # Bark values for each STFT bin
    barks   = hz_to_bark(freqs)                    # (n_bins,)

    # Absolute threshold in dB, in linear power scale
    Tq_db   = threshold_in_quiet_db(freqs)         # (n_bins,)
    Tq_lin  = 10.0 ** (Tq_db / 10.0)              # (n_bins,)

    theta_db = np.zeros((n_frames, n_bins), dtype=np.float32)

    for t in range(n_frames):
        frame_psd_db = psd_db[t]                   # (n_bins,)

        # ── Tonal masker identification ──────────────────────────────────────
        # Use a 5-bin local-max window (wider than 3 to catch piano peaks
        # that span multiple bins at 7.8 Hz resolution).
        # Prominence threshold relaxed to 3 dB (MPEG-1 uses 7 dB on a
        # finer scale; at 16 kHz / N_FFT=2048 a 3 dB test is equivalent).
        local_max  = maximum_filter1d(frame_psd_db, size=5)
        is_peak    = (frame_psd_db == local_max)
        # Prominence: must exceed both immediate neighbours by >= 3 dB
        left_ok    = np.concatenate([[False],
                         frame_psd_db[1:] - frame_psd_db[:-1] > 3.0])
        right_ok   = np.concatenate([
                         frame_psd_db[:-1] - frame_psd_db[1:] > 3.0, [False]])
        tonal_mask  = is_peak & left_ok & right_ok
        tonal_indices = np.where(tonal_mask)[0]

        # ── Non-tonal (noise) maskers: one per critical band ─────────────────
        # Aggregate residual energy in each 1-Bark-wide band after removing
        # tonal peaks; treat as a single noise masker at the band centroid.
        N_BARK_BANDS = 25
        bark_edges   = np.arange(0, N_BARK_BANDS + 1, dtype=float)
        noise_maskers = []   # list of (bark_centre, P_noise_db)
        for b in range(N_BARK_BANDS):
            in_band = (barks >= bark_edges[b]) & (barks < bark_edges[b + 1])
            in_band_nontonal = in_band & ~tonal_mask
            if not in_band_nontonal.any():
                continue
            band_energy_lin = np.sum(10.0 ** (frame_psd_db[in_band_nontonal] / 10.0))
            if band_energy_lin <= 0:
                continue
            P_noise_db    = 10.0 * np.log10(band_energy_lin)
            bark_centre   = bark_edges[b] + 0.5
            noise_maskers.append((bark_centre, P_noise_db))

        # ── Accumulate masking contributions ────────────────────────────────
        # Start from absolute threshold of hearing (linear power)
        global_thresh_lin = Tq_lin.copy()

        # Tonal maskers
        for j in tonal_indices:
            P_j_db  = frame_psd_db[j]
            dz      = barks - barks[j]
            S_db    = spreading_function_db(dz, P_j_db)
            # MPEG-1 tonal offset: -0.275*z_j + S - 6.025
            indiv_db  = P_j_db - 0.275 * barks[j] + S_db - 6.025
            valid     = np.isfinite(indiv_db)
            indiv_lin = np.zeros(n_bins)
            indiv_lin[valid] = 10.0 ** (indiv_db[valid] / 10.0)
            global_thresh_lin += indiv_lin

        # Non-tonal (noise) maskers
        for bark_centre, P_noise_db in noise_maskers:
            dz       = barks - bark_centre
            S_db     = spreading_function_db(dz, P_noise_db)
            # MPEG-1 noise offset: -0.175*z_j + S - 2.025
            indiv_db  = P_noise_db - 0.175 * bark_centre + S_db - 2.025
            valid     = np.isfinite(indiv_db)
            indiv_lin = np.zeros(n_bins)
            indiv_lin[valid] = 10.0 ** (indiv_db[valid] / 10.0)
            global_thresh_lin += indiv_lin

        # Convert accumulated threshold back to dB
        theta_db[t] = 10.0 * np.log10(np.maximum(global_thresh_lin, 1e-12))

    return theta_db, psd_db_plot.astype(np.float32), freqs, times


# -----------------------------------------------------------------------------
# HARMONIC MASK
# -----------------------------------------------------------------------------

def build_harmonic_mask(freqs, midi_obj, start_sec, end_sec,
                        n_fft, hop, sr,
                        n_harmonics=8, sigma_bins=1.0):
    """
    Build soft harmonic mask H(t, f) in [0, 1].

    For each STFT frame, active MIDI notes are identified.
    For each active note, a Gaussian envelope is placed around each of
    its first n_harmonics harmonic frequencies.

    Parameters
    ----------
    freqs      : (n_bins,)  STFT bin frequencies in Hz
    midi_obj   : pretty_midi.PrettyMIDI object
    start_sec  : float  clip start time within the full recording
    end_sec    : float  clip end time
    n_fft, hop, sr : STFT parameters (must match theta computation)
    n_harmonics : int   number of harmonics to include (default 8)
    sigma_bins  : float Gaussian sigma in STFT bins (default 1.0)

    Returns
    -------
    H : np.ndarray  shape (n_frames, n_bins)  values in [0, 1]
    """
    clip_duration = end_sec - start_sec
    n_frames = int(np.ceil(clip_duration * sr / hop)) + 1

    bin_width_hz = freqs[1] - freqs[0]  # Hz per STFT bin
    sigma_hz     = bin_width_hz * sigma_bins

    H = np.zeros((n_frames, len(freqs)), dtype=np.float32)

    # Frame centre times relative to clip start
    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=sr, hop_length=hop, n_fft=n_fft)
    # Convert to absolute recording times for MIDI lookup
    abs_frame_times = frame_times + start_sec

    for t, abs_t in enumerate(abs_frame_times):
        if abs_t > end_sec:
            break
        # Collect all active MIDI pitches at this absolute time
        active_pitches = set()
        for instrument in midi_obj.instruments:
            if instrument.is_drum:
                continue
            for note in instrument.notes:
                if note.start <= abs_t < note.end:
                    active_pitches.add(note.pitch)

        for pitch in active_pitches:
            f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            for k in range(1, n_harmonics + 1):
                f_harm = f0 * k
                if f_harm > freqs[-1]:
                    break
                # Gaussian centred on harmonic frequency
                H[t] += np.exp(-0.5 * ((freqs - f_harm) / sigma_hz) ** 2)

    # Clip to [0, 1] — overlapping harmonics from dense chords sum > 1
    H = np.clip(H, 0.0, 1.0)
    return H


# -----------------------------------------------------------------------------
# STEP 1 — LOAD MANIFEST, SELECT 3 CLIPS
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 1  Loading manifest ...")

if not os.path.exists(LOCAL_MANIFEST):
    print(f"[ERROR] Manifest not found: {LOCAL_MANIFEST}")
    print("  Run 01_e0_setup_and_extract.py first.")
    sys.exit(1)

with open(LOCAL_MANIFEST) as f:
    manifest = json.load(f)

all_clips = manifest["clips"]
print(f"  Total clips in manifest : {len(all_clips)}")

selected = []
for idx in SANITY_INDICES:
    if idx >= len(all_clips):
        print(f"  [WARN] Index {idx} out of range — using last clip instead.")
        idx = len(all_clips) - 1
    selected.append((idx, all_clips[idx]))
    c = all_clips[idx]
    print(f"  clip_{idx:03d}  {c['canonical_composer'][:30]:30s}  "
          f"{c['start_sec']:.1f}–{c['end_sec']:.1f} s")

# -----------------------------------------------------------------------------
# STEP 2 — COMPUTE THETA AND H FOR EACH CLIP
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 2  Computing thresholds and masks ...")

results = []   # list of dicts per clip

for clip_idx, clip in selected:
    clip_id   = clip["clip_id"]
    start_sec = clip["start_sec"]
    end_sec   = clip["end_sec"]

    wav_path  = os.path.join(LOCAL_MAESTRO, clip["audio_filename"])
    midi_path = os.path.join(LOCAL_MAESTRO, clip["midi_filename"])

    print(f"\n  [{datetime.now().strftime('%H:%M:%S')}] Processing {clip_id} ...")

    # ── (a) Load WAV slice ───────────────────────────────────────────────────
    # soundfile allows offset/frame-count reads without loading the full file
    info       = sf.info(wav_path)
    native_sr  = info.samplerate
    start_frame = int(start_sec * native_sr)
    n_frames_wav = int((end_sec - start_sec) * native_sr) + native_sr  # +1s headroom
    audio_raw, _ = sf.read(wav_path,
                            start=start_frame,
                            frames=n_frames_wav,
                            dtype="float32",
                            always_2d=True)
    # Mix to mono
    audio_mono = audio_raw.mean(axis=1)
    # Resample to target SR
    audio = librosa.resample(audio_mono, orig_sr=native_sr, target_sr=SR)
    # Trim to exact clip duration
    target_samples = int((end_sec - start_sec) * SR)
    audio = audio[:target_samples]

    print(f"    Audio loaded: {len(audio)/SR:.2f} s @ {SR} Hz")

    # ── (b/c/d) Compute psychoacoustic threshold ─────────────────────────────
    t0 = time.time()
    theta_db, psd_db, freqs, times = compute_masking_threshold(
        audio, SR, n_fft=N_FFT, hop=HOP)
    print(f"    theta(t,f) computed: shape={theta_db.shape}  "
          f"({time.time()-t0:.1f} s)")

    # ── (e) Build harmonic mask ──────────────────────────────────────────────
    t0 = time.time()
    midi_obj = pretty_midi.PrettyMIDI(midi_path)
    H = build_harmonic_mask(freqs, midi_obj, start_sec, end_sec,
                            n_fft=N_FFT, hop=HOP, sr=SR,
                            n_harmonics=N_HARMONICS,
                            sigma_bins=SIGMA_BINS)
    # Trim H to match theta frame count exactly
    n_t = min(theta_db.shape[0], H.shape[0])
    H        = H[:n_t]
    theta_db = theta_db[:n_t]
    psd_db   = psd_db[:n_t]
    times    = times[:n_t]
    print(f"    H(t,f) computed: shape={H.shape}  ({time.time()-t0:.1f} s)")
    print(f"    H active fraction: {(H > 0.01).mean()*100:.1f}% of bins")

    results.append({
        "clip_id"   : clip_id,
        "clip_idx"  : clip_idx,
        "composer"  : clip["canonical_composer"],
        "title"     : clip["canonical_title"],
        "start_sec" : start_sec,
        "theta_db"  : theta_db,
        "psd_db"    : psd_db,
        "H"         : H,
        "freqs"     : freqs,
        "times"     : times,
    })

# -----------------------------------------------------------------------------
# STEP 3 — FIGURE 1: PSD / H / THETA  (3 rows × 3 cols)
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 3  Generating figure ...")

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
fig.suptitle("MAESTRO test clips: PSD, Harmonic Mask, Masking Threshold",
             fontsize=13, fontweight="bold", y=0.98)

COL_TITLES = ["PSD  $P_x(t,f)$ [dB]",
              "Harmonic Mask  $H(t,f)$",
              r"Masking Threshold  $\theta(t,f)$ [dB]"]

for row, res in enumerate(results):
    freqs  = res["freqs"]
    times  = res["times"]
    psd    = res["psd_db"]
    H      = res["H"]
    theta  = res["theta_db"]

    # Frequency axis limited to 0–8 kHz for visibility
    freq_max_idx = np.searchsorted(freqs, 8000)
    freqs_plot   = freqs[:freq_max_idx]
    psd_plot     = psd[:, :freq_max_idx]
    H_plot       = H[:, :freq_max_idx]
    theta_plot   = theta[:, :freq_max_idx]

    short_title  = (f"{res['composer'].split(',')[0]}  "
                    f"[{res['start_sec']:.0f}–"
                    f"{res['start_sec']+10:.0f} s]")

    # -- Col 0: PSD --
    ax = axes[row, 0]
    img = ax.imshow(psd_plot.T, aspect="auto", origin="lower",
                    extent=[times[0], times[-1],
                            freqs_plot[0]/1000, freqs_plot[-1]/1000],
                    cmap="magma", vmin=-80, vmax=0)
    plt.colorbar(img, ax=ax, pad=0.02, fraction=0.046)
    ax.set_ylabel(f"{short_title}\nFreq (kHz)", fontsize=8)
    if row == 0:
        ax.set_title(COL_TITLES[0], fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)

    # -- Col 1: Harmonic mask --
    ax = axes[row, 1]
    img = ax.imshow(H_plot.T, aspect="auto", origin="lower",
                    extent=[times[0], times[-1],
                            freqs_plot[0]/1000, freqs_plot[-1]/1000],
                    cmap="Greens", vmin=0, vmax=1)
    plt.colorbar(img, ax=ax, pad=0.02, fraction=0.046)
    ax.set_ylabel("Freq (kHz)", fontsize=8)
    if row == 0:
        ax.set_title(COL_TITLES[1], fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)

    # -- Col 2: Masking threshold --
    ax = axes[row, 2]
    img = ax.imshow(theta_plot.T, aspect="auto", origin="lower",
                    extent=[times[0], times[-1],
                            freqs_plot[0]/1000, freqs_plot[-1]/1000],
                    cmap="viridis", vmin=-10, vmax=100)
    plt.colorbar(img, ax=ax, pad=0.02, fraction=0.046)
    ax.set_ylabel("Freq (kHz)", fontsize=8)
    if row == 0:
        ax.set_title(COL_TITLES[2], fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)

fig.tight_layout(rect=[0, 0, 1, 0.97])

local_fig_path = os.path.join(LOCAL_FIGURES_DIR, FIG_NAME)
fig.savefig(local_fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {local_fig_path}")

copy_to_project(local_fig_path, FIG_NAME, remote_subdir="figures")

# -----------------------------------------------------------------------------
# STEP 4 — SAVE THETA AND H AS NPZ TO PROJECT_DIR
# -----------------------------------------------------------------------------
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] STEP 4  Saving .npz arrays ...")

for res in results:
    npz_name  = f"{res['clip_id']}_threshold.npz"
    npz_local = os.path.join(LOCAL_NPZ_DIR, npz_name)
    np.savez_compressed(npz_local,
                        theta_db = res["theta_db"],
                        H        = res["H"],
                        psd_db   = res["psd_db"],
                        freqs    = res["freqs"],
                        times    = res["times"])
    copy_to_project(npz_local, npz_name, remote_subdir="manifests")

# -----------------------------------------------------------------------------
# STEP 5 — RUN SUMMARY -> PROJECT_DIR
# -----------------------------------------------------------------------------
T_END       = time.time()
elapsed_s   = round(T_END - T_START, 2)
elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_s))

summary = {
    "program"         : "02_e0_psychoacoustic_threshold.py",
    "version"         : "1.2",
    "start_time"      : datetime.fromtimestamp(T_START).isoformat(),
    "end_time"        : datetime.fromtimestamp(T_END).isoformat(),
    "elapsed_seconds" : elapsed_s,
    "elapsed_hms"     : elapsed_str,
    "sr"              : SR,
    "n_fft"           : N_FFT,
    "hop"             : HOP,
    "n_harmonics"     : N_HARMONICS,
    "sigma_bins"      : SIGMA_BINS,
    "clips_processed" : [r["clip_id"] for r in results],
    "theta_shapes"    : [list(r["theta_db"].shape) for r in results],
    "H_active_frac"   : [float((r["H"] > 0.01).mean()) for r in results],
    "figure_project_path"  : f"{PROJECT_DIR}/figures/{FIG_NAME}",
}

local_logs_dir     = os.path.join(LOCAL_WORKDIR, "logs")
os.makedirs(local_logs_dir, exist_ok=True)
local_summary_path = os.path.join(local_logs_dir, "02_e0_run_summary.json")

with open(local_summary_path, "w") as f:
    json.dump(summary, f, indent=2)

copy_to_project(local_summary_path, "02_e0_run_summary.json", remote_subdir="logs")

# -----------------------------------------------------------------------------
# FINAL REPORT
# -----------------------------------------------------------------------------
print(f"\n{'='*65}")
print(f"  02_e0_psychoacoustic_threshold.py  v1.2  COMPLETE")
print(f"  Start    : {datetime.fromtimestamp(T_START).strftime('%H:%M:%S')}")
print(f"  End      : {datetime.fromtimestamp(T_END).strftime('%H:%M:%S')}")
print(f"  Elapsed  : {elapsed_str}  ({elapsed_s:.1f} s)")
print(f"  Clips    : {[r['clip_id'] for r in results]}")
for r in results:
    print(f"    {r['clip_id']}  theta shape={r['theta_db'].shape}  "
          f"H active={100*(r['H']>0.01).mean():.1f}%")
print(f"  Figure   : {PROJECT_DIR}/figures/{FIG_NAME}")
print(f"  NPZ      : {PROJECT_DIR}/manifests/clip_NNN_threshold.npz")
print(f"{'='*65}\n")