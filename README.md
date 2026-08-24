# HAPA — Harmonic-Aware Psychoacoustic Adversarial Attacks on Automatic Music Transcription

### Sridharan Sankaran (sridharan.sankaran@ieee.org)

All experiments run on Google Colab free-tier (T4 GPU where required).  
All outputs are stored in PROJECT_DIR at `/content/drive/MyDrive/paper/HAPA/`.

---

## Datasets

| Dataset | Version | Split used | Size on disk | Source |
|---|---|---|---|---|
| MAESTRO | v3.0.0 | Test split (177 recordings) | ~10.2 GB (pre-staged tar) | [magenta.tensorflow.org](https://magenta.tensorflow.org/datasets/maestro) |
| MusicNet | Zenodo 5120004 | Test split (10 recordings) | ~1–2 GB (extracted) | [zenodo.org/record/5120004](https://zenodo.org/record/5120004) |

**MAESTRO staging note.** As Colab free-tier has space limitations, the full MAESTRO zip (101 GB) is first downloaded locally. Script `00` extracts only the 177 test-split WAV+MIDI files from this zip and repacks them as `maestro_test_split.tar.gz` (~10.2 GB). This tar is then copied to Google Drive and accessed from Colab.

**MusicNet note.** The actual test-split recording IDs in the Zenodo tar are: `1759, 1819, 2106, 2191, 2298, 2303, 2382, 2416, 2556, 2628` (differs from the published standard split).

---

## Pipeline Sequence

```
00_server_prep_maestro_test_split.py   ← run on local machine
        ↓
01_e0_setup_and_extract.py             ← Colab, CPU
        ↓
02_e0_psychoacoustic_threshold.py      ← Colab, CPU
        ↓
03_e1_attack_loop.py                   ← Colab, GPU (T4)
        ↓
04_e1_evaluate_and_figures.py          ← Colab, CPU
        ↓
05_e2_ablation_sweep.py                ← Colab, GPU (T4)
        ↓
06_e3_transfer_musicnet.py             ← Colab, GPU (T4)
```

---

## Program Input/Output Table

| # | Program | Ver | GPU | Input | Output |
|---|---|---|---|---|---|
| 00 | `server_prep_maestro_test_split.py` | 1.1 | No | `maestro-v3.0.0.zip` (101 GB, on server local disk) | `maestro_test_split.tar.gz` (10.2 GB, on server local disk) |
| 01 | `01_e0_setup_and_extract.py` | 2.1 | No | `maestro_test_split.tar.gz` (Google Drive); `maestro-v3.0.0-midi.zip` (Google Drive) | `manifests/maestro_test_clips.json` (PROJECT_DIR); `logs/01_e0_run_summary.json` (PROJECT_DIR) |
| 02 | `02_e0_psychoacoustic_threshold.py` | 1.2 | No | `maestro_test_clips.json` (local); MAESTRO WAV + MIDI (local) | `figures/fig_02_01_psd_hmask_threshold.png` (PROJECT_DIR); `manifests/clip_NNN_threshold.npz` ×3 (PROJECT_DIR); `logs/02_e0_run_summary.json` (PROJECT_DIR) |
| 03 | `03_e1_attack_loop.py` | 1.4 | **Yes** | `maestro_test_clips.json` (local); MAESTRO WAV + MIDI (local) | `results/03_e1_attack_results.json` (PROJECT_DIR, 800 records); `audio/<clip>_<method>_<target>.wav` ×800 (PROJECT_DIR); `checkpoints/03_e1_checkpoint.json` (PROJECT_DIR); `logs/03_e1_run_summary.json` (PROJECT_DIR) |
| 04 | `04_e1_evaluate_and_figures.py` | 1.1 | No | `03_e1_attack_results.json` (PROJECT_DIR); MAESTRO WAV + MIDI (local); adversarial WAV clip_000 (PROJECT_DIR) | `results/table1_main_results.json` (PROJECT_DIR); `results/table2_ablation.json` (PROJECT_DIR); `results/04_e1_paper_stats.json` (PROJECT_DIR); `figures/fig_04_01_delta_vs_theta.png` (PROJECT_DIR); `logs/04_e1_run_summary.json` (PROJECT_DIR) |
| 05 | `05_e2_ablation_sweep.py` | 1.0 | **Yes** | `maestro_test_clips.json` (local); MAESTRO WAV + MIDI (local); `03_e1_attack_results.json` (PROJECT_DIR, for mu=0 and mu=5 rows) | `results/05_e2_ablation_results.json` (PROJECT_DIR, mu=0.1 and mu=1.0); `results/05_e2_ablation_table.json` (PROJECT_DIR, merged 4-point table); `checkpoints/05_e2_checkpoint.json` (PROJECT_DIR); `logs/05_e2_run_summary.json` (PROJECT_DIR) |
| 06 | `06_e3_transfer_musicnet.py` | 1.3 | **Yes** | MusicNet test WAV + CSV (downloaded from Zenodo by script) | `results/06_e3_transfer_results.json` (PROJECT_DIR, 100 records); `results/06_e3_transfer_table.json` (PROJECT_DIR); `checkpoints/06_e3_checkpoint.json` (PROJECT_DIR); `logs/06_e3_run_summary.json` (PROJECT_DIR) |

---

## Output Directory Structure

```
/content/drive/MyDrive/paper/HAPA/
├── manifests/          # clip manifests and precomputed .npz arrays
├── figures/            # all paper figures (PNG, dpi=300)
├── results/            # experiment result JSONs and paper tables
├── audio/              # adversarial WAV outputs (800 files)
├── checkpoints/        # per-script resume checkpoints
└── logs/               # run summaries with timing and counts
```

---

## Reproducibility Notes

Full hyperparameters (PGD steps, learning rate, epsilon values, STFT parameters, harmonic mask parameters) are listed in the Supplementary Material section "Information for Reproducibility" submitted alongside the paper.

Scripts `03`, `05`, and `06` include session-restore logic: if the Colab runtime disconnects and `/tmp` is wiped, rerunning the script automatically re-extracts the dataset from Google Drive and resumes from the last PROJECT_DIR checkpoint.

All random seeds are fixed (`seed=42`) for reproducibility of the clip manifest. Attack optimisation is deterministic given the same seed and hardware.

---

## Elapsed Times (recorded from run logs)

| Script | Runtime | Platform |
|---|---|---|
| 00 | 00:15:50 | Local machine |
| 01 | 00:05:53 | Colab CPU |
| 02 | ~00:15:00 | Colab CPU |
| 03 | 02:39:55 | Colab T4 GPU |
| 04 | 00:00:09 | Colab CPU |
| 05 | ~03:15:00 | Colab T4 GPU |
| 06 | ~01:30:00 | Colab T4 GPU |
```