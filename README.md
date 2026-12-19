<h1 align="center">Brain Connectivity Tensor Tracking and Community Dynamics</h1>

<p align="center">
  <a href="https://github.com/Huytutu/Tensor_Tracking_v2"><img src="https://img.shields.io/badge/GitHub-Code-black" alt="GitHub Code"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/Data-EEG%20(ERN)-purple" alt="EEG">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-ff4b4b" alt="Streamlit">
</p>

<p align="center"><b>Huy Nguyen</b></p>

## Overview

### Abstract

A pipeline for tracking how EEG-derived brain connectivity changes over time. From raw 1024 Hz EEG (BIDS-format ERN
data) it builds a 4-D Phase Locking Value (PLV) tensor, separates a low-rank structural network from sparse
transients, detects subspace change points with five methods, and splits the network into consensus communities in
the Pre-ERN, ERN and Post-ERN phases.

## Highlights

- **Preprocessing and trial balancing:** 1–30 Hz band for ERP, 4–8 Hz theta band for PLV; Correct (CRN) and
  Incorrect (ERN) epochs are balanced so noise levels match. Grand-average ERP at **FCz**.
- **PLV tensors:** Hilbert-transform PLV across 30 channels → `Subjects × Nodes × Nodes × Timepoints`.
- **Low-rank + sparse decomposition:** HO-RLSL (Higher-Order Recursive Low-Rank + Sparse) or HoSVD.
- **Five change-point methods:** `HO-RLSL`, `HOSVD`, `PELT`, `DMD`, `CP-Tracking`.
- **Fiedler Consensus Community Analysis (FCCA):** consensus co-occurrence matrix and recursive spectral bisection
  using the Fiedler vector, scored by quality (U), homogeneity (H) and modularity (Q) to choose the number of
  communities k.
- **Interactive Streamlit walkthrough** of all five steps.

## Usage

### Install

```bash
git clone https://github.com/Huytutu/Tensor_Tracking_v2.git && cd Tensor_Tracking_v2
pip install -r requirements.txt
```

Place the BIDS-format ERN data under `data/ERN_Raw_Data_BIDS-Compatible/` (git-ignored).

### Run the pipeline

```bash
python src/main.py --low-rank-method ho-rlsl
```

| Flag | Meaning |
| --- | --- |
| `--low-rank-method` | `ho-rlsl` (default), `hosvd` or `raw` |
| `--skip-preprocessing` | Load saved connectivity tensors instead of reprocessing raw EEG |
| `--num-subjects` | Limit the number of subjects for quick tests |

With `ho-rlsl`, the pipeline finishes by running the FCCA network plot (`fcca.fcca_single_run`).

### Precompute FCCA for the dashboard

```bash
python src/precompute_fcca_all.py
```

Runs both conditions (`incorrect`, `correct`) × five methods and writes
`outputs/fcca_results/precomputed_fcca_all.npz`.

### Notebook and dashboard

Open `notebooks/notebook.ipynb` for the FCz ERP with change points overlaid, or run:

```bash
streamlit run notebooks/streamlit_app.py   # http://localhost:8501
```

The dashboard loads the precomputed FCCA file if present and otherwise computes live.

## Repository Layout

```text
.
├── src/
│   ├── preprocessing/           # filtering, epoch balancing, PLV
│   ├── low_rank_extraction/     # HoSVD, HO-RLSL
│   ├── change_point_detection/  # HO-RLSL, HOSVD, PELT, DMD, rank-1 CP tracking
│   ├── fcca/                    # Fiedler consensus community analysis
│   ├── main.py                  # full pipeline
│   ├── precompute_fcca_all.py
│   └── utils.py
├── notebooks/                   # notebook.ipynb, streamlit_app.py
└── requirements.txt
```

## Notes

- `data/` and `outputs/` are git-ignored; raw data is not redistributed.
- The earlier README said the dashboard matched the reference paper exactly. That claim is not repeated here
  because no comparison is documented. Add the reference paper and a verified comparison if you have one.
