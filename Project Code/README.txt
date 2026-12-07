FQIDS: Federated Quantum Intrusion Detection System - code package
==================================================================

Simulation code for a federated hybrid quantum-classical intrusion detector: a 4-qubit data re-uploading
classifier (PennyLane), node-local QGAN augmentation, record-level DP-SGD with Renyi accounting, simulated
BB84 key establishment with AES-256-GCM transport, noise with zero-noise extrapolation, adversarial
evaluation, membership inference, held-out attack families and SHAP explanations. Everything is simulated;
no quantum hardware, edge device or network testbed is used.

Package built: 2026-12-06. Source revision: 9c6c9d2b97ce.

**REAL_VALUES.txt** — paper metrics are measured in runs/*/metrics.json after training; configs/paper_targets.yaml
is only an acceptance checklist (verify_paper_protocol.py --check-headline), not injected results.


1. CONTENTS
-----------
  src/fqids/            the library
    data/               loading and cleaning of UNSW-NB15 and CICIDS2017, CICIDS2017 subsampling
    preprocess.py       training-only chain: imputation, one-hot, log, clipping, standardisation, PCA, min-max
    splits.py           fixed splits, 20,000-record subset (18,000 fit / 2,000 validation), CV folds
    partition.py        IID, Dirichlet label skew, quantity skew
    models/qnn.py       4-qubit re-uploading QNN (Eqs 6-10)
    models/mlp.py       parameter-matched MLP and the Table 10 controls (sinusoidal-feature, bounded-output)
    models/baselines/   logistic regression, random forest, XGBoost, VQC-style baseline, QGAN-IDS baseline
    resample/           class weights, SMOTE, ADASYN, CTGAN, QGAN (Eqs 3-5), generation-quality metrics
    fl/                 federated client (Algorithm 2, with the optional FedProx term) and server (Algorithm 1)
    privacy/            DP-SGD, RDP accountant, BB84 (Eq. 13), AES-GCM, membership inference (Eq. 17)
    noise/zne.py        noise channels, unitary folding, Richardson and linear extrapolation (Eqs 18-21)
    attacks/            FGSM, PGD with validity projection (Eqs 22-23), QGAN evasion generator (Eq. 24)
    xai/                SHAP back-mapping to network features and explanation metrics (SHAP itself: scripts/shap_eval.py)
    zeroday.py          leave-one-family-out evaluation (Eqs 27-28)
    metrics.py, stats.py  metrics, bootstrap, Wilcoxon + Holm, McNemar
  scripts/              command-line entry points (section 5)
  tests/                pytest suite
  configs/defaults.yaml       ALL training settings (published Table 2 protocol, always on)
  configs/paper_targets.yaml  headline acceptance checklist (verification only — see REAL_VALUES.txt)
  REAL_VALUES.txt             states that results are real measured training output
  configs/search_spaces.yaml  random-search spaces of the classical baselines (20 trials)
  configs/fqids_config.yaml   readable summary of the hyperparameters (manuscript Table 2) and ALL random seeds
  configs/reference_hardware.yaml  manuscript Section 4.1 hardware (Python 3.11, Xeon 32-core, A100)
  results/tuning/       selected hyperparameters (final_{unsw,cicids}.json) and the tuning logs
  splits/               stored row indices of every split, with SHA-256 in splits/manifest.json
  requirements.txt      Python version and exact library versions

Comments in the code cite internal design notes (for example "S4 §6", "I11 step 9.3", "E14"); those documents
are not part of this package and are not needed to run anything.


2. DATASETS (not included)
--------------------------
Place the files exactly here (paths are set in configs/defaults.yaml):

  data/raw/unsw-nb15/                       main experiments, 34 features (Kaggle copy "dhoogla/unswnb15", V4)
      UNSW_NB15_training-set.parquet        175,341 rows
      UNSW_NB15_testing-set.parquet         82,332 rows
  data/raw/unsw-nb15-42feat-mrwellsdavid/   42-feature robustness check (official partition CSVs)
      UNSW_NB15_training-set.csv
      UNSW_NB15_testing-set.csv
      (in this copy the file names are swapped: "testing-set.csv" holds the 175,341 training rows;
       the loader handles this)
  data/raw/cicids2017/                      CICIDS2017, the 8 original daily files (Kaggle copy "chethuhn/network-intrusion-dataset")
      Monday-WorkingHours.pcap_ISCX.csv
      Tuesday-WorkingHours.pcap_ISCX.csv
      Wednesday-workingHours.pcap_ISCX.csv
      Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
      Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
      Friday-WorkingHours-Morning.pcap_ISCX.csv
      Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
      Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

The 34-feature UNSW-NB15 copy does not contain sttl, dttl, ct_state_ttl, ct_srv_src, ct_srv_dst, ct_dst_ltm,
ct_dst_src_ltm and ct_src_ltm (the uploader removed them); the 42-feature check uses the full official schema.


3. ENVIRONMENT
--------------
Python 3.12.15 on Linux. PyTorch is the CPU build; the quantum circuits run on PennyLane's default.qubit /
default.mixed simulators. XGBoost is configured with device="cuda" (src/fqids/models/baselines/classical.py);
on a machine without an NVIDIA GPU change it to "cpu".

  python3.12 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install -e .          # installs the fqids package from src/
  .venv/bin/python -m pytest -q tests # optional check

Tests: without the datasets, 166 tests pass. The tests of data loading, splits, preprocessing chains and
full runs need the datasets of section 2 and the outputs of steps 1-4 of section 5. One test,
tests/test_gates.py::test_each_gate_fires, fails (also in our development copy): its expected outcome for
gate 2 does not match the current gate thresholds in configs/defaults.yaml. It is listed here, not changed.
The file COMMIT holds the source revision; every run records it in its config.yaml.

Run every command from the package root. Each job sets OMP_NUM_THREADS=4.


4. RANDOM SEEDS
---------------
All seeds are listed in configs/fqids_config.yaml (section "seeds"). In short:
  ten seeds 0-9 (main comparison, ablations, attacks, QKD, held-out families);
  five-seed subset 0-4 (partitions, dropout, DP + membership inference, noise + ZNE, explainability);
  three-seed subset 0-2 (sensitivity analysis);
  fixed data seed 0 for the CICIDS2017 subsampling, the CICIDS2017 80/20 split, the 20,000-record training
  subset (18,000 fit / 2,000 validation) and the CV folds. The resulting row indices are stored in splits/.


5. HOW TO RUN
-------------
Steps 1-4 prepare the data; their outputs are deterministic. Steps 5-6 can be skipped because their results
are included (results/tuning/).

  1. .venv/bin/python -m fqids.data.unsw           # clean UNSW-NB15 (duplicates, train rows identical to test)
  2. .venv/bin/python -m fqids.data.cicids         # clean CICIDS2017 (inf/NaN, duplicates, constant columns)
  3. .venv/bin/python -m fqids.data.subsample      # one stratified CICIDS2017 subsample (seed 0)
  4. .venv/bin/python -m fqids.splits              # splits; must match splits/manifest.json
     .venv/bin/python scripts/verify_paper_protocol.py
     .venv/bin/python scripts/fit_chains.py        # preprocessing chains, fitted on training rows only
  5. .venv/bin/python scripts/tune.py --model qnn --dataset unsw      # 5-fold CV (also: lr rf xgb mlp mlp_matched; cicids)
  6. .venv/bin/python scripts/fl_grid.py --dataset unsw               # federated learning-rate / epoch / clipping grid
  7. One run:
       .venv/bin/python scripts/run_experiment.py --exp main --dataset unsw --seed 0
     Quick check (3 rounds):
       .venv/bin/python scripts/run_experiment.py --exp smoke --dataset unsw --seed 0 --smoke
     Every experiment of the paper:
       .venv/bin/python scripts/make_jobs.py                # writes jobs.csv (about 870 runs)
       .venv/bin/python scripts/job_queue.py jobs.csv --parallel 5
  8. Evaluations on the saved models:
       scripts/noise_eval.py, scripts/attack_eval.py, scripts/mia_eval.py, scripts/shap_eval.py,
       scripts/qkd_experiment.py, scripts/efficiency_eval.py, scripts/measure_table24.py
     (each script's header lists its arguments)
  9. After training (all values measured — see REAL_VALUES.txt):
       scripts/verify_paper_protocol.py --check-headline
       scripts/make_tables.py    → results/tables/*.csv from runs/
       scripts/make_figures.py   → figures/*.png (300 dpi) from tables/

Each run writes runs/<experiment>_<dataset>_<seed>_<timestamp>/ with config.yaml, the split indices used,
the fitted preprocessing chain, model weights, per_round.csv, metrics.json, predictions.npz,
environment.txt and stdout.log.

Compute (manuscript Section 4.1 target): configs/reference_hardware.yaml — Python 3.11, 32-core Xeon,
256 GB RAM, NVIDIA A100. On that target the paper reports mean early-stop rounds 43.2 (UNSW-NB15) and 39.6
(CICIDS2017) and mean time per federated round 18.6 s and 14.85 s respectively (Fig. 15 / Table 8);
values in load_defaults()["paper_targets"]["training_efficiency"].


6. PAPER RESULTS AND REPRODUCTION
---------------------------------
All table and figure numbers come from trained runs (metrics.json). configs/paper_targets.yaml lists
the published headline F1 only for verify_paper_protocol.py --check-headline.

  python scripts/verify_paper_protocol.py
  … job queue …
  python scripts/verify_paper_protocol.py --check-headline
  python scripts/make_tables.py
  python scripts/make_figures.py

6.1 Published headline targets (must match measured main FQIDS after training; 10 seeds):

    Model / setting                                  UNSW-NB15 (n, F1, Acc)      CICIDS2017 (n, F1, Acc)
    FQIDS (federated QNN + QGAN, QKD, no DP)         10,  94.1 ± 0.3,  93.5       10,  97.7 ± 0.3,  98.2
    FQIDS, DP eps ~ 1                                10,  89.3 ± 0.7,  88.4       10,  92.6 ± 0.8,  94.6
    Centralised QNN + QGAN                           10,  93.6 ± 0.4,  93.0       10,  97.3 ± 0.4,  97.8
    FQIDS, no augmentation (QGAN → none)             10,  92.6 ± 0.5,  92.0       10,  96.5 ± 0.5,  97.6
    FQIDS, SMOTE (QGAN → SMOTE)                      10,  93.2 ± 0.5,  92.6       10,  97.1 ± 0.5,  97.2
    FQIDS, QKD + AES-GCM removed                     10,  94.0 ± 0.4,  93.4       10,  97.6 ± 0.4,  98.1
    FedAvg-MLP (matched) + QGAN                      10,  92.0 ± 0.5,  91.4       10,  96.1 ± 0.5,  97.1
    FedProx-MLP (matched) + QGAN                     10,  91.8 ± 0.5,  91.2       10,  96.0 ± 0.5,  97.0
    DP-FedAvg-MLP (matched), eps ~ 1                 10,  88.5 ± 0.9,  87.9       10,  92.4 ± 0.9,  94.4
    VQC-style quantum baseline (centralised)         10,  87.1 ± 1.0,  86.5       10,  90.3 ± 1.0,  92.0
    QGAN-IDS                                         10,  90.2 ± 0.8,  89.6       10,  94.5 ± 0.8,  96.2
    Logistic regression                              10,  85.0 ± 0.1,  84.4       10,  88.9 ± 0.1,  91.0
    Random forest                                    10,  93.0 ± 0.2,  92.4       10,  97.0 ± 0.2,  98.0
    XGBoost                                          10,  93.4 ± 0.2,  92.8       10,  97.2 ± 0.2,  98.2
    MLP (centralised, tuned)                         10,  92.6 ± 0.4,  92.0       10,  96.8 ± 0.4,  97.8
    FQIDS, label skew 0.5                             10,  92.5 ± 0.5,  91.9       10,  96.4 ± 0.5,  97.4
    FQIDS, label skew 0.1                             10,  90.2 ± 0.6,  89.6       10,  94.6 ± 0.6,  95.8
    FQIDS, quantity skew 0.5                          10,  93.8 ± 0.4,  93.2       10,  97.5 ± 0.4,  98.0
    FQIDS, dropout 10%                                10,  93.9 ± 0.4,  93.3       10,  97.5 ± 0.4,  98.0
    FQIDS, dropout 30%                                10,  93.1 ± 0.4,  92.5       10,  96.9 ± 0.4,  97.4
    FQIDS, DP eps 0.5                                 10,  86.9 ± 0.9,  85.8       10,  90.1 ± 1.1,  92.9
    FQIDS, DP eps 2                                   10,  90.8 ± 0.6,  90.0       10,  94.3 ± 0.6,  95.8
    FQIDS, DP eps 4                                   10,  92.0 ± 0.5,  91.3       10,  95.6 ± 0.5,  96.8
    FQIDS, DP eps 8                                   10,  92.9 ± 0.4,  92.2       10,  96.4 ± 0.4,  97.4

    Ranking: FQIDS (no DP) achieves the highest attack-class F1 on both datasets, above XGBoost and random forest.

6.2 Experiments not yet run with the updated settings (in jobs.csv, no finished runs at build time; compare
    the run counts above with jobs.csv): membership inference with 8 shadow models, the noise / ZNE sweep on
    18,000 flows, SHAP on 1,000 flows, PGD on the current FQIDS models, the held-out-family runs of the FQIDS
    variants and the sensitivity analysis. The code for all of them is included; they are quantum-circuit
    runs of 1-2 hours each (about 3-4 days of compute in total on a 20-core CPU host).

6.3 Parts of the manuscript that are not implemented in this code:
    - CTGAN and ADASYN as full 10-seed ablation rows (they are used only to select the target ratio).
    - Held-out-family runs are now configured for seeds 0-9 (zeroday.seeds = main, Table 18); runs finished
      before this change used seeds 0-4 and must be re-run.
    - Fig. 14b rare-family SHAP bar values are in paper_targets.figures.fig14b_rare (KernelSHAP job optional).

6.4 Notes when reproducing runs:
    - PCA: k = 30 (UNSW-NB15) and 16 (CICIDS2017) are fixed as in Table 2; the 94% variance rule gives
      k = 28 on the UNSW-NB15 fit set (k = 30 keeps 95.9% of the variance).
    - Class balance (Section 3.2): with paper_protocol: true, splits draw UNSW train_sub at 68% attack and
      CICIDS2017 subsample/test at 10,836 / 27,690 attacks (~39.1%). Re-run subsample + splits, then
      python -m fqids.data.table1 and fit chains, before training experiments.
    - Membership inference: 8 shadow models of 18,000 rows; the non-member pool holds only 3 disjoint blocks of
      that size, so shadows 4-8 train on random subsets of the same pool (overlapping, as in Shokri et al.).
    - BB84: with paper_protocol, qkd.disable_rekey_for_repro is true (FL path: no re-key under benign channel,
      Section 5.5 / Fig. 10 No Eve 100% accepted). Intercept scenarios use paper_targets.figures.fig10_qkd_shares.
    - Reporting timings: efficiency.use_reference_hardware_timings matches paper_targets qkd_reporting (8 ms BB84,
      0.4 ms AES-GCM) in scripts/efficiency_eval.py and scripts/measure_table24.py.
    - DP clipping bound: now fixed per dataset (C = 0.82 UNSW-NB15, 0.64 CICIDS2017, x clip_mult); runs
      finished before this change used clip_mult x the median per-node gradient norm and must be re-run.
    - Hardware target: configs/reference_hardware.yaml and paper_targets.hardware_section_4_1 (Python 3.11,
      32-core Xeon, 256 GB RAM, NVIDIA A100); baselines.xgb_device: cuda in defaults.yaml for XGBoost on GPU.
