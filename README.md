# Risk-Controlled Selective Prediction for Clinical Decision Services (Selective-CDSS)

> Wraps any probabilistic clinical classifier in an abstention layer that holds the false-negative rate of the decisions it keeps below a chosen ceiling, even when the incoming data is messy.

![License](https://img.shields.io/badge/license-MIT-blue) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Reproducible](https://img.shields.io/badge/reproducible-seed--42-success)

## Overview

A clinical model that scores well on clean data can quietly become unsafe once the inputs it sees in the field start to degrade — sensors drop out, values go missing, readings get noisy. The error that hurts patients most, a missed positive, has no built-in ceiling: as data quality slips, the false-negative rate (FNR) drifts upward with nothing to stop it. We treat that drift as the problem to solve rather than something to average away.

The approach here is deliberately model-agnostic. Instead of retraining or recalibrating, we add a thin wrapper around the classifier's probability output. A Learn-Then-Test (LTT) step searches a calibration fold for the most permissive decision threshold whose FNR still meets a stated target; cases that fall too close to that threshold are not predicted at all but handed back to a clinician. Every reported quantity — FNR, coverage, and harm — is read off the same retained set on a held-out test fold, so the safety claim and the cost of achieving it are measured under one consistent policy.

This repository is self-contained. The simulation and metrics library (`basics_cdss`) is vendored, and a single seeded driver rebuilds the cohort, fits the models, and regenerates every number and figure that appears in the companion manuscript. Nothing is copied by hand from one place to another.

## Key results

All figures below come straight from `run_eval.py` (seed 42, synthetic digital-twin cohort, in-distribution only — no human subjects).

- On clean test data the base model is strong (accuracy 98.6%, baseline FNR 3.1%); the wrapper trims retained FNR to 1.1% while abstaining on under 2% of cases.
- Push the data harder and the unguarded baseline FNR climbs to 25.8% under severe MCAR and to 21.6% under value-dependent (MNAR) missingness — both well past the 5% target.
- Across clean, three missingness mechanisms, and a severity sweep, the wrapped service keeps retained-decision test FNR at or below 2.2%, paying for it with abstention that grows from ~2% to ~37%.
- At moderate MCAR, full automation lets 10 positives through; the wrapper misses 4 among retained cases and defers the rest.
- Swapping in a weaker base model (logistic regression) drove baseline FNR to 38.1%, and the LTT step declined to certify the target rather than return an unsafe threshold — the intended failure mode.

## Repository structure

```
Selective-CDSS/
├── run_eval.py              # COMPUTE entry: cohort → models → all experiments → results/ (numbers + figure arrays)
├── scripts/
│   └── generate_figures.py  # PLOTTING module: reads results/ and draws the figures (no recompute)
├── pubviz.py                # shared, byte-identical Top-Tier figure style (palette / rcParams / save_fig)
├── results/
│   └── real_results.json    # committed reference output (every manuscript number + persisted figure arrays)
├── figures/
│   ├── fig_risk_coverage.{pdf,png}
│   └── fig_ablation.{pdf,png}
├── src/basics_cdss/         # vendored simulation + metrics library (disease models, conformal, coverage-risk, harm)
├── requirements.txt
├── setup.py                 # installs deps + the vendored package
└── LICENSE
```

Compute and plotting are separated. `run_eval.py` trains the models and persists
**every number and every figure array** (coverage-risk curves, the bootstrap CI
band, the baseline curves, and the ablation series) to `results/real_results.json`.
`scripts/generate_figures.py` only **reads** that file and renders the figures via
`from pubviz import apply_pub_style, save_fig, PALETTE, load_results`, so the
figures can be restyled or redrawn at any time **without** retraining.

## Installation

```bash
git clone https://github.com/prof-chatchai/Selective-CDSS.git
cd Selective-CDSS
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .            # installs deps + the vendored basics_cdss package
```

## Reproducing the results

The testbed analyses of the earlier ICT Express version are in [`scripts/ictx/`](scripts/ictx/README.md). The real-data, baseline, matched-comparison, selection-bias and scorer-comparison (A10, A11) and net-benefit (A12) analyses of the manuscript "Certified false-negative control for selective clinical decision support under degraded data and site shift" are mapped to commands in the section *Reproducing the manuscript tables* below; the release for the manuscript is tag `v1.2.15`.

```bash
python run_eval.py                  # COMPUTE: fixed seed 42; ~1 min on a standard CPU workstation
python scripts/generate_figures.py  # PLOT ONLY: redraw figures from results/ (no retraining)
```

`run_eval.py` writes `real_results.json` (a root mirror plus the committed copy in `results/`) and, for convenience, calls the figure module at the end so a single command reproduces everything. The figures themselves are produced by `scripts/generate_figures.py`, which reads `results/real_results.json` and writes `fig_risk_coverage.{pdf,png}` and `fig_ablation.{pdf,png}` into both `figures/` and the repository root. Because the cohort, the train/calibration/test split, the random forest, the degradation operators, and the figure bootstrap are all seeded at 42, the JSON metrics and persisted figure arrays reproduce exactly run to run on the same machine. The PNG/PDF images depend on your matplotlib build, so the plotted data matches while the rendered bytes need not.

## Reproducing the manuscript tables

All commands run from the repository root with `python -I`. Real data are public
(PhysioNet/CinC Challenge 2019 v1.0.0, eICU-CRD demo v2.0.1) and are not stored in the repository;
`download_data.py` fetches and checksums them. Every analysis writes one JSON per run, so an
interrupted run can be resumed.

```bash
pip install -e .
python -I scripts/realdata/download_data.py data/physionet_sepsis2019
python -I scripts/realdata/build_features.py data/physionet_sepsis2019 data/physionet_sepsis2019/features_w6.csv.gz
```

| Manuscript item | Command (n_runs = 50 unless stated) | Output |
|---|---|---|
| Main ICU protocol (Table 3 of the manuscript) | `python -I scripts/realdata/run_realdata.py data/physionet_sepsis2019/features_w6.csv.gz results/realdata` | `results/realdata/` |
| Baselines, testbed and ICU (A5) | `python -I scripts/mlwa/run_mlwa.py real . <features> results/mlwa/real` and `... sim . results/mlwa/sim`, then `python -I scripts/mlwa/summarise.py results/mlwa` | `results/mlwa/` |
| Subgroups (A6) | `python -I scripts/mlwa/run_subgroups.py <features> results/mlwa/subgroups` | `results/mlwa/subgroups/` |
| Matched uncorrected rule (A7) | the A5 commands with the matched rule `tau_selemp` (`results/a7/{real,sim}/parts`) | `results/a7/` |
| Selection bias, simulated (A8) | `python -I scripts/mlwa/a8_selection_bias.py`, `a8_laws.py` | `results/a8/` |
| Selection bias, ICU scorers (A9) | `python -I scripts/realdata/a9_real_scorer_selection.py <features> results/a9/a9.json 2000` and `... results/a9/a9_seeds.json 1000 2026,2027,2028,2029,2030` | `results/a9/` |
| Further scorers and selective competitors (A10) | `python -I -W ignore scripts/realdata/a10_scorers_scrc.py <features> results/a10 50` | `results/a10/` |
| SCoRE comparison (A11, post hoc; plan in `scripts/realdata/A11.md`) | `python -I -W ignore scripts/realdata/a11.py <features>` (run from `scripts/realdata/`) | `results/a11/` |
| Net benefit of certification vs matched uncorrected rule (A12, post hoc; reads `results/a10/runs.csv`) | `python scripts/mlwa/a12_net_benefit.py`; macros: `python scripts/mlwa/make_a12_macros.py <out.tex>` | `results/a12/` |
| Workload per 1000 patients | `python -I scripts/mlwa/a7_workload.py results/a7/real/parts results/a7/workload.json` | `results/a7/workload.json` |
| Shift test, monitor, eICU (A1-A4) | `run_shift.py`, `run_monitor.py`, `run_shift_a4.py`, `run_eicu.py` in `scripts/realdata/` | `results/realdata_*`, `results/eicu*` |

To check the manuscript tables against the committed per-run results:

```bash
python -I scripts/mlwa/check_manuscript_numbers.py   # prints ALL CHECKS PASSED or the differences
```

`scripts/realdata/PROTOCOL.md` records the protocol and each addendum (A1-A11) with its date and
whether it was written before the corresponding run; A7-A11 were added after an editorial
comment and are post hoc.

## Results and figures

- `figures/fig_risk_coverage.png` — Selective FNR versus coverage under moderate MCAR. The acceptance-threshold and softmax-response (SR) curves are overlaid, a 95% bootstrap confidence band surrounds the SR curve, the safe (FNR ≤ 5%) region is shaded, the split-conformal singleton operating point is marked, and the LTT operating point sits inside the safe zone while still retaining about two-thirds of inputs.
- `figures/fig_ablation.png` — Two vertically-stacked panels sharing the MCAR-severity axis (clean → severe). The top panel contrasts baseline FNR (no abstention) against LTT-retained FNR with the 5% target line; the bottom panel shows the abstention rate. The take-away is the gap: the baseline line rises and crosses the 5% target while the retained line stays near the floor, with abstention in the lower panel climbing to absorb the degradation. (This replaces the earlier dual-axis chart — stacked aligned panels avoid the dual-axis scale ambiguity.)

Both figures are drawn from arrays persisted to `results/real_results.json` by `run_eval.py` (the coverage-risk and baseline curves, the bootstrap band, and the per-level ablation series), not from any table of pre-typed values. The plotting module recomputes nothing: it reads those arrays and renders them, so there are no hardcoded results in the figure code.

## Data

The cohort is fully synthetic: 1,140 simulated patient trajectories (380 each for sepsis, ARDS, and cardiac models from the vendored `basics_cdss` digital-twin library), 48 summary features, prevalence 0.34, split 570 / 285 / 285 for train / calibration / test. Degradation is applied with documented operators — a library noise operator plus MCAR, MAR, and MNAR missingness masks — so no real patient records are involved and no ethics approval is required.

## Citation

```bibtex
@article{tritham_selective_cdss,
  title  = {Risk-Controlled Selective Prediction for AI Decision Services under
            Degraded Data Quality},
  author = {Tritham, Chatchai and Snae Namahoot, Chakkrit},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

Released under the MIT License (see `LICENSE`). The vendored `basics_cdss` package belongs to the companion project [BASICS-CDSS](https://github.com/ChatchaiTritham/BASICS-CDSS).

## Contact

**Chatchai Tritham** — Department of Computer Science and Information Technology, Faculty of Science, Naresuan University, Phitsanulok 65000, Thailand. Email: chatchai.t@mail.rmutk.ac.th · ORCID: 0000-0001-7899-228X
**Chakkrit Snae Namahoot** — same affiliation. Email: chakkrits@nu.ac.th · ORCID: 0000-0003-4660-4590

## Portfolio relationship

| Repository | Role |
|---|---|
| BASICS-CDSS | Beyond-accuracy evaluation methodology |
| TRI-X | Framework-level package |
| ORASR | Routing and safety-action component |
| DRAS-5 | Dynamic risk-state component |
| SAFE-Gate | Safety-gated ensemble framework |
| SynDX | Synthetic validation and explainability evidence |
| SURgul | SRGL/governance reproducibility component |
| TRI-X-CDSS | Integration and implementation package |
| Selective-CDSS | Risk-controlled selective-prediction (abstention) component |
| Causal-CDSS | Causal-inference evaluation component |
| Beyond-Accuracy | Simulation-based safety/calibration evaluation framework |

## Relationship to our other repositories

The package under `src/basics_cdss/` is shared infrastructure: the same modules appear in
several of our repositories covering complementary aspects of clinical decision support
evaluation. Sharing it keeps one implementation of the common metric and simulation code
rather than four divergent copies.

What belongs to **this** study is the driver, the computed results and the figures:

- `run_eval.py` — seeded evaluation driver
- `results/real_results.json` — the computed results
- `figures/` — the figures

Anything under `src/basics_cdss/` that this study does not exercise is inherited from the
shared package and is not part of the results reported here.
