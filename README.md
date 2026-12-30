# Robust paired-measurement allocation for multimodal fairness audits

Code for *Robust Allocation of Paired Measurements for Multimodal Fairness Audits*.

The package implements the two-control incomplete-data correction, the exact integer allocation of Theorem 2, the protected floors of Proposition 2, and the robust excess-variance solver of Theorem 3. It also includes the literature baselines used for comparison:

- paired-only complete-case estimation
- product of estimated marginals
- single-modality controls
- Cannings–Fan two-control correction
- expectation–maximization on the four cell probabilities
- oracle population coefficients
- prediction-powered inference / PPI++
- equal allocation
- weight-only allocation
- Neyman allocation for signed group-metric differences
- exact greedy integer allocation
- robust allocation under interval uncertainty

## Install

```bash
python -m pip install -r requirements.txt
```

Python 3.10 or later is required. The diabetes benchmark is loaded from scikit-learn. MotionSense is downloaded from the public repository when the local cache is absent.

## Reproduce the experiments

```bash
python -m pytest tests
python experiments/run_all.py
```

A short smoke run is available:

```bash
python experiments/run_all.py --quick
```

Numerical outputs are written to `results/`. The literature comparison is summarized in `results/COMPARISON.md`.

## Data

- Diabetes: `sklearn.datasets.load_diabetes`.
- MotionSense: [mmalekzadeh/motion-sense](https://github.com/mmalekzadeh/motion-sense). Set `MOTIONSENSE_ROOT` if the files already exist locally.
- RAVDESS: speech-only record counts are checked in `robust_audit/ravdess.py`. Tables 3 and 4 for anger and activation require the original 45-dimensional audio features and 2048-dimensional video features, which are not redistributed here. Place matched files in a directory and call `robust_audit.ravdess.load_feature_tables`.

## Layout

```
robust_audit/     estimators, allocation, robust solver, data pipelines
experiments/      Monte Carlo and real-data runners
tests/            analytic identities and allocation checks
results/          saved numerical output
```

## Citation

If you use this code, cite the accompanying manuscript on robust allocation of paired measurements for multimodal fairness audits.
