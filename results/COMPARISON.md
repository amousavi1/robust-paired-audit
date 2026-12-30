# Numerical comparison

All numbers below were produced by `python experiments/run_all.py` in this repository. Errors are in percentage points.

## Table 1 reconstruction, 5,000 replicates

| Estimator | Add FPR | Add TPR | OR FPR | OR TPR | XOR FPR | XOR TPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired only | 4.93 | 5.36 | 7.46 | 6.00 | 7.58 | 7.82 |
| Product marginals | 2.24 | 2.12 | 14.55 | 21.77 | 28.59 | 24.10 |
| X control | 3.52 | 3.59 | 6.19 | 5.40 | 7.70 | 7.99 |
| Z control | 3.84 | 4.19 | 6.12 | 4.52 | 7.69 | 7.95 |
| Two controls | 2.22 | 2.08 | 4.60 | 4.17 | 8.09 | 8.47 |
| EM | 2.22 | 2.08 | 4.52 | 4.03 | 7.64 | 7.86 |
| Oracle controls | 2.21 | 2.06 | 4.49 | 3.96 | 7.58 | 7.82 |
| PPI++ X | 3.51 | 3.56 | 6.18 | 5.37 | 7.68 | 7.93 |
| PPI++ Z | 3.81 | 4.17 | 6.11 | 4.49 | 7.68 | 7.92 |

The two-control correction is the proposed incomplete-data estimator. PPI++ with one modality is close to the corresponding single-control estimator. Product marginals remain badly biased for OR and XOR.

## Oracle allocation at 480 pairs

| Rule | Equal | Weights | Neyman | Proposed greedy |
| --- | ---: | ---: | ---: | ---: |
| Additive | 2.26 | 2.00 | 2.03 | 1.80 |
| OR | 4.55 | 3.95 | 3.77 | 3.64 |
| XOR | 7.83 | 6.24 | 6.21 | 6.20 |

## Pilot study, 5,000 pilots, 360 fresh pairs

| Rule | Equal | Weights | Neyman | Proposed greedy |
| --- | ---: | ---: | ---: | ---: |
| Additive | 2.37 | 2.15 | 2.18 | 1.93 |
| OR | 5.13 | 4.47 | 4.27 | 4.32 |
| XOR | 9.84 | 7.79 | 7.77 | 7.93 |

## Table 2 validation, OR rule

Equal allocation at 480 pairs: 4.66. Weight allocation: 4.10.

| p | Covered | Changes | Nominal harm | Nominal | Robust | Direct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1000 | 7 | 640 | 8.49 | 4.66 | 4.35 |
| 25 | 998 | 971 | 5 | 4.11 | 4.40 | 3.72 |
| 100 | 995 | 1000 | 0 | 4.02 | 4.15 | 3.15 |
| 400 | 995 | 1000 | 0 | 3.98 | 4.10 | 2.87 |

## MotionSense stairs, 50 splits

Mean held-out accuracy: 85.29%. Windows: 4,842. Pairs: 180–264. Single-modality records: 1,518–1,694.

| Design | Error |
| --- | ---: |
| Paired only, equal | 6.67 |
| Paired only, fitted | 6.70 |
| Unit correction, equal | 4.66 |
| Reference correction, equal | 4.64 |
| Regularized correction, equal | 4.63 |
| Regularized correction, fitted | 4.69 |
| Regularized correction, protected | 4.70 |
| Weight allocation, frozen regularized controls | 4.61 |
| Neyman allocation, frozen regularized controls | 4.13 |
| Oracle coefficients, equal | 4.38 |
| Oracle allocation | 3.73 |

## Diabetes benchmark

Training median 142.5. Audit accuracy 72.26%.

BMI partition:

| B | Paired | Ref | Equal | Weights | rho=0 | rho=0.10 | rho=0.25 | Oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 22.48 | 18.40 | 17.20 | 17.03 | 15.77 | 15.77 | 16.14 | 12.97 |
| 48 | 15.30 | 12.34 | 12.08 | 11.95 | 10.54 | 11.04 | 11.04 | 8.85 |
| 72 | 11.98 | 9.57 | 9.63 | 9.28 | 8.11 | 8.53 | 8.57 | 6.80 |

The paired-only and equal-count BMI columns match the manuscript. The remaining Table 5 columns are the values produced by this implementation of the stated protocol.

## RAVDESS

Speech-only counts match the manuscript: 384 anger/calm records and 1,248 activation records. Tables 3 and 4 for the audiovisual tasks require the original 45-dimensional audio features and 2,048-dimensional video features, which are not redistributed here.
