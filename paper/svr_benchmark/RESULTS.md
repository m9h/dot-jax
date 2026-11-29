## E1 Crossing of the small and the large lam2

| probe | crossing, source distribution | paper | crossing, reached cortex | paper | gain of the small lam2 below, typical / largest (mm) | gain of the large lam2 above, largest (mm) |
|---|---|---|---|---|---|---|
| sparse | 88 | 85 | 87 | 96 | 6.7 / 23.9 | 6.3 |
| medium | 83 | 79 | 75 | 92 | 6.9 / 18.1 | 7.5 |
| high | 81 | 76 | 72 | 88 | 6.5 / 11.0 | 7.8 |

## E2 Default settings (lam1 = 0.01, lam2 = 0.1), median peak error in mm

| probe | sources | well covered | moderate | poor | all |
|---|---|---|---|---|---|
| sparse | least | 47.0 | 72.9 | 110.7 | 64.1 |
| sparse | median | 12.4 | 22.6 | 111.9 | 16.3 |
| sparse | most | 6.7 | 12.6 | 104.8 | 8.9 |
| medium | least | 54.8 | 73.7 | 110.0 | 69.6 |
| medium | median | 11.4 | 37.4 | 114.0 | 15.2 |
| medium | most | 4.0 | 10.6 | 113.3 | 6.5 |
| high | least | 61.2 | 76.0 | 106.3 | 71.6 |
| high | median | 10.0 | 46.5 | 109.7 | 14.4 |
| high | most | 2.8 | 9.2 | 110.2 | 4.7 |

Effective resolution (mm), median-sensitivity sources, well-covered networks

| probe | median | 5th percentile |
|---|---|---|
| sparse | 46.6 | 28.6 |
| medium | 33.5 | 20.0 |
| high | 27.2 | 15.1 |

By network, median-sensitivity sources

| probe | Somatomotor | Control | DorsalAttention | Visual | Default | SalVentAttn | Limbic |
|---|---|---|---|---|---|---|---|
| sparse | 13.7 | 12.8 | 11.0 | 26.6 | 17.8 | 42.0 | 111.9 |
| medium | 11.9 | 11.7 | 10.0 | 18.4 | 18.3 | 54.8 | 114.0 |
| high | 10.9 | 9.7 | 8.5 | 27.6 | 40.6 | 61.2 | 109.7 |

## E3 Choosing the regularisation: held-out peak error in mm

### sparse probe (1500 sources in 500 held-out parcels)

| rule | mean | median | mean, least | mean, median | mean, most | median, median | mean difference to the tuned rank rule (95 % interval) |
|---|---|---|---|---|---|---|---|
| default (0.01, 0.1) | 46.16 | 18.76 | 63.17 | 42.97 | 32.36 | 16.47 | +11.06 (+9.81, +12.34) |
| global lam2, grid | 39.20 | 18.41 | 47.61 | 37.50 | 32.49 | 16.01 | +4.09 (+3.50, +4.70) |
| global (lam1, lam2), grid | 37.09 | 15.25 | 45.48 | 35.67 | 30.11 | 12.18 | +1.98 (+0.92, +3.05) |
| rank rule, paper crossing (0.001 / 0.1) | 39.85 | 12.66 | 53.67 | 38.22 | 27.67 | 10.66 | +4.75 (+3.69, +5.83) |
| rank rule, paper crossing (0.001 / 1) | 40.05 | 12.77 | 53.67 | 38.39 | 28.10 | 11.29 | +4.95 (+3.89, +6.05) |
| rank rule, tuned | 35.11 | 9.56 | 45.12 | 34.27 | 25.95 | 8.28 |  |
| rank rule, tuned with lam1 | 33.41 | 8.29 | 43.33 | 32.06 | 24.85 | 7.30 | -1.70 (-2.73, -0.62) |
| per decile (lam1, lam2), grid | 31.91 | 6.42 | 42.21 | 31.36 | 22.18 | 5.57 | -3.19 (-3.99, -2.40) |
| oracle (lam1, lam2) per source (bound) | 21.66 | 3.11 | 29.97 | 20.69 | 14.32 | 2.79 | -13.45 (-14.61, -12.35) |
| global (lam1, lam2), gradient | 37.16 | 14.35 | 46.20 | 35.69 | 29.59 | 11.37 | +2.05 (+1.03, +3.07) |
| global curve, gradient | 37.27 | 15.44 | 45.81 | 35.74 | 30.24 | 12.21 | +2.16 (+1.11, +3.19) |
| per decile (lam1, lam2), gradient | 33.21 | 7.34 | 43.41 | 32.74 | 23.47 | 6.57 | -1.90 (-2.91, -0.90) |
| per decile curve, gradient | 32.35 | 7.53 | 42.84 | 32.13 | 22.08 | 7.14 | -2.76 (-3.76, -1.72) |

Chosen settings:

- global (lam1, lam2), grid: {'lam1': 10.0, 'lam2': 1e-06}
- rank rule, tuned: {'crossing': 60.0, 'low': 1e-08, 'high': 0.0031622776601683794}
- rank rule, tuned with lam1: {'crossing': 60.0, 'low': [10.0, 1e-08], 'high': [1.0, 0.0031622776601683794]}
- global (lam1, lam2), gradient: {'lam1': 2.793268611624896, 'lam2': 2.8002754855935893e-06}
- per decile (lam1, lam2), grid: (0.00316, 1.0e-08); (0.316, 1.0e-08); (0.1, 1.0e-08); (10, 1.0e-08); (3.16, 1.0e-08); (3.16, 1.0e-06); (10, 1.0e-04); (1, 1.0e-03); (1, 3.2e-02); (1, 3.2e-01)
- per decile (lam1, lam2), gradient: (0.11, 8.0e-09); (3.13, 2.9e-07); (2.24, 9.8e-07); (4.55, 3.0e-07); (1.23, 4.9e-08); (0.633, 6.4e-06); (0.00178, 7.1e-05); (0.00833, 1.8e-03); (0.209, 1.8e-02); (0.329, 2.0e-01)

### medium probe (1500 sources in 500 held-out parcels)

| rule | mean | median | mean, least | mean, median | mean, most | median, median | mean difference to the tuned rank rule (95 % interval) |
|---|---|---|---|---|---|---|---|
| default (0.01, 0.1) | 47.20 | 18.74 | 65.87 | 44.41 | 31.32 | 15.31 | +9.44 (+8.00, +10.84) |
| global lam2, grid | 41.91 | 18.48 | 50.28 | 40.12 | 35.34 | 14.80 | +4.15 (+3.42, +4.89) |
| global (lam1, lam2), grid | 33.47 | 13.74 | 42.67 | 29.85 | 27.90 | 10.43 | -4.28 (-5.91, -2.66) |
| rank rule, paper crossing (0.001 / 0.1) | 42.78 | 11.99 | 57.78 | 40.24 | 30.33 | 9.37 | +5.03 (+3.89, +6.20) |
| rank rule, paper crossing (0.001 / 1) | 42.86 | 12.02 | 57.79 | 40.41 | 30.36 | 9.60 | +5.10 (+3.96, +6.28) |
| rank rule, tuned | 37.76 | 9.55 | 49.82 | 36.26 | 27.20 | 8.09 |  |
| rank rule, tuned with lam1 | 29.82 | 6.62 | 39.89 | 27.93 | 21.62 | 6.03 | -7.94 (-9.49, -6.42) |
| per decile (lam1, lam2), grid | 28.40 | 3.98 | 38.45 | 26.23 | 20.51 | 3.74 | -9.36 (-10.86, -7.96) |
| oracle (lam1, lam2) per source (bound) | 16.66 | 2.54 | 23.34 | 15.69 | 10.96 | 2.35 | -21.09 (-22.64, -19.59) |
| global (lam1, lam2), gradient | 33.73 | 12.58 | 42.91 | 30.88 | 27.40 | 9.42 | -4.02 (-5.64, -2.41) |
| global curve, gradient | 33.50 | 13.08 | 42.92 | 30.73 | 26.84 | 9.97 | -4.26 (-5.86, -2.66) |
| per decile (lam1, lam2), gradient | 29.24 | 4.80 | 40.18 | 26.68 | 20.87 | 4.21 | -8.51 (-10.10, -6.93) |
| per decile curve, gradient | 28.06 | 4.13 | 38.27 | 26.16 | 19.76 | 3.75 | -9.69 (-11.23, -8.22) |

Chosen settings:

- global (lam1, lam2), grid: {'lam1': 10.0, 'lam2': 1e-06}
- rank rule, tuned: {'crossing': 55.0, 'low': 1e-08, 'high': 0.0031622776601683794}
- rank rule, tuned with lam1: {'crossing': 60.0, 'low': [1.0, 1e-08], 'high': [1.0, 0.0031622776601683794]}
- global (lam1, lam2), gradient: {'lam1': 1.7351991954648327, 'lam2': 3.0642584105464342e-06}
- per decile (lam1, lam2), grid: (0.01, 1.0e-08); (0.0316, 1.0e-08); (3.16, 1.0e-08); (1, 1.0e-08); (3.16, 1.0e-08); (1, 1.0e-06); (1, 1.0e-04); (1, 3.2e-03); (1, 3.2e-02); (0.0316, 1.0e+00)
- per decile (lam1, lam2), gradient: (4.32, 5.7e-08); (0.711, 1.2e-07); (5.26, 5.1e-08); (3.72, 3.6e-07); (1.28, 5.5e-07); (0.266, 1.0e-06); (0.0477, 2.8e-05); (0.114, 1.8e-03); (0.00058, 2.8e-02); (0.0232, 3.3e-01)

### high probe (1500 sources in 500 held-out parcels)

| rule | mean | median | mean, least | mean, median | mean, most | median, median | mean difference to the tuned rank rule (95 % interval) |
|---|---|---|---|---|---|---|---|
| default (0.01, 0.1) | 48.23 | 35.34 | 66.05 | 46.17 | 32.46 | 15.65 | +5.40 (+3.79, +7.01) |
| global lam2, grid | 48.62 | 41.59 | 64.08 | 44.91 | 36.88 | 21.32 | +5.80 (+4.38, +7.20) |
| global (lam1, lam2), grid | 32.63 | 15.89 | 39.20 | 31.20 | 27.50 | 12.65 | -10.19 (-12.18, -8.22) |
| rank rule, paper crossing (0.001 / 0.1) | 47.08 | 39.02 | 65.01 | 42.86 | 33.37 | 11.94 | +4.25 (+2.83, +5.72) |
| rank rule, paper crossing (0.001 / 1) | 47.11 | 39.02 | 65.02 | 43.11 | 33.19 | 11.94 | +4.28 (+2.85, +5.73) |
| rank rule, tuned | 42.83 | 30.74 | 58.11 | 39.79 | 30.57 | 13.86 |  |
| rank rule, tuned with lam1 | 28.59 | 6.44 | 38.02 | 27.93 | 19.80 | 6.81 | -14.24 (-16.09, -12.44) |
| per decile (lam1, lam2), grid | 26.99 | 3.39 | 36.62 | 26.49 | 17.87 | 3.34 | -15.83 (-17.59, -14.10) |
| oracle (lam1, lam2) per source (bound) | 13.45 | 2.23 | 19.07 | 12.46 | 8.82 | 1.95 | -29.37 (-31.23, -27.50) |
| global (lam1, lam2), gradient | 32.97 | 12.81 | 40.78 | 31.34 | 26.79 | 9.87 | -9.86 (-11.79, -7.98) |
| global curve, gradient | 32.60 | 13.30 | 40.18 | 31.01 | 26.61 | 10.58 | -10.23 (-12.10, -8.39) |
| per decile (lam1, lam2), gradient | 28.10 | 3.44 | 37.99 | 27.41 | 18.90 | 3.25 | -14.72 (-16.52, -12.95) |
| per decile curve, gradient | 27.61 | 3.17 | 37.30 | 27.05 | 18.46 | 3.03 | -15.22 (-16.98, -13.48) |

Chosen settings:

- global (lam1, lam2), grid: {'lam1': 3.1622776601683795, 'lam2': 1e-07}
- rank rule, tuned: {'crossing': 50.0, 'low': 1e-08, 'high': 0.01}
- rank rule, tuned with lam1: {'crossing': 65.0, 'low': [3.1622776601683795, 1e-08], 'high': [0.01, 0.03162277660168379]}
- global (lam1, lam2), gradient: {'lam1': 2.9803318874783837, 'lam2': 2.304686116214938e-06}
- per decile (lam1, lam2), grid: (0.1, 1.0e-08); (0.01, 1.0e-08); (3.16, 1.0e-08); (10, 1.0e-08); (3.16, 1.0e-07); (0.316, 1.0e-06); (0.1, 1.0e-04); (0.0316, 3.2e-03); (0.01, 1.0e-01); (0.01, 1.0e+00)
- per decile (lam1, lam2), gradient: (0.687, 1.3e-08); (0.0295, 4.0e-07); (6.92, 2.1e-06); (3.23, 9.3e-08); (1.79, 2.7e-08); (0.165, 1.3e-06); (0.0323, 1.1e-04); (0.0204, 2.9e-03); (0.0107, 5.3e-02); (0.00921, 2.3e-01)

### Paired differences in held-out mean peak error, mm (95 % interval)

| first rule minus second rule | sparse | medium | high |
|---|---|---|---|
| per decile curve, gradient minus rank rule, paper crossing (0.001 / 0.1) | -7.50 (-8.80, -6.27) | -14.72 (-16.39, -13.03) | -19.47 (-21.28, -17.60) |
| per decile curve, gradient minus rank rule, tuned with lam1 | -1.06 (-2.00, -0.13) | -1.75 (-2.48, -1.07) | -0.98 (-1.76, -0.19) |
| per decile curve, gradient minus per decile (lam1, lam2), grid | +0.44 (-0.39, +1.28) | -0.33 (-1.16, +0.47) | +0.61 (-0.11, +1.33) |
| per decile curve, gradient minus per decile (lam1, lam2), gradient | -0.86 (-1.75, +0.07) | -1.18 (-1.83, -0.57) | -0.50 (-0.99, +0.02) |
| global (lam1, lam2), gradient minus global (lam1, lam2), grid | +0.07 (-0.32, +0.47) | +0.26 (-0.24, +0.77) | +0.34 (-0.22, +0.93) |
| global curve, gradient minus global (lam1, lam2), gradient | +0.11 (-0.30, +0.51) | -0.24 (-0.75, +0.27) | -0.37 (-1.19, +0.44) |
| global (lam1, lam2), gradient minus rank rule, paper crossing (0.001 / 0.1) | -2.69 (-3.94, -1.50) | -9.05 (-10.82, -7.31) | -14.11 (-16.11, -12.03) |

