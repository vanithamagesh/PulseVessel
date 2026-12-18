# PulseVessel ablation v2, with the refinement safeguard (script v1.3)

Device(s) used: cuda.

## Regime: standard (200 complete clips)

Runs that stopped with an error (clip left out of every setting): none.

| Setting | Median error (px) | 90th percentile (px) | Within 2 px (%) | Error after jumps (px) | Fused AP | AP gain over single frame | Seconds per clip |
|---|---|---|---|---|---|---|---|
| full (N=256) | 1.05 | 3.62 | 76.2 | 2.39 | 0.9759 | +0.0049 | 2.2 |
| no annealing | 1.26 | 4.29 | 70.0 | 2.14 | 0.9631 | -0.0079 | 1.9 |
| no rescue | 1.14 | 5.47 | 71.7 | 5.82 | 0.9670 | -0.0040 | 2.1 |
| no rescue, no annealing | 1.35 | 7.51 | 65.2 | 11.47 | 0.9538 | -0.0172 | 1.8 |
| no ICP | 1.68 | 8.74 | 56.1 | 9.07 | 0.9576 | -0.0134 | 1.7 |
| no ICP, no annealing | 2.31 | 11.61 | 44.7 | 10.28 | 0.9421 | -0.0289 | 1.4 |
| N=64 | 1.29 | 4.41 | 69.1 | 2.33 | 0.9642 | -0.0068 | 2.1 |
| N=64, no annealing | 1.51 | 4.93 | 64.4 | 2.40 | 0.9473 | -0.0237 | 1.9 |
| N=1024 | 0.96 | 3.20 | 79.8 | 2.08 | 0.9767 | +0.0057 | 2.2 |
| N=1024, no annealing | 1.16 | 4.26 | 72.6 | 2.77 | 0.9696 | -0.0014 | 1.9 |
| N=16 | 1.54 | 4.89 | 62.6 | 2.20 | 0.9465 | -0.0245 | 2.1 |
| no anchor | 1.28 | 4.41 | 69.1 | 2.60 | 0.9585 | -0.0125 | 2.1 |
| log-odds pooling | 1.09 | 3.74 | 74.5 | 2.33 | 0.9740 | +0.0030 | 2.1 |

Frames after a jump (true step above 8 px): 376.

### Effect of annealing (paired by clip; negative error change and positive AP change favour annealing)

| With annealing | Without annealing | Change in clip median error, px (95% CI) | p | Change in clip 90th percentile error, px (95% CI) | p | Change in fused AP (95% CI) | p | Holm-adjusted p (error, p90, AP) |
|---|---|---|---|---|---|---|---|---|
| full (N=256) | no annealing | -0.235 (-0.297 to -0.176) | 5.47e-12 | -0.199 (-0.303 to -0.073) | 0.000803 | +0.0093 (+0.0081 to +0.0104) | 4.55e-30 | 4.38e-11, 0.00161, 6.36e-29 |
| no rescue | no rescue, no annealing | -0.277 (-0.353 to -0.219) | 3.23e-12 | -0.489 (-0.740 to -0.328) | 7.64e-09 | +0.0098 (+0.0086 to +0.0118) | 2.51e-23 | 2.91e-11, 2.29e-08, 3.01e-22 |
| no ICP | no ICP, no annealing | -0.522 (-0.701 to -0.375) | 1.51e-10 | -1.056 (-1.427 to -0.865) | 1.51e-09 | +0.0070 (+0.0053 to +0.0092) | 6.07e-13 | 1.05e-09, 6.03e-09, 6.67e-12 |
| N=64 | N=64, no annealing | -0.229 (-0.296 to -0.175) | 2.04e-10 | -0.203 (-0.297 to -0.084) | 0.00101 | +0.0146 (+0.0131 to +0.0164) | 2.92e-31 | 1.22e-09, 0.00161, 4.38e-30 |
| N=1024 | N=1024, no annealing | -0.179 (-0.236 to -0.140) | 2.07e-12 | -0.391 (-0.494 to -0.216) | 2.47e-10 | +0.0045 (+0.0036 to +0.0053) | 1.67e-25 | 2.07e-11, 1.23e-09, 2.18e-24 |

## Regime: strong (200 complete clips)

Runs that stopped with an error (clip left out of every setting): none.

| Setting | Median error (px) | 90th percentile (px) | Within 2 px (%) | Error after jumps (px) | Fused AP | AP gain over single frame | Seconds per clip |
|---|---|---|---|---|---|---|---|
| full (N=256) | 1.84 | 22.02 | 52.4 | 5.40 | 0.9476 | -0.0239 | 2.2 |
| no annealing | 2.22 | 24.62 | 47.3 | 6.14 | 0.9362 | -0.0353 | 1.9 |
| no rescue | 5.14 | 78.21 | 36.2 | 31.94 | 0.8767 | -0.0948 | 1.9 |
| no rescue, no annealing | 10.07 | 76.42 | 30.8 | 41.82 | 0.8173 | -0.1543 | 1.6 |
| no ICP | 8.53 | 45.29 | 23.4 | 22.17 | 0.8601 | -0.1114 | 1.7 |
| no ICP, no annealing | 11.56 | 48.82 | 19.6 | 23.42 | 0.8334 | -0.1382 | 1.3 |
| N=64 | 2.10 | 28.38 | 48.4 | 5.81 | 0.9344 | -0.0371 | 2.2 |
| N=64, no annealing | 2.36 | 30.79 | 44.0 | 5.63 | 0.9185 | -0.0530 | 1.9 |
| N=1024 | 1.86 | 18.34 | 52.3 | 5.41 | 0.9550 | -0.0165 | 2.3 |
| N=1024, no annealing | 1.95 | 19.34 | 50.8 | 5.53 | 0.9479 | -0.0236 | 1.9 |
| N=16 | 2.39 | 31.49 | 43.6 | 5.86 | 0.9203 | -0.0513 | 2.2 |
| no anchor | 2.22 | 22.30 | 46.9 | 6.12 | 0.9245 | -0.0470 | 2.2 |
| log-odds pooling | 1.90 | 24.57 | 51.3 | 5.81 | 0.9378 | -0.0337 | 2.2 |

Frames after a jump (true step above 8 px): 973.

### Effect of annealing (paired by clip; negative error change and positive AP change favour annealing)

| With annealing | Without annealing | Change in clip median error, px (95% CI) | p | Change in clip 90th percentile error, px (95% CI) | p | Change in fused AP (95% CI) | p | Holm-adjusted p (error, p90, AP) |
|---|---|---|---|---|---|---|---|---|
| full (N=256) | no annealing | -0.272 (-0.407 to -0.193) | 8.62e-05 | -0.411 (-0.732 to -0.053) | 0.0345 | +0.0084 (+0.0071 to +0.0102) | 1.79e-13 | 0.00069, 0.103, 2.32e-12 |
| no rescue | no rescue, no annealing | -0.520 (-0.983 to -0.298) | 0.000518 | -4.066 (-7.829 to -1.948) | 5.1e-05 | +0.0103 (+0.0081 to +0.0139) | 7.95e-14 | 0.00311, 0.000459, 1.11e-12 |
| no ICP | no ICP, no annealing | -1.570 (-2.359 to -0.928) | 2.08e-06 | -2.725 (-4.261 to -1.605) | 0.000258 | +0.0102 (+0.0063 to +0.0164) | 3.56e-08 | 2.29e-05, 0.0018, 4.27e-07 |
| N=64 | N=64, no annealing | -0.205 (-0.349 to -0.130) | 0.00116 | -0.379 (-0.710 to -0.146) | 0.019 | +0.0139 (+0.0121 to +0.0155) | 4.25e-17 | 0.00581, 0.0758, 6.38e-16 |
| N=1024 | N=1024, no annealing | -0.152 (-0.205 to -0.024) | 0.247 | -0.222 (-0.523 to +0.161) | 0.318 | +0.0033 (+0.0024 to +0.0043) | 9.14e-06 | 0.494, 0.494, 9.14e-05 |
