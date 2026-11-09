# Results: papers (5 papers finished by every condition; always-Reject baseline = 0.800)

| condition | acc | macro-F1 | AUROC | Spearman vs human | MAE vs human | accept rate | calls | tokens/paper | unparsed | disc. skipped |
|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.400 | 0.286 | 0.250 | 0.229 | 2.03 | 0.40 | 1.4 | 15.8k | 1 | 0% |
| single_x4 | 0.400 | 0.400 | 0.750 | 0.889 | 1.84 | 0.80 | 4.4 | 48.9k | 0 | 0% |
| panel | 1.000 | 1.000 | 1.000 | 0.947 | 1.53 | 0.20 | 4.2 | 47.0k | 0 | 0% |
| panel_disc | 0.800 | 0.444 | 0.875 | 0.889 | 1.21 | 0.00 | 9.6 | 59.2k | 2 | 0% |
| panel_fast | 0.800 | 0.444 | 0.875 | 0.592 | 1.53 | 0.00 | 6.4 | 53.8k | 2 | 80% |

## Paired bootstrap gain over `single` (95% CI, 2,000 resamples)

| condition | accuracy gain | Spearman gain |
|---|---|---|
| panel | +0.596 [+0.200, +1.000] | +nan [+0.000, +1.080] |
| panel_disc | +0.392 [+0.000, +0.800] | +0.619 [-1.000, +1.968] |
| panel_fast | +0.392 [+0.000, +0.800] | +0.365 [-1.000, +1.364] |
| single_x4 | -0.001 [-0.600, +0.600] | +0.629 [+0.000, +1.070] |

Discussion round (20 reviewer-paper pairs): 1 raised, 9 lowered, 10 kept; mean shift -0.45.
- novelty: changed 60%, mean shift -0.60
- methodology: changed 20%, mean shift -0.20
- experiments: changed 80%, mean shift -0.60
- clarity: changed 40%, mean shift -0.40
