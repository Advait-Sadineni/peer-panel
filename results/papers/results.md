# Results: papers (300 papers finished by every condition; always-Reject baseline = 0.570)

| condition | acc | macro-F1 | AUROC | Spearman vs human | MAE vs human | accept rate | calls | tokens/paper | unparsed | disc. skipped |
|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.560 | 0.540 | 0.595 | 0.311 | 1.18 | 0.78 | 1.0 | 11.4k | 0 | 0% |
| single_x4 | 0.580 | 0.572 | 0.677 | 0.364 | 1.19 | 0.70 | 4.1 | 46.1k | 0 | 0% |
| panel | 0.673 | 0.659 | 0.663 | 0.367 | 1.04 | 0.36 | 4.0 | 45.8k | 0 | 0% |
| panel_disc | 0.670 | 0.649 | 0.650 | 0.280 | 1.09 | 0.33 | 9.0 | 53.9k | 0 | 0% |
| panel_fast | 0.637 | 0.631 | 0.637 | 0.321 | 1.05 | 0.45 | 5.8 | 48.8k | 0 | 81% |

## Paired bootstrap gain over `single` (95% CI, 2,000 resamples)

| condition | accuracy gain | Spearman gain |
|---|---|---|
| panel | +0.113 [+0.043, +0.190] | +0.055 [-0.029, +0.135] |
| panel_disc | +0.109 [+0.033, +0.183] | -0.032 [-0.133, +0.073] |
| panel_fast | +0.076 [+0.010, +0.143] | +0.009 [-0.089, +0.108] |
| single_x4 | +0.020 [-0.033, +0.073] | +0.054 [-0.036, +0.145] |

Discussion round (1200 reviewer-paper pairs): 29 raised, 472 lowered, 699 kept; mean shift -0.41.
- novelty: changed 58%, mean shift -0.69
- methodology: changed 24%, mean shift -0.18
- experiments: changed 44%, mean shift -0.52
- clarity: changed 41%, mean shift -0.27
