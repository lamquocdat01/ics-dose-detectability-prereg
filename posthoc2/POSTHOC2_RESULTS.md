# Post hoc analyses with a hashed note (N03) - results

**Status: POST HOC.** No result below was preregistered; none changes a gate label (H1 PASS; H2 STABLE at the pooled level, secondary LoD50 criterion not met; H3 INCONCLUSIVE; H4, H5 NOT MET; H6 PASS; R1 FAIL; R2 FAIL; R4 ESTIMABLE; R3 descriptive with a forecast; PRONTO N/A).

- Plan: `NOTE_POSTHOC2.md`, SHA-256 `6095e37267018eae6832d7817e329800076b6a703be223d69c94db2cc73ed4f9`, recorded 2026-12-21 15:05:00 +07:00 before any computation (`NOTE_POSTHOC2_HASH.txt`); the script asserts the hash.
- Inputs: released result tables only (read, not written). No detector re-run, no process data opened, PRONTO not touched.
- Seed 20261220 (one generator per block). Script: `tools/posthoc2.py` (+ `tools/posthoc2_a3b.py` for the A3b draws).
- Solver check for A3 (rule of the note): count of estimable detectors reproduced 14/14; largest width difference 5.4e-04 (limit 1e-3); largest LoD50 difference 4.2e-04 (limit 1e-4) -> **check failed**. As the note prescribes, A3 used the hashed estimator (scikit-learn) with 2,000 resamples in A3a and 200 per draw in A3b.

## A1. Is H1 circular? (HAI 23.05, own ruler, main cell T_orc_E2)

| Quantity | Value | 95 % CI | Reading fixed in advance | Result |
|---|---|---|---|---|
| rho(log2 D, detection fraction) | 0.792 | [0.674; 0.873] | - | (= H1) |
| rho(attack length, detection fraction) | 0.185 | [-0.111; 0.472] | - | - |
| Difference dose - length (paired bootstrap) | 0.608 | [0.331; 0.891] | CI above 0 -> dose adds beyond length | yes |
| Partial rho(dose, detection given length) | 0.786 | [0.655; 0.871] | >= 0.50 -> not reducible to length | yes |
| H1 over 10 detectors (not range/zmax/mahal/pca) | 0.741 | [0.593; 0.843] | p one-sided 0.00010 | - |
| H1 over 4 simple detectors | 0.774 | [0.615; 0.874] | p one-sided 0.00010 | - |
| A1d: validation-threshold cell T_pt | 0.800 | - | n 52, p 0.0005 | main cell 0.792 |

rho(dose, length) = 0.290; attack length median 131.5 s (range 55-2051 s). max|z|: computed under addendum 1 (section A1e below).

## A1e. max|z| baseline (addendum 1 of the note, hashed before reading process data)

rho(max|z|, p) = 0.818 [0.691; 0.891]; dose - max|z| = -0.026 [-0.126; 0.083] -> dose and max|z| comparable on this sample; partial rho(dose, p | max|z|) = 0.370 [0.023; 0.631] -> some; rho(dose, max|z|) = 0.819; 20 constant tags excluded; seed 20261222. Files `a1e_maxz.json`, `a1e_maxz_attacks.csv`.

## A2. R1/R2 within faults (TEP Mode 1)

| Level : outcome | rho_strat | 95 % CI (bootstrap over faults) | faults / units |
|---|---|---|---|
| cell:det_rate | 0.709 | [0.498; 0.861] | 27 / 108 |
| cell:log2D_med | 0.467 | [0.215; 0.681] | 27 / 108 |
| run:det_rate | 0.412 | [0.303; 0.514] | 27 / 2160 |
| run:log2D | 0.329 | [0.194; 0.465] | 27 / 2160 |

Reading fixed in advance: rho_strat >= 0.50 at cell level = clear within-fault relation. Detection rate: **yes** ; dose: **no**. Consequence for the text (rule of the revision request): the manuscript does not say "does not recover severity"; it says the pooled preregistered tests failed and the within-fault relation is post hoc.

A2b: faults 27; non-decreasing detection rate 14, non-decreasing dose 11, flat dose (range < 1 log2) 17; median per-fault rho 0.800 (detection) / 0.600 (dose); largest difference to released R2 per_fault 0.0e+00. Per fault: `a2_by_fault.csv`; per group: `a2_by_group.csv`.

| Group | faults | flat dose | mono det | mono dose |
|---|---|---|---|---|
| Bathelt (IDV21-28) | 8 | 5 | 4 | 3 |
| random variation (IDV8-12) | 5 | 3 | 4 | 2 |
| slow drift (IDV13) | 1 | 1 | 0 | 0 |
| step (IDV1-7) | 6 | 2 | 6 | 4 |
| sticking valve (IDV14-15) | 2 | 1 | 0 | 2 |
| unknown type (IDV16-20) | 5 | 5 | 0 | 0 |

A2c: share of runs with D < 1 by window (each window with its own c; main-window c reproduced 1.0129). File `a2_windows.csv`.

| Window | c | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| R_main | 1.013 | 0.662 | 0.541 | 0.498 | 0.494 |
| R_s1_W100 | 1.485 | 0.443 | 0.336 | 0.327 | 0.319 |
| R_s2_whole | 1.803 | 0.377 | 0.293 | 0.287 | 0.287 |

## A3. Detection limits

A3a (HAI 23.05, R4 rule: width of 90 % CI <= 3.5 log2, <= 5 % non-finite): **2/14** detectors on the common ruler (A1 bootstrap), **0/14** on the own ruler (R4 procedure, 2,000 resamples). R4 needs 8. File `a3_hai_r4_rule.csv`.

A3b (TEP, 1000 draws of 52 runs, one run in each of 52 distinct cells, 200 bootstrap resamples per draw): detectors meeting the rule median **14** of 14, 5-95 % 13-14; share of draws >= 8: 100.0 %. Reading fixed in advance: median >= 8 -> sample size alone does not explain the TEP/HAI contrast. File `a3_tep_subsample52.csv`.

A3c (TEP released LoD50 by dose band): [0,2): 12; [2,5): 1; <0: 1 detectors; runs by band: <0: 1220; [0,2): 572; [2,5): 367; >=5: 61. File `a3_tep_lod50_bands.csv`.

## Use in the manuscript
Every number above that appears in the manuscript is a macro `\pz...` in `numbers.tex`, traced in `NUMBERS_TRACE.csv` to `posthoc2.json`.
