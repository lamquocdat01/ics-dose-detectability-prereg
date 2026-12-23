# Post hoc analyses, round 2 (N03) — written before any computation

Status: **post hoc**. Requested after a blind review of the first manuscript draft. None of these analyses was
preregistered; none changes any gate label (H1–H6, G0, G0-T, R1–R4). All results are reported whatever they show.

Inputs (read only; no raw process data, no detector re-run): `l1/run_2305/h1_attacks_main.csv`, `l1/run_2305/gates.json`,
`l1x/a1_lod50_bootstrap_KHAMPHA.csv`, `l1t/run_tep/cells_main.csv`, `l1t/run_tep/runs_main.csv`, `l1t/run_tep/pseudo.csv`,
`l1t/run_tep/detectors_main.csv`, `l1t/run_tep/gates.json`. Functions of the hashed code may be imported read-only.

Seed: **20261220**, one `numpy.random.default_rng(20261220)` per analysis block, created in the order A1, A2, A3
(A1: generator g1; A2: g2; A3: g3, each `default_rng(20261220)`), so that a block can be rerun alone.
Bootstrap: 2,000 resamples, percentile 95 % interval (2.5th–97.5th percentiles) unless stated. Permutation tests: 10,000
permutations, one-sided, p = (1 + #{perm ≥ observed}) / (1 + 10,000).

Spearman ρ = Pearson correlation of average ranks (`scipy.stats.spearmanr`).

## A1. Is H1 circular? (HAI 23.05, 52 attacks with finite dose, main cell)

Unit: attack. Outcome p = fraction of the 14 detectors that detected the attack (column `p`).

- **A1a. Trivial baselines.** ρ(p, baseline) for (i) attack length L = e − s (seconds) and (ii) max |z| over tags.
  Max |z| per attack is **not in any released result file** (column `zmax` is the detection of the z-score detector, 0/1);
  computing it needs raw process data, which this round may not open → recorded as "to be analysed later", not computed.
  Reported: ρ(p, log2 D) (0.792, reproduced), ρ(p, L), their difference Δ = ρ_dose − ρ_L, with a paired bootstrap over
  attacks (same resamples for both) giving 95 % intervals of ρ_dose, ρ_L and Δ.
  Reading fixed now: the dose adds information beyond length if the 95 % interval of Δ lies above 0.
- **A1b. Partial Spearman** of log2 D and p controlling for log L: Pearson correlation of the residuals of rank(log2 D)
  and rank(p) after linear regression on rank(L). Bootstrap 95 % interval over attacks. Reading: partial ρ ≥ 0.50
  (the H1 pass value) = the ranking does not reduce to attack length.
- **A1c. Detector subsets.** p recomputed as the mean detection over (i) the 10 detectors other than range, zmax, mahal,
  pca ("learned and sequential": iforest, hbos, knn, lof, ridge, ae, gru, cnn, usad, cusum — note that cusum and hbos are
  not learned models in the strict sense; the split follows the request) and (ii) the 4 detectors range, zmax, mahal, pca.
  For each: ρ with log2 D, one-sided permutation p (10,000), bootstrap 95 % interval. Reading: each subset is read
  against the H1 values (ρ ≥ 0.50, p ≤ 0.01), descriptively.
- **A1d. Validation threshold cell.** Report the existing point-threshold cell (threshold set on validation blocks,
  `gates.json` H1.cells.T_pt: ρ 0.800, p, n) next to the main cell. No new computation; the main cell stays the main cell.

## A2. R1 and R2 within faults (Tennessee Eastman Mode 1)

Faults: those with four valid cells (as R1/R2; cells with finite `det_rate` and `log2D_med` in `cells_main.csv`).

- **A2a. Stratified Spearman.** For outcome y ∈ {cell detection rate, median cell log2 D}: within each fault, rank
  magnitude and y (average ranks), subtract the within-fault mean rank, pool over faults, Pearson correlation of the
  pooled centred ranks = ρ_strat. Computed at cell level (4 cells per fault) and, as a second view, at run level
  (runs_main.csv: run detection fraction `det_rate` and run `log2D`, runs with finite log2D in valid cells).
  Bootstrap over faults (resample faults with replacement, 2,000): 95 % interval.
  Reading fixed now (as in the request): **ρ_strat ≥ 0.50 at cell level = a clear within-fault relation**; the
  manuscript then must not say the dose "does not recover severity", only that the preregistered pooled gate failed and
  the within-fault relation is post hoc.
- **A2b. Table by fault.** Per fault: cell-level ρ (4 points) for detection rate and for dose; monotone = values
  non-decreasing from 25 % to 100 % (ties allowed); dose flat = max − min of log2D_med over the four magnitudes < 1
  (less than a doubling). Counts per fault group (IDV1–7 step, 8–12 random variation, 13 slow drift, 14–15 sticking valve,
  16–20 unknown type, 21–28 Bathelt).
- **A2c. Windows s1, s2.** Share of runs with D < 1 per preset magnitude for the main window, s1 (W = 100 samples,
  `R_s1_W100`) and s2 (whole run after onset, `R_s2_whole`). c of each window = 95th percentile (numpy default) of the
  same R column over the 500 pseudo-labels of `pseudo.csv`; the rule is checked first by reproducing c_main = 1.0129 from
  `R_main` (if it does not reproduce to 3 decimals, this is reported and the shares are given as R < c_w anyway).

## A3. Detection limits (LoD50)

R4 rule (as hashed): per detector, logistic fit of run detection on log2 D (sklearn LogisticRegression C = 10, lbfgs,
intercept not penalised), LoD50 = −b0/b1 (NaN if one class or b1 ≤ 0); bootstrap 90 % interval; if more than 5 % of
bootstrap values are non-finite the width is infinite; a detector counts if width ≤ 3.5 log2 units; need ⌈8n/14⌉.

- **A3a. R4 rule on HAI 23.05.** (i) From the existing exploratory file `a1_lod50_bootstrap_KHAMPHA.csv` (common ruler,
  release 23.05): count detectors with a finite 90 % interval of width ≤ 3.5 and non-finite share ≤ 5 %.
  (ii) Own ruler, main cell (`h1_attacks_main.csv`, 52 attacks): the R4 procedure with 2,000 bootstrap resamples of
  attacks (no fault clusters on HAI), generator g3. Report n_ok / 14 for both.
- **A3b. TEP subsampled to n = 52.** 1,000 draws (generator g3, after A3a): draw 52 of the valid cells without
  replacement, then one run uniformly within each drawn cell (stratified by cell, at most one run per cell); apply the R4
  procedure with 2,000 bootstrap resamples over the faults present in the draw. Report median and 5–95 % range of n_ok,
  and the share of draws with n_ok ≥ 8. Reading: if the median n_ok ≥ 8, sample size alone does not explain why LoD50
  was not estimable on HAI; dose coverage remains a candidate explanation, still not a controlled test.
  Computation: the logistic fit is solved by Newton's method on exactly the sklearn objective
  (0.5·b1² + C·Σ log-loss, intercept unpenalised). Before use it must reproduce, on the full TEP data,
  `detectors_main.csv` (LoD50 to 1e-4, widths to 1e-3, using the hashed bootstrap seed 20261206 + 4) and the R4 count 14/14.
  If it does not, A3b is run with sklearn and 200 bootstrap resamples per draw, and this is reported.
- **A3c. LoD50 by dose band (TEP).** Per detector: point LoD50 from `detectors_main.csv` and its band
  (< 0, [0, 2), [2, 5), ≥ 5 in log2 D), with the 90 % interval and the share of runs in each band.

Outputs: `P3/posthoc2/POSTHOC2_RESULTS.md` and CSV files in `P3/posthoc2/`; every number used in the manuscript is added
to `P3/NUMBERS_TRACE.csv` with the label "post hoc".

---

## Addendum 1 (written before any HAI 23.05 process data were read in this analysis)

Status: POST HOC, exploratory. It changes no gate label. The bytes above this addendum are unchanged; their SHA-256
(first 7,162 bytes of this file) is the hash recorded on 2026-12-21 15:05 +07:00.

**Question A1e.** Does a trivial event-size baseline, the largest absolute z-score, rank HAI 23.05 attacks by detection
as well as the dose does, and does the dose keep information once that baseline is controlled?

**Data.** The six public files of HAI 23.05 used by the run (`hai-train1..4.csv`, `hai-test1..2.csv`) and the two label
files (`label-test1.csv`, `label-test2.csv`), obtained again from the public HAI repository because the earlier local copy
is no longer on this computer. Before any content is read, each file's SHA-256 must equal the value in
`l1/run_2305/load_manifest.json` (`raw_sha256`); otherwise stop and compute nothing. Parsing follows the hashed loader
(`code/l1_lib.py`, `_read_csv`/`load_raw`): first column time, tag columns as in the manifest (86 tags, case renames as
recorded), non-numeric values filled forward then backward within a file, rows kept in file order; test1 then test2 are
concatenated. Alignment check: the label runs of the concatenated test stream (label files joined as in `load_raw`) must
reproduce `s` and `e` of every attack in `l1/run_2305/h1_attacks_main.csv` (segment number = `id`); otherwise stop.

**Formula.** For each tag T: mean m_T and standard deviation sd_T (population, ddof = 0) over all rows of the four train
files pooled. Tags with sd_T = 0 are excluded (z undefined); their number is reported. For attack i with label window
[s_i, e_i] (inclusive, indices of the concatenated test stream) and tag set C_i = every tag whose prefix (text before the
first "_") is a subsystem of the attack's codes (column `codes`, prefix before the first "-"; the same tag set C as the
dose): maxz_i = max over T in C_i and t in [s_i, e_i] of |x_T(t) - m_T| / sd_T. No smoothing, no baseline window.
Detection fraction p_i and log2 D_i are taken from `h1_attacks_main.csv` (52 attacks with finite dose).

**Statistics** (generator g4 = numpy default_rng(20261222); 2,000 bootstrap resamples of attacks, percentile 95 %):
- rho_z = Spearman(maxz, p), with bootstrap CI;
- delta = rho_dose - rho_z (rho_dose = 0.792 from the run), paired bootstrap CI (same resampled attacks for both);
- partial Spearman of log2 D and p controlling maxz (rank residuals, the same function `partial_rank` as A1b), bootstrap CI;
- also reported: Spearman(log2 D, maxz).

**Reading thresholds (fixed now).**
- delta CI entirely above 0: the dose ranks detection better than max|z|. CI contains 0: the two are comparable on this
  sample. CI entirely below 0: max|z| ranks detection better than the dose.
- partial rho >= 0.50: the dose keeps substantial information beyond max|z|; 0.30-0.50: some; < 0.30: little.
- The result is reported as it comes out, including when max|z| equals or beats the dose.

**Outputs.** `P3/posthoc2/a1e_maxz_attacks.csv` (per attack: id, s, e, n_tags, maxz, log2D, p), `P3/posthoc2/a1e_maxz.json`;
script `P3/tools/posthoc2_maxz.py`. Raw data stay outside the project folder and are not redistributed.

---

## Addendum 2 (written before any computation of A3d; 2026-12-23)

Status: POST HOC, exploratory. It changes no gate label. The bytes above this addendum are unchanged: the first
7,162 bytes are the note as hashed on 2026-12-21 and the first 10,420 bytes are the note with addendum 1 as hashed on
2026-12-22. Inputs: released result tables only (`l1t/run_tep/runs_main.csv`, `cells_main.csv`,
`l1/run_2305/h1_attacks_main.csv`, `P3/posthoc2/a3_tep_subsample52.csv`). No raw process data, no detector re-run.

**Question A3d.** Is the A3b result (Tennessee Eastman subsampled to 52 runs: R4 precision rule met by a median of
14/14 detectors) robust to (1) the L2 penalty of the logistic fit and (2) the way the 52 runs are drawn?

**Why.** The hashed estimator is sklearn `LogisticRegression(C=10)`, which is L2-penalised. With 52 points the penalty
shrinks the slope and can narrow the bootstrap interval of LoD50 = -b0/b1. A3b drew runs stratified by cell, which
gives a dose profile unlike that of HAI 23.05.

**Variants (three results are reported, whatever they show).**
- V1 (released): the 1,000 draws of A3b and their 200 fault-bootstrap resamples per draw are regenerated with the same
  generator and call order as `P3/tools/posthoc2.py` (g3 = `default_rng(20261220)`; first the 2,000 `integers(0, n, n)`
  calls of A3a(ii), then the A3b loop). Estimator as hashed (C = 10, lbfgs, max_iter 2000). Check: n_ok of every draw
  must equal `a3_tep_subsample52.csv`; if any draw differs, stop and report, and compute nothing else.
- V2 (unpenalised): the same draws and the same bootstrap resamples, estimator `LogisticRegression(penalty=None,
  solver="lbfgs", max_iter=2000)`. LoD50 = -b0/b1, NaN if one class or b1 <= 0, as in the hashed rule. Convergence
  warnings are counted, not acted on. Sensitivity, reported next to V2: C = 1e6 on the same draws.
- V3 (HAI dose profile): 1,000 new draws with generator g5 = `default_rng(20261223)`. Bands of log2 D: < 0, [0, 2),
  [2, 5), >= 5. The profile is that of the 52 HAI 23.05 attacks on the release's own ruler (`h1_attacks_main.csv`,
  finite dose; counts are recomputed by the script and expected to be 29, 13, 0, 10). Per draw: from the valid-cell
  Tennessee Eastman runs with finite dose, draw without replacement, uniformly within each band, as many runs as HAI has
  attacks in that band (no stratification by cell); then 200 bootstrap resamples over the faults present in the draw
  (all random calls of a draw are made in this order: bands in the order above, then the 200 resamples). The R4
  procedure is applied with both estimators (V3a: C = 10; V3b: unpenalised) on the same draws and resamples.

R4 rule as hashed: per detector, 90 % bootstrap interval (5th-95th percentile of finite values); width infinite if more
than 5 % of bootstrap values are non-finite; a detector counts if width <= 3.5 log2 units. Reported for every variant:
median and 5-95 % range of n_ok over draws, share of draws with n_ok >= 8, median of the per-draw median width.

**Reading thresholds (fixed now).**
- If the median n_ok of V2 is below 12 of 14, the manuscript sentence "the number of events alone does not explain the
  contrast" is replaced by a neutral description that gives both numbers (V1 and V2), and the abstract and Conclusions
  are updated where they mention it. If it is 12 or more, the sentence may stay, with V2 reported next to V1.
- V3 is read descriptively: a median n_ok below 8 means that a Tennessee Eastman sample with the dose profile of
  HAI 23.05 also fails the rule, which is consistent with dose coverage as an explanation; 8 or more means the profile
  alone does not reproduce the HAI result. Neither outcome is a controlled test.

**Outputs.** `P3/posthoc2/a3d_variants.csv` (per draw and variant: n_ok, median width), `P3/posthoc2/a3d.json`;
script `P3/tools/posthoc2_a3d.py`.
