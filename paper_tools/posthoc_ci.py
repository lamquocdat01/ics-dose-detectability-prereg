"""POST HOC: percentile bootstrap 95% CIs for the H1 and R3 Spearman correlations.

Requested by the author after the preregistered runs (19-12-2026). Reads only released result tables:
  l1/run_2305/h1_attacks_main.csv  (one row per attack: log2D, p = fraction of detectors that detected it)
  l1t/run_tep/cells_main.csv       (one row per fault-magnitude cell: log2D_med, det_rate)
Resampling unit: attack (H1) and cell (R3), with replacement; 2,000 resamples; seed 20261219.
Point estimates are recomputed and must equal the released gate values.
Writes P3/posthoc/posthoc_ci.json and posthoc_ci_boot.csv. Labels are post hoc and change no gate.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
SEED, NBOOT = 20261219, 2000
OUT = P3 / "posthoc"
OUT.mkdir(exist_ok=True)


def rho(x, y):
    return float(spearmanr(x, y).correlation)


def boot(x, y, rng):
    n = len(x)
    out = np.empty(NBOOT)
    for b in range(NBOOT):
        i = rng.integers(0, n, n)
        out[b] = rho(x[i], y[i])
    return out


h1 = pd.read_csv(ROOT / "l1" / "run_2305" / "h1_attacks_main.csv")
h1 = h1[np.isfinite(h1["log2D"])]
cells = pd.read_csv(ROOT / "l1t" / "run_tep" / "cells_main.csv").dropna(subset=["log2D_med", "det_rate"])
# released English versions (the original gates.json files are withheld; numeric fields identical, see GATES_EN_CHECK.csv)
RESULTS = P3 / "repo_staging" / "results"  # in the repository: Path("results")
g_h = json.load(open(RESULTS / "hai_2305" / "gates_en.json", encoding="utf-8"))
g_t = json.load(open(RESULTS / "tep_mode1" / "gates_en.json", encoding="utf-8"))
ref_h1 = g_h["H1"]["cells"]["main"]["rho"]
ref_r3 = g_t["R3"]["rho"]

rng = np.random.default_rng(SEED)  # one generator, H1 first, then R3
res, draws = {}, {}
for name, x, y, ref in (("H1", h1["log2D"].to_numpy(), h1["p"].to_numpy(), ref_h1),
                        ("R3", cells["log2D_med"].to_numpy(), cells["det_rate"].to_numpy(), ref_r3)):
    r = rho(x, y)
    assert abs(r - ref) < 1e-12, (name, r, ref)
    bs = boot(x, y, rng)
    ok = bs[np.isfinite(bs)]
    lo, hi = np.percentile(ok, [2.5, 97.5])
    res[name] = dict(label="POST HOC", rho=r, rho_released=ref, n=int(len(x)), ci95_lo=float(lo), ci95_hi=float(hi),
                     n_boot=NBOOT, n_boot_finite=int(len(ok)), seed=SEED, method="percentile bootstrap, resample units with replacement",
                     unit="attack" if name == "H1" else "fault-magnitude cell")
    draws[name] = bs
res["note"] = "Post hoc; requested after the preregistered runs; does not change any gate label. One numpy default_rng(seed) stream, H1 drawn before R3."
json.dump(res, open(OUT / "posthoc_ci.json", "w", encoding="utf-8"), indent=1)
pd.DataFrame(draws).to_csv(OUT / "posthoc_ci_boot.csv", index_label="b")
for k in ("H1", "R3"):
    print(k, {a: res[k][a] for a in ("rho", "n", "ci95_lo", "ci95_hi", "n_boot_finite")})
