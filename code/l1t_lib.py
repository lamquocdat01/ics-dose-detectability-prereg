"""N03 P2t (TEP) - library for dose scale, detection, statistics. Reused via import, not modified:
l1_lib (step_of, run5min, qtl, NOM6, DETECTORS, Q1), l1p_lib (pooled_rho, scaled_rank, sha256_file), l1_tests.logit, cc_lib.spearman.
Rules: l1t/PREREG_APPENDIX_TEP.md."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from l1_lib import step_of, run5min, qtl, NOM6, DETECTORS, Q1     # noqa: E402
from l1p_lib import pooled_rho, scaled_rank, sha256_file           # noqa: E402
from l1_tests import logit                                         # noqa: E402
import cc_lib as CL                                                # noqa: E402
from l1t_config import *                                           # noqa: E402,F401

FLOOR = 2.0 ** -8


# ------------------------------------------------------------------------------------------------ dose scale
def tol_table(train_X, names, win, shift):
    """tol_T = max(q99.5 of |x - rolling median over win samples, shifted back shift samples| on train; quantisation step)."""
    q, st = [], []
    for j in range(len(names)):
        dv = []
        for X in train_X:
            x = pd.Series(X[:, j])
            med = x.rolling(win, min_periods=win).median().shift(shift)
            dv.append((x - med).abs().dropna().values)
        dv = np.concatenate(dv) if dv else np.array([])
        allx = np.concatenate([X[:, j] for X in train_X])
        s = step_of(allx)
        qq = float(np.quantile(dv, Q1)) if len(dv) else np.nan
        q.append(qq); st.append(s)
    q, st = np.array(q), np.array(st)
    return pd.DataFrame(dict(tag=names, q995=q, step=st, tol_T=np.where(np.isfinite(q), np.maximum(q, st), st)))


def raw_R(X, o, tol, w_end, base_lo, base_hi):
    """R = max_T run5min(|x - baseline|) max over [o, w_end) / tol_T. Baseline = median x[o-base_lo : o-base_hi)."""
    lo, hi = o - base_lo, o - base_hi
    if lo < 0 or hi <= lo or w_end - o < 5 or w_end > len(X):
        return np.nan
    base = np.median(X[lo:hi], axis=0)
    dev = run5min(np.abs(X[o:w_end] - base)).max(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = dev / tol
    return float(np.nanmax(v)) if np.isfinite(v).any() else np.nan


CELLS_DOSE = {  # cell name -> (window, base_lo, base_hi, tol set)
    "main": dict(W=W_MAIN, base_lo=BASE_N + BASE_GAP, base_hi=BASE_GAP, tol="main"),
    "s1_W100": dict(W=W_SENS, base_lo=BASE_N + BASE_GAP, base_hi=BASE_GAP, tol="main"),
    "s2_whole": dict(W=None, base_lo=BASE_N + BASE_GAP, base_hi=BASE_GAP, tol="main"),
    "s3_hai_samples": dict(W=W_MAIN, base_lo=HAI_BASE_LO, base_hi=HAI_BASE_HI, tol="hai"),
}


def w_end(cell, o, L):
    W = CELLS_DOSE[cell]["W"]
    return L if W is None else o + W


def log2D(R, c):
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.asarray(R, float) / c
    return np.log2(np.maximum(D, FLOOR))


# ------------------------------------------------------------------------------------------------ pseudo-labels
def draw_pseudo(lengths, n, rng, lo_min, need_after):
    """lengths: {run name: number of samples}. Returns list (name, p): runs chosen uniformly, p integer uniform in [lo_min, L - need_after]."""
    names = [k for k, L in lengths.items() if L - need_after >= lo_min]
    out = []
    if not names: return out
    for _ in range(n):
        k = names[rng.integers(len(names))]
        out.append((k, int(rng.integers(lo_min, lengths[k] - need_after + 1))))
    return out


# ------------------------------------------------------------------------------------------------ detection
def detected(s, a, b, T):
    w = s[a:b]
    w = w[np.isfinite(w)]
    return bool((w > T).any()) if len(w) else False


def max5_ratio(s, a, b, T):
    w = pd.Series(s[a:b]).rolling(5, min_periods=1).mean().values
    w = w[np.isfinite(w)]
    return float(w.max() / T) if len(w) and T > 0 else np.nan


# ------------------------------------------------------------------------------------------------ statistics
def spearman(x, y):
    return CL.spearman(x, y)


def r_test(cells, ycol, faults, rng, n_perm):
    """cells: DataFrame idv, mag, ycol. Returns pooled rho, p, rho per fault (NaN = saturated/undefined)."""
    groups, per = [], {}
    for k in faults:
        g = cells[cells.idv == k].sort_values("mag")
        x = scaled_rank(g.mag.values); y = g[ycol].values.astype(float)
        groups.append((x, y))
        per[int(k)] = spearman(x, y) if np.nanstd(y) > 0 else np.nan
    if not groups: return np.nan, np.nan, per
    rho, p = pooled_rho(groups, rng, n_perm)
    return rho, p, per


def label_r(rho, p, ok_extra, pass_rho, fail_rho=0.30):
    if not np.isfinite(rho): return "N/A"
    if rho >= pass_rho and p <= 0.01 and ok_extra: return "ĐẠT"
    if rho < fail_rho: return "TRƯỢT"
    return "KHÔNG RÕ"


def lod50(x, y):
    """LoD50 on log2 D from logistic (sklearn C=10, as in l1_tests.logit). NaN if only one class or slope <= 0."""
    y = np.asarray(y).astype(int)
    if y.min() == y.max(): return np.nan
    m = logit(np.asarray(x).reshape(-1, 1), y)
    b1, b0 = float(m.coef_[0, 0]), float(m.intercept_[0])
    return -b0 / b1 if b1 > 0 else np.nan
