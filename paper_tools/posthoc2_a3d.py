"""Post hoc A3d (addendum 2 of P3/posthoc2/NOTE_POSTHOC2.md, hashed before computing): robustness of the
Tennessee Eastman n = 52 subsample result to the L2 penalty of the logistic fit and to the dose profile of the draw.

Reads released result tables only. Every result is POST HOC and changes no gate label.
Usage: python posthoc2_a3d.py
"""
import hashlib, json, sys, warnings
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
OUT = P3 / "posthoc2"
SEED, SEED5, NB, NB3 = 20261220, 20261223, 2000, 200
EDGES = [-np.inf, 0.0, 2.0, 5.0, np.inf]
BANDS = ["<0", "[0,2)", "[2,5)", ">=5"]

G = {}


def band_idx(v):
    return np.searchsorted(EDGES, v, side="right") - 1


def lod50(x, y, kind):
    y = np.asarray(y).astype(int)
    if y.min() == y.max(): return np.nan, 0
    if kind == "c10": m = LogisticRegression(C=10.0, solver="lbfgs", max_iter=2000)
    elif kind == "c1e6": m = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    else: m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.fit(np.asarray(x).reshape(-1, 1), y)
        nw = sum(issubclass(i.category, ConvergenceWarning) for i in w)
    b1, b0 = float(m.coef_[0, 0]), float(m.intercept_[0])
    return (-b0 / b1 if b1 > 0 else np.nan), nw


def width(x, y, idv, boots, kind):
    bs, nw = [], 0
    for bsel in boots:
        idx = np.concatenate([np.where(idv == k)[0] for k in bsel])
        v, w = lod50(x[idx], y[idx], kind); bs.append(v); nw += w
    bs = np.array(bs); nonfin = float(np.mean(~np.isfinite(bs)))
    if nonfin > 0.05: return np.inf, nw
    lo, hi = np.percentile(bs[np.isfinite(bs)], [5, 95]); return float(hi - lo), nw


def init(det, x, y, idv):
    G.update(det=det, x=x, y=y, idv=idv)


def one(args):
    tag, kind, t, rows, boots = args
    x, idv = G["x"][rows], G["idv"][rows]
    res = [width(x, G["y"][d][rows], idv, boots, kind) for d in G["det"]]
    ws = [r[0] for r in res]
    return tag, t + 1, int(sum(w <= 3.5 for w in ws)), float(np.median(ws)), int(sum(r[1] for r in res))


def summary(df):
    n = df.n_ok.to_numpy()
    return dict(n_draws=int(len(n)), median_n_ok=float(np.median(n)), p05_p95_n_ok=[float(v) for v in np.percentile(n, [5, 95])],
                min_n_ok=int(n.min()), share_draws_n_ok_ge_8=float(np.mean(n >= 8)), share_draws_n_ok_ge_12=float(np.mean(n >= 12)),
                median_of_median_width=float(np.median(df.median_width)), convergence_warnings=int(df.conv_warn.sum()))


if __name__ == "__main__":
    note = (OUT / "NOTE_POSTHOC2.md").read_bytes()
    rec = (OUT / "NOTE_POSTHOC2_HASH.txt").read_text(encoding="utf-8").splitlines()
    assert hashlib.sha256(note).hexdigest() == rec[2].split()[0], "NOTE_POSTHOC2.md changed after addendum 2 was hashed"
    assert hashlib.sha256(note[:10420]).hexdigest() == rec[1].split()[0] and hashlib.sha256(note[:7162]).hexdigest() == rec[0].split()[0]

    H = pd.read_csv(ROOT / "l1" / "run_2305" / "h1_attacks_main.csv")
    H = H[np.isfinite(H.log2D)].reset_index(drop=True); n = len(H)
    T = ROOT / "l1t" / "run_tep"
    C = pd.read_csv(T / "cells_main.csv").dropna(subset=["det_rate", "log2D_med"])
    RU = pd.read_csv(T / "runs_main.csv")
    RU = RU[RU.set_index(["idv", "mag"]).index.isin(C.set_index(["idv", "mag"]).index)]
    RU = RU[np.isfinite(RU.log2D)].reset_index(drop=True)
    OK = list(pd.read_csv(T / "detectors_main.csv").detector)
    x = RU.log2D.to_numpy(float); idv = RU.idv.to_numpy(); y = {d: RU["det_" + d].to_numpy() for d in OK}

    # V1/V2 draws: same generator and call order as posthoc2.py (A3a(ii) first, then the A3b loop)
    g3 = np.random.default_rng(SEED)
    for _ in range(NB): g3.integers(0, n, n)
    cells = C[["idv", "mag"]].drop_duplicates().to_numpy()
    by_cell = {(int(a), int(b)): np.where((RU.idv.values == a) & (RU.mag.values == b))[0] for a, b in cells}
    cells = [c for c in map(tuple, cells) if len(by_cell[(int(c[0]), int(c[1]))]) > 0]
    rows_a, boots_a = [], []
    for t in range(1000):
        pick = g3.choice(len(cells), 52, replace=False)
        rows_ = np.array([g3.choice(by_cell[(int(cells[j][0]), int(cells[j][1]))]) for j in pick])
        fl = sorted(set(idv[rows_].tolist()))
        rows_a.append(rows_); boots_a.append([g3.choice(fl, len(fl), replace=True) for _ in range(NB3)])

    # V3 draws: HAI 23.05 dose profile (own ruler)
    prof = np.bincount(band_idx(H.log2D.to_numpy(float)), minlength=4)
    tb = band_idx(x); pool = [np.where(tb == k)[0] for k in range(4)]
    assert all(len(pool[k]) >= prof[k] for k in range(4)), "not enough Tennessee Eastman runs in a band"
    g5 = np.random.default_rng(SEED5)
    rows_p, boots_p = [], []
    for t in range(1000):
        rows_ = np.concatenate([g5.choice(pool[k], int(prof[k]), replace=False) for k in range(4) if prof[k] > 0])
        fl = sorted(set(idv[rows_].tolist()))
        rows_p.append(rows_); boots_p.append([g5.choice(fl, len(fl), replace=True) for _ in range(NB3)])

    def run(tag, kind, rows, boots):
        jobs = [(tag, kind, t, rows[t], boots[t]) for t in range(len(rows))]
        with Pool(12, initializer=init, initargs=(OK, x, y, idv)) as p:
            res = sorted(p.map(one, jobs, chunksize=4))
        print("done", tag, flush=True)
        return pd.DataFrame(res, columns=["variant", "draw", "n_ok", "median_width", "conv_warn"])

    v1 = run("V1_released_C10", "c10", rows_a, boots_a)
    rel = pd.read_csv(OUT / "a3_tep_subsample52.csv")
    n_diff = int((v1.n_ok.to_numpy() != rel.n_ok.to_numpy()).sum())
    R = dict(note_sha256=hashlib.sha256(note).hexdigest(), hai_profile_own_ruler=dict(zip(BANDS, map(int, prof))),
             tep_runs_by_band=dict(zip(BANDS, [int(len(p)) for p in pool])), n_tep_runs=int(len(RU)),
             V1_reproduces_released=dict(n_draws_differing=n_diff,
                                         max_abs_dev_median_width=float(np.max(np.abs(v1.median_width.to_numpy() - rel.median_width.to_numpy())))))
    if n_diff:
        json.dump(R, open(OUT / "a3d.json", "w", encoding="utf-8"), indent=1)
        sys.exit("V1 does not reproduce a3_tep_subsample52.csv; stopped as the note requires")
    parts = [v1, run("V2_unpenalised", "none", rows_a, boots_a), run("V2s_C1e6", "c1e6", rows_a, boots_a),
             run("V3a_profile_C10", "c10", rows_p, boots_p), run("V3b_profile_unpenalised", "none", rows_p, boots_p)]
    A = pd.concat(parts, ignore_index=True); A.to_csv(OUT / "a3d_variants.csv", index=False)
    for tag, g in A.groupby("variant", sort=False): R[tag] = summary(g)
    R["V3_faults_per_draw_median"] = float(np.median([len(set(idv[r].tolist())) for r in rows_p]))
    R["V1_faults_per_draw_median"] = float(np.median([len(set(idv[r].tolist())) for r in rows_a]))
    json.dump(R, open(OUT / "a3d.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(R, indent=1))
