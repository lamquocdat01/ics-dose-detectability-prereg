"""CC (N03): ban chep cua N10 moloi/r0_checks/r0_scores.py - CUNG dinh nghia va seed; chi doi duong dan va THEM cot s, e (vi tri trong luong test ghep).
"""
"""R0 blind review N10 - shared step: per-attack / per-pseudo-label, per-tag deviation scores (raw units) on HAI 21.03 + 22.04.
Reproduces the T criterion of moloi_boundary.py (authors' code, copied definitions):
  tol_T(tag) = max(q99.5 of |x_t - median(x[t-900:t-300))| on train, quantisation step)
  reference = median of x[s-900, s-300); deviation run >= 5 samples; impact = run touching label [s, e].
Here we store, for every tag, the raw score  max_u min_{k<5} |x_{u+k} - med|  inside each window, so that any tolerance or
any tag set can be applied afterwards (score > tol  <=>  authors' 'deviation' for that tag).
Windows: lab [s,e]; pre [s-300,s); post5 [e+1,e+300]; post30 [e+301,e+1800] (all capped at next label / file end / e+3600).
Pseudo labels: 500 per version in clean background (>=30 min after a label end, >=5 min before next), template length from real attacks
(same rule as authors, own RNG). Only reads parquet copies of HAI 21.03 / 22.04.
"""
import json, numpy as np, pandas as pd
from pathlib import Path
PQ = Path("D:/NEW60/_data/N10/parquet")
OUT = Path("D:/NEW60/_data/N03/cc"); OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261204
V = {"hai2103": dict(train=["train1", "train2", "train3"], test=[f"test{i}" for i in range(1, 6)], label="attack", VN="21.03"),
     "hai2204": dict(train=[f"train{i}" for i in range(1, 7)], test=[f"test{i}" for i in range(1, 5)], label="Attack", VN="22.04")}
LABEL_COLS = {"attack", "attack_P1", "attack_P2", "attack_P3", "Attack", "time", "timestamp"}
Q1, Q2 = 0.995, 0.9995

def runs(m):
    m = np.asarray(m).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), (np.where(d == -1)[0] - 1).tolist()))

def step_of(x):
    u = np.unique(x[np.isfinite(x)]); d = np.diff(u); d = d[d > 0]
    return float(d.min()) if len(d) else 1.0

def run5min(a):
    """a: (n, k) abs deviation. returns (n-4, k) min over 5 consecutive samples."""
    if a.shape[0] < 5: return np.full((0, a.shape[1]), -np.inf)
    return np.minimum.reduce([a[i:a.shape[0] - 4 + i] for i in range(5)])

TOL, SC = [], []
for ver, cfg in V.items():
    tr = [pd.read_parquet(PQ / f"{ver}_{n}.parquet") for n in cfg["train"]]
    te_l = [pd.read_parquet(PQ / f"{ver}_{n}.parquet") for n in cfg["test"]]
    TAGS = [c for c in te_l[0].columns if c not in LABEL_COLS]
    for t in TAGS:
        dv = []
        for d in tr:
            x = pd.Series(d[t].values.astype(np.float64))
            med = x.rolling(600, min_periods=600).median().shift(300)
            dv.append((x - med).abs().dropna().values)
        dv = np.concatenate(dv); allx = np.concatenate([d[t].values.astype(np.float64) for d in tr]); stp = step_of(allx)
        TOL.append(dict(version=cfg["VN"], tag=t, q995=float(np.quantile(dv, Q1)), q9995=float(np.quantile(dv, Q2)), step=stp,
                        tol_T=max(float(np.quantile(dv, Q1)), stp), train_range=float(np.ptp(allx))))
    te = pd.concat(te_l, ignore_index=True); X = te[TAGS].values.astype(np.float64); N = len(te)
    fid = np.concatenate([np.full(len(d), i) for i, d in enumerate(te_l)])
    f_start = np.r_[0, np.cumsum([len(d) for d in te_l])[:-1]]; f_end = np.cumsum([len(d) for d in te_l])
    L0 = te[cfg["label"]].values.astype(np.int8); segs = runs(L0 == 1)
    att = [dict(s=s, e=e, f=int(fid[s])) for s, e in segs]
    for i, a in enumerate(att):
        a["stop"] = att[i + 1]["s"] if i + 1 < len(att) and att[i + 1]["f"] == a["f"] else int(f_end[a["f"]])
        a["prev_e"] = att[i - 1]["e"] if i > 0 and att[i - 1]["f"] == a["f"] else None

    def score(s, e, stop, f):
        r0, r1 = s - 900, s - 300
        if r0 < f_start[f]: return None
        cap = min(stop, e + 1 + 3600)
        med = np.median(X[r0:r1], 0)
        A = np.abs(X[r1:cap] - med); M = run5min(A)          # M[u] = min over A[u..u+4], u relative to r1
        def win(lo, hi):  # u range [lo, hi] absolute -> relative
            lo_r, hi_r = max(lo - r1, 0), min(hi - r1, M.shape[0] - 1)
            return M[lo_r:hi_r + 1].max(0) if hi_r >= lo_r else np.full(len(TAGS), np.nan)
        return dict(lab=win(s - 4, e), pre=win(s - 300, s - 1), post5=win(e + 1 - 4, e + 300), post30=win(e + 301 - 4, e + 1800))

    for k, a in enumerate(att):
        r = score(a["s"], a["e"], a["stop"], a["f"])
        if r is None: continue
        for w, v in r.items():
            SC.append(dict(version=cfg["VN"], kind="attack", id=k + 1, s=a["s"], e=a["e"], label_len=a["e"] - a["s"] + 1, window=w, **dict(zip(TAGS, v))))
    dist_prev = np.full(N, np.inf); dist_next = np.full(N, np.inf)
    for a in att:
        r_ = np.arange(a["e"] + 1, a["stop"]); dist_prev[r_] = np.minimum(dist_prev[r_], r_ - a["e"])
        lo_ = a["prev_e"] + 1 if a["prev_e"] is not None else f_start[a["f"]]
        r2 = np.arange(lo_, a["s"]); dist_next[r2] = np.minimum(dist_next[r2], a["s"] - r2)
    base = (L0 == 0) & (dist_prev >= 1800) & (dist_next >= 300)
    bruns = runs(base); g = np.random.default_rng(SEED); n_ok = 0; tries = 0
    while n_ok < 500 and tries < 100000:
        tries += 1
        j = int(g.integers(0, len(att))); L = att[j]["e"] - att[j]["s"] + 1
        cand = [(s_, e_) for s_, e_ in bruns if e_ - s_ + 1 >= 900 + L + 600]
        if not cand: continue
        s_, e_ = cand[int(g.integers(0, len(cand)))]
        p = int(g.integers(s_ + 900, e_ - L - 600 + 2)); ee = p + L - 1; f = int(fid[p])
        r = score(p, ee, min(ee + 1 + 1800, int(f_end[f])), f)
        if r is None: continue
        for w, v in r.items():
            SC.append(dict(version=cfg["VN"], kind="pseudo", id=n_ok, template=j + 1, s=p, e=ee, label_len=L, window=w, **dict(zip(TAGS, v))))
        n_ok += 1
    print(cfg["VN"], "segments", len(segs), "pseudo", n_ok, flush=True)

pd.DataFrame(TOL).to_csv(OUT / "r0_tolerances_alltags.csv", index=False)
pd.DataFrame(SC).to_parquet(OUT / "r0_scores_raw.parquet", index=False)
print("done")
