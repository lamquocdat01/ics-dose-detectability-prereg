"""CC (N03) - shared functions per cc/PREREG_CC_N03.md (hash 97173a36...). Reads only _data/N10, _data/N03, N10, s0."""
import re, numpy as np, pandas as pd
from n03_common import *
from b3_compute import episodes, mask_of, qtl

CC = PROJ / "cc"; CC.mkdir(exist_ok=True)
CCDATA = DATA / "cc"; CCDATA.mkdir(exist_ok=True)
N10W = ROOT / "02 Working" / "N10_ICS-attack-label-audit"
SEEDCC = 20261206
VN2VER = {"20.07": "hai2007", "21.03": "hai2103", "22.04": "hai2204"}
POOL = ["21.03", "22.04"]


# ---------------- dose (CC-1)
def r0_meta():
    """attack meta as in r0_analyse.py: (vn, seg) -> resp, manip, codes, subs."""
    B = pd.read_csv(N10W / "moloi" / "boundary_attacks.csv", dtype={"version": str}); B = B[B.crit == "T"]
    meta = {}
    sp = lambda x: [t for t in str(x).split(";") if t and t != "nan"]
    for (vn, seg), g in B.groupby(["version", "seg"]):
        r = g[g.group == "resp"].iloc[0]; m = g[g.group == "manip"].iloc[0]
        codes = str(r.codes) if str(r.codes) != "nan" else ""
        subs = sorted({c.split("-")[0] for c in codes.split(";") if c})
        meta[(vn, int(seg))] = dict(resp=sp(r.tags), manip=sp(m.tags), codes=codes, subs=subs, match=r.match,
                                    time_ok=r.match in ("time_ok", "order(subsystems 50/50)"))
    return meta


def load_r0():
    S = pd.read_parquet(CCDATA / "r0_scores_raw.parquet")
    TO = pd.read_csv(CCDATA / "r0_tolerances_alltags.csv", dtype={"version": str})
    return S, TO


def dose_tables(S, TO, meta, kind="C", spec=0.95, window="lab"):
    """Return (attacks df, pseudo df) per release: id, s, e, R (max ratio), D = R / c, log2D, c."""
    out = {}
    for vn in POOL:
        TAGS = [c for c in S.columns if c not in ("version", "kind", "id", "template", "s", "e", "label_len", "window")
                and S.loc[S.version == vn, c].notna().any()]
        tv = TO[TO.version == vn].set_index("tag").tol_T

        def tagset(seg):
            m = meta.get((vn, seg))
            if m is None: return []
            if kind == "A": return m["resp"]
            if kind == "C": return [t for t in TAGS if t.split("_")[0] in m["subs"]]
            if kind == "D": return [t for t in TAGS if t.split("_")[0] in ("P1", "P2", "P3", "P4")]

        def ratio(row, tags):
            if not tags: return np.nan
            v = np.array([row[t] for t in tags], float); d = np.array([tv[t] for t in tags], float)
            with np.errstate(invalid="ignore"):
                return np.nanmax(v / d) if np.isfinite(v).any() else np.nan

        A = S[(S.version == vn) & (S.kind == "attack") & (S.window == window)]
        P = S[(S.version == vn) & (S.kind == "pseudo") & (S.window == window)]
        a = pd.DataFrame(dict(id=A.id.astype(int).values, s=A.s.astype(int).values, e=A.e.astype(int).values,
                              R=[ratio(r, tagset(int(r.id))) for _, r in A.iterrows()]))
        p = pd.DataFrame(dict(id=P.id.astype(int).values, template=P.template.astype(int).values, s=P.s.astype(int).values,
                              e=P.e.astype(int).values, R=[ratio(r, tagset(int(r.template))) for _, r in P.iterrows()]))
        c = float(np.nanquantile(p.R, spec))
        for d in (a, p):
            d["c"] = c; d["D"] = d.R / c
            d["log2D"] = np.log2(np.maximum(d.D, 2.0 ** -8))
        out[vn] = (a, p)
    return out


# ---------------- detection
def detect_matrix(ver, intervals, thr_by_det, dets=DETECTORS, score_fn=load_scores):
    """y[i, d] = 1 if detector d has an episode (g = 60) overlapping [s_i, e_i] (indices within the test stream)."""
    m = pd.read_parquet(DATA / f"{ver}_test_meta.parquet"); t = m.t.values; seg = segments(m)
    s_ = np.asarray([x[0] for x in intervals]); e_ = np.asarray([x[1] for x in intervals])
    Y = np.zeros((len(intervals), len(dets)), np.int8)
    for j, det in enumerate(dets):
        thr = thr_by_det[det]
        if not np.isfinite(thr):
            Y[:, j] = -1; continue
        _, ste = score_fn(ver, det)
        es, ee = episodes(ste, t, seg, thr, 60)
        if es.size == 0: continue
        k = np.searchsorted(es, e_, side="right") - 1
        Y[:, j] = ((k >= 0) & (ee[np.maximum(k, 0)] >= s_)).astype(np.int8)
    return Y


def thresholds(vn, B=6):
    T = pd.read_csv(S0 / "thresholds.csv", dtype={"version": str})
    T = T[(T.version == vn) & (T.B == B) & (T.g == 60) & (T.L_h == 1)].set_index("detector")
    return T.T_orc_E2.to_dict(), T.T_pt.to_dict()


def spearman(x, y):
    rx = pd.Series(x).rank().values; ry = pd.Series(y).rank().values
    if rx.std() == 0 or ry.std() == 0: return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x, y, rng, n=10000):
    obs = spearman(x, y)
    if not np.isfinite(obs): return obs, np.nan
    rx = pd.Series(x).rank().values; ry = pd.Series(y).rank().values
    rx = (rx - rx.mean()) / rx.std(); ry = (ry - ry.mean()) / ry.std()
    P = np.array([rng.permutation(ry) for _ in range(n)])
    null = (P @ rx) / len(rx)
    return obs, float((1 + (null >= obs - 1e-12).sum()) / (1 + n))
