"""CC-3 (optional): session-preserving vs shuffled calibration, leave-one-train-file-out (cc/PREREG_CC_N03.md section C20 + DEVIATIONS).
7 cheap detectors: function bodies copied verbatim from N10/code/b2_detectors.py (same hyperparameters; detector SEED = 20261203 as in N10).
Writes cc/cc3_session.csv, cc/cc3_gates.json.  Usage: python cc_3_session.py [outdir]"""
import sys, json, math, time
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from cc_lib import *
from lam import lam_star

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else CC
SEED_DET = 20261203
LAB = {"attack", "attack_P1", "attack_P2", "attack_P3", "Attack", "time", "timestamp"}
NOM = lam_star(6) / 3600; Q = 1 - NOM
DETS7 = ["range", "zmax", "mahal", "pca", "iforest", "hbos", "ridge"]


def windows_idx(fids, W):
    ok = np.zeros(len(fids), bool)
    for f in np.unique(fids):
        ii = np.where(fids == f)[0]; ok[ii[W:]] = True
    return np.where(ok)[0]


def fill_head(score, fids, W):
    s = score.copy()
    for f in np.unique(fids):
        ii = np.where(fids == f)[0]; s[ii[:W]] = s[ii[W]]
    return s


def win_tensor(X, idx, W):
    return np.stack([X[idx - W + k] for k in range(W)], axis=1)


def fit_score(Xtr, ftr, Xs):
    """Fit 7 detectors on Xtr (already normalised), return {det: [scores of each (X, fids) in Xs]}."""
    D = Xtr.shape[1]; out = {}
    out["range"] = [np.maximum(np.maximum(X - 1, -X), 0).max(1) for X, _ in Xs]
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-3)
    out["zmax"] = [(np.abs(X - mu) / sd).max(1) for X, _ in Xs]
    lw = LedoitWolf().fit(Xtr[::5]); out["mahal"] = [lw.mahalanobis(X) for X, _ in Xs]
    p = PCA(n_components=0.95, random_state=SEED_DET).fit(Xtr[::5])
    out["pca"] = [((X - p.inverse_transform(p.transform(X))) ** 2).sum(1) for X, _ in Xs]
    m = IsolationForest(n_estimators=200, max_samples=256, random_state=SEED_DET, n_jobs=-1).fit(Xtr[::10])
    out["iforest"] = [-m.score_samples(X) for X, _ in Xs]
    nb = 50; edges, logd = [], []
    for j in range(D):
        h, e = np.histogram(Xtr[:, j], bins=nb, range=(0, 1) if Xtr[:, j].max() > Xtr[:, j].min() else (Xtr[0, j] - .5, Xtr[0, j] + .5))
        d = h / h.sum(); edges.append(e); logd.append(-np.log(d + 1e-6))
    def hb(X):
        s = np.zeros(len(X))
        for j in range(D):
            b = np.clip(np.searchsorted(edges[j], X[:, j], side="right") - 1, 0, nb - 1)
            o = (X[:, j] < edges[j][0]) | (X[:, j] > edges[j][-1])
            s += np.where(o, -np.log(1e-6), logd[j][b])
        return s
    out["hbos"] = [hb(X) for X, _ in Xs]
    W = 10; itr = windows_idx(ftr, W)[::5]
    rm = Ridge(alpha=1.0).fit(win_tensor(Xtr, itr, W).reshape(len(itr), -1), Xtr[itr])
    def rr(X, fids):
        ii = windows_idx(fids, W); r = np.full(X.shape, np.nan, np.float32)
        for c in range(0, len(ii), 50000):
            jj = ii[c:c + 50000]; r[jj] = X[jj] - rm.predict(win_tensor(X, jj, W).reshape(len(jj), -1))
        return fill_head(np.nanmean(r ** 2, 1), fids, W)
    out["ridge"] = [rr(X, f) for X, f in Xs]
    return out


def ratio(s, thr):
    return float((s > thr).mean() / NOM)


rng = np.random.default_rng(SEEDCC); rows = []; t0 = time.time()
for vn in POOL:
    ver = VN2VER[vn]; files = VERSIONS[ver]["train"]
    dfs = {f: pd.read_parquet(PQ / f"{ver}_{f}.parquet") for f in files}
    TAGS = [c for c in dfs[files[0]].columns if c not in LAB]
    lab = VERSIONS[ver]["label"]
    nlab = {f: int((d[lab] > 0).sum()) for f, d in dfs.items()}
    for h in files:
        rest = [f for f in files if f != h]
        Xr = np.concatenate([dfs[f][TAGS].values.astype(np.float64) for f in rest])
        fr = np.concatenate([np.full(len(dfs[f]), i) for i, f in enumerate(rest)])
        Xh = dfs[h][TAGS].values.astype(np.float64); fh = np.zeros(len(Xh), int)
        n = len(Xr)
        # (i) shuffle in 1 h blocks within each file
        blk = np.concatenate([np.arange(len(dfs[f])) // 3600 + 100000 * i for i, f in enumerate(rest)])
        ub = np.unique(blk); cal_b = rng.choice(ub, int(round(0.2 * len(ub))), replace=False)
        half = rng.permutation(cal_b); A_b, B_b = half[: len(half) // 2], half[len(half) // 2:]
        cal_i = np.isin(blk, cal_b); A_i = np.isin(blk, A_b); B_i = np.isin(blk, B_b)
        # (ii) last 20 % by time
        cal_ii = np.zeros(n, bool); cal_ii[int(0.8 * n):] = True
        for scheme, cal in (("i_shuffled", cal_i), ("ii_temporal", cal_ii)):
            trm = ~cal
            mn, mx = Xr[trm].min(0), Xr[trm].max(0); rw = np.where(mx - mn > 0, mx - mn, 1.0)
            nm = lambda X: ((X - mn) / rw).astype(np.float32)
            Xn = nm(Xr); Xhn = nm(Xh)
            S = fit_score(Xn[trm], fr[trm], [(Xn, fr), (Xhn, fh)])
            for det in DETS7:
                sr, sh = S[det]
                if scheme == "i_shuffled":
                    thr = qtl(sr[A_i], Q); ra = ratio(sr[B_i], thr)
                else:
                    thr = qtl(sr[cal], Q); ra = np.nan
                rh = ratio(sh, thr)
                k = int(0.8 * len(sh)); tin = qtl(sh[:k], Q); rin = ratio(sh[k:], tin)
                rows.append(dict(version=vn, heldout=h, scheme=scheme, detector=det, thr=thr, ratio_cal_rest=ra, ratio_heldout=rh,
                                 ratio_within_file_ctrl=rin, n_train=int(trm.sum()), n_heldout=len(sh), heldout_label_samples=nlab[h]))
            print(vn, h, scheme, f"{time.time() - t0:.0f}s", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "cc3_session.csv", index=False)
g = {"prereg_sha256": (CC / "PREREG_HASH.txt").read_text().split()[0], "per_version": {}}
for vn in POOL:
    x = R[(R.version == vn) & (R.scheme == "i_shuffled")]
    g["per_version"][vn] = dict(median_ratio_heldout=float(x.ratio_heldout.median()), median_ratio_cal_rest=float(x.ratio_cal_rest.median()),
                                median_within_file_ctrl=float(x.ratio_within_file_ctrl.median()),
                                median_ratio_heldout_temporal=float(R[(R.version == vn) & (R.scheme == "ii_temporal")].ratio_heldout.median()))
    g["per_version"][vn]["ok"] = bool(g["per_version"][vn]["median_ratio_heldout"] >= 3 and g["per_version"][vn]["median_ratio_cal_rest"] <= 1.5)
x = R[(R.version == "22.04") & (R.scheme == "i_shuffled")]
mm = x.groupby("detector").ratio_heldout.agg(lambda z: z.max() / max(z.min(), 1e-9))
g["fold_spread_2204"] = dict(per_detector=mm.round(2).to_dict(), n_ge10=int((mm >= 10).sum()))
ok = all(g["per_version"][v]["ok"] for v in POOL) and g["fold_spread_2204"]["n_ge10"] >= 4
g["G-S1"] = "ĐẠT" if ok else "TRƯỢT"
json.dump(g, open(OUT / "cc3_gates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(g, indent=1, ensure_ascii=False, default=float))
