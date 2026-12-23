"""A3b worker (post hoc, NOTE_POSTHOC2.md fallback): R4 procedure with the hashed estimator (sklearn LogisticRegression
C = 10, lbfgs, max_iter 2000, as l1_tests.logit / l1t_lib.lod50) on pre-drawn TEP subsamples. The draws are made by
posthoc2.py with generator g3 and passed in an .npz file, so the result does not depend on the number of processes.
Usage: python posthoc2_a3b.py <draws.npz> <runs_main.csv> <out.csv>
"""
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression

DET = None; X = None; Y = None; IDV = None


def lod50(x, y):  # identical to l1t_lib.lod50 (hashed code)
    y = np.asarray(y).astype(int)
    if y.min() == y.max(): return np.nan
    m = LogisticRegression(C=10.0, solver="lbfgs", max_iter=2000).fit(np.asarray(x).reshape(-1, 1), y)
    b1, b0 = float(m.coef_[0, 0]), float(m.intercept_[0])
    return -b0 / b1 if b1 > 0 else np.nan


def width(x, y, idv, boots):  # identical rule to l1t_pipeline.py R4
    bs = []
    for bsel in boots:
        idx = np.concatenate([np.where(idv == k)[0] for k in bsel])
        bs.append(lod50(x[idx], y[idx]))
    bs = np.array(bs); nonfin = float(np.mean(~np.isfinite(bs)))
    if nonfin > 0.05: return np.inf
    lo, hi = np.percentile(bs[np.isfinite(bs)], [5, 95]); return float(hi - lo)


def init(det, x, y, idv):
    global DET, X, Y, IDV
    DET, X, Y, IDV = det, x, y, idv


def one(args):
    t, rows, boots = args
    x, idv = X[rows], IDV[rows]
    ws = [width(x, Y[d][rows], idv, boots) for d in DET]
    return t, int(sum(w <= 3.5 for w in ws)), float(np.median(ws))


if __name__ == "__main__":
    Z = np.load(sys.argv[1], allow_pickle=True)
    RU = pd.read_csv(sys.argv[2]); det = list(Z["detectors"])
    RU = RU.iloc[Z["ru_index"]].reset_index(drop=True)
    x = RU.log2D.to_numpy(float); idv = RU.idv.to_numpy(); y = {d: RU["det_" + d].to_numpy() for d in det}
    jobs = [(t, Z["rows"][t], list(Z["boots"][t])) for t in range(len(Z["rows"]))]
    with Pool(12, initializer=init, initargs=(det, x, y, idv)) as p:
        res = sorted(p.map(one, jobs, chunksize=4))
    pd.DataFrame(res, columns=["draw", "n_ok", "median_width"]).assign(draw=lambda d: d.draw + 1).to_csv(sys.argv[3], index=False)
    print("done", len(res))
