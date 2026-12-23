"""B2: train detectors on HAI normal train (80 %), score validation (20 %) + test. Saves per-sample scores.
Usage: python b2_detectors.py hai2103 [det1 det2 ...]"""
import sys, time, json, csv
import numpy as np, pandas as pd
from common import *

ver = sys.argv[1] if len(sys.argv) > 1 else "hai2103"
only = sys.argv[2:]
V = VERSIONS[ver]
rng = np.random.default_rng(SEED)

tr = [load(ver, n) for n in V["train"]]
te = [load(ver, n) for n in V["test"]]
TAGS = tag_cols(tr[0])
Xtr_all = np.concatenate([d[TAGS].values.astype(np.float64) for d in tr])
ftr = np.concatenate([np.full(len(d), i) for i, d in enumerate(tr)])
ncut = int(0.8 * len(Xtr_all))
Xtr_raw, Xva_raw = Xtr_all[:ncut], Xtr_all[ncut:]
ftr_tr, ftr_va = ftr[:ncut], ftr[ncut:]
Xte_raw = np.concatenate([d[TAGS].values.astype(np.float64) for d in te])
fte = np.concatenate([np.full(len(d), i) for i, d in enumerate(te)])
mn, mx = Xtr_raw.min(0), Xtr_raw.max(0)
rngw = np.where(mx - mn > 0, mx - mn, 1.0)
norm = lambda X: ((X - mn) / rngw).astype(np.float32)
Xtr, Xva, Xte = norm(Xtr_raw), norm(Xva_raw), norm(Xte_raw)
D = Xtr.shape[1]
print(ver, "train", Xtr.shape, "val", Xva.shape, "test", Xte.shape, flush=True)

LOG = S0 / "detector_log.csv"


def save(name, sva, ste, secs, hp):
    out = pd.DataFrame({"part": ["val"] * len(sva) + ["test"] * len(ste),
                        "idx": np.r_[np.arange(len(sva)), np.arange(len(ste))],
                        "score": np.r_[sva, ste].astype(np.float64)})
    out.to_parquet(SCORES / f"{ver}_{name}.parquet", index=False)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["version", "detector", "seconds", "seed", "hyperparams", "n_nan_test", "variant_of"])
        w.writerow([ver, name, round(secs, 1), SEED, json.dumps(hp), int(np.isnan(ste).sum()), hp.get("variant_of", "")])
    print(f"  {name}: {secs:.1f}s", flush=True)


def windows_idx(fids, W):
    """indices t (target) such that t-W..t-1 are in same file."""
    ok = np.zeros(len(fids), bool)
    for f in np.unique(fids):
        ii = np.where(fids == f)[0]
        ok[ii[W:]] = True
    return np.where(ok)[0]


def fill_head(score, fids, W):
    """first W samples of each file have no window: give them the first valid score of that file."""
    s = score.copy()
    for f in np.unique(fids):
        ii = np.where(fids == f)[0]
        s[ii[:W]] = s[ii[W]]
    return s


def win_tensor(X, idx, W):
    return np.stack([X[idx - W + k] for k in range(W)], axis=1)  # (n, W, D)


# ---------------- classical ----------------
def det_range():
    f = lambda X: np.maximum(np.maximum(X - 1, -X), 0).max(1)
    return f(Xva), f(Xte), {"rule": "max_j distance outside train [min,max] (normalised)"}

def det_zmax():
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-3)
    f = lambda X: (np.abs(X - mu) / sd).max(1)
    return f(Xva), f(Xte), {"sd_floor": 1e-3}

def det_mahal():
    from sklearn.covariance import LedoitWolf
    S = Xtr[::5]; lw = LedoitWolf().fit(S)
    return lw.mahalanobis(Xva), lw.mahalanobis(Xte), {"estimator": "LedoitWolf", "train_stride": 5}

def det_pca():
    from sklearn.decomposition import PCA
    p = PCA(n_components=0.95, random_state=SEED).fit(Xtr[::5])
    f = lambda X: ((X - p.inverse_transform(p.transform(X))) ** 2).sum(1)
    return f(Xva), f(Xte), {"var": 0.95, "n_comp": int(p.n_components_), "train_stride": 5}

def det_iforest():
    from sklearn.ensemble import IsolationForest
    m = IsolationForest(n_estimators=200, max_samples=256, random_state=SEED, n_jobs=-1).fit(Xtr[::10])
    return -m.score_samples(Xva), -m.score_samples(Xte), {"n_estimators": 200, "max_samples": 256, "train_stride": 10}

def det_hbos():
    nb = 50; edges, logd = [], []
    for j in range(D):
        h, e = np.histogram(Xtr[:, j], bins=nb, range=(0, 1) if Xtr[:, j].max() > Xtr[:, j].min() else (Xtr[0, j] - .5, Xtr[0, j] + .5))
        d = h / h.sum(); edges.append(e); logd.append(-np.log(d + 1e-6))
    def f(X):
        s = np.zeros(len(X))
        for j in range(D):
            b = np.clip(np.searchsorted(edges[j], X[:, j], side="right") - 1, 0, nb - 1)
            out = (X[:, j] < edges[j][0]) | (X[:, j] > edges[j][-1])
            s += np.where(out, -np.log(1e-6), logd[j][b])
        return s
    return f(Xva), f(Xte), {"bins": nb, "eps": 1e-6, "out_of_range": "max penalty"}

def det_knn():
    from sklearn.neighbors import NearestNeighbors
    R = Xtr[::100]; nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(R)
    f = lambda X: nn.kneighbors(X)[0].mean(1)
    return f(Xva), f(Xte), {"k": 5, "train_stride": 100, "n_ref": len(R)}

def det_lof():
    from sklearn.neighbors import LocalOutlierFactor
    R = Xtr[::100]; m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(R)
    return -m.score_samples(Xva), -m.score_samples(Xte), {"k": 20, "train_stride": 100, "n_ref": len(R)}

_ridge_cache = {}
def ridge_resid():
    if "r" in _ridge_cache:
        return _ridge_cache["r"]
    from sklearn.linear_model import Ridge
    W = 10
    itr = windows_idx(ftr_tr, W)[::5]
    m = Ridge(alpha=1.0).fit(win_tensor(Xtr, itr, W).reshape(len(itr), -1), Xtr[itr])
    def res(X, fids):
        ii = windows_idx(fids, W); r = np.full(X.shape, np.nan, np.float32)
        for c in range(0, len(ii), 50000):
            jj = ii[c:c + 50000]
            r[jj] = X[jj] - m.predict(win_tensor(X, jj, W).reshape(len(jj), -1))
        return r
    _ridge_cache["r"] = (res(Xva, ftr_va), res(Xte, fte), W)
    return _ridge_cache["r"]

def det_ridge():
    rva, rte, W = ridge_resid()
    f = lambda r, fids: fill_head(np.nanmean(r ** 2, 1), fids, W)
    return f(rva, ftr_va), f(rte, fte), {"window": W, "alpha": 1.0, "train_stride": 5}

def det_cusum():
    rva, rte, W = ridge_resid()
    # standardise residuals with first half of validation (normal), CUSUM per tag, score = max_j S_j
    h = len(rva) // 2
    mu, sd = np.nanmean(rva[:h], 0), np.maximum(np.nanstd(rva[:h], 0), 1e-4)
    kk = 0.5
    def f(r, fids):
        z = np.abs((np.nan_to_num(r) - mu) / sd)
        S = np.zeros(z.shape, np.float32); prev = np.zeros(D, np.float32); pf = None
        for t in range(len(z)):
            if fids[t] != pf:
                prev[:] = 0; pf = fids[t]
            prev = np.maximum(0, prev + z[t] - kk - 1.0)  # reference: |z| ~ 0.8 under normal; drift k = 1.5 total
            S[t] = prev
        return np.minimum(S.max(1), 1e6)
    return f(rva, ftr_va), f(rte, fte), {"base": "ridge residual", "k": 1.5, "std_from": "first half of validation"}

# ---------------- neural (torch, CPU) ----------------
def torch_setup():
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(8)
    return torch

def train_loop(torch, model, make_batch, n, epochs, bs=256, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = np.random.default_rng(SEED)
    for ep in range(epochs):
        perm = g.permutation(n); tot = 0
        for b in range(0, n, bs):
            loss = make_batch(perm[b:b + bs])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(perm[b:b + bs])
        print(f"    ep{ep} loss {tot / n:.5f}", flush=True)

def det_ae():
    torch = torch_setup(); nn = torch.nn
    m = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, D))
    T = torch.tensor(Xtr[::5])
    train_loop(torch, m, lambda b: ((m(T[b]) - T[b]) ** 2).mean(), len(T), 10)
    m.eval()
    def f(X):
        with torch.no_grad():
            out = []
            for c in range(0, len(X), 65536):
                x = torch.tensor(X[c:c + 65536]); out.append(((m(x) - x) ** 2).mean(1).numpy())
            return np.concatenate(out)
    return f(Xva), f(Xte), {"arch": "79-64-16-64-79 ReLU", "epochs": 10, "train_stride": 5, "lr": 1e-3}

class Fore:
    pass

def det_forecast(kind):
    torch = torch_setup(); nn = torch.nn
    W = 30
    class GRU(nn.Module):
        def __init__(s):
            super().__init__(); s.g = nn.GRU(D, 64, num_layers=2, batch_first=True); s.o = nn.Linear(64, D)
        def forward(s, x):
            return s.o(s.g(x)[0][:, -1])
    class CNN(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.Sequential(nn.Conv1d(D, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
                                nn.AdaptiveAvgPool1d(1))
            s.o = nn.Linear(64, D)
        def forward(s, x):
            return s.o(s.c(x.transpose(1, 2)).squeeze(-1))
    m = GRU() if kind == "gru" else CNN()
    itr = windows_idx(ftr_tr, W)[::10]
    Xt = torch.tensor(Xtr)
    def mb(b):
        idx = torch.tensor(itr[b])
        x = torch.stack([Xt[idx - W + k] for k in range(W)], 1)
        return ((m(x) - Xt[idx]) ** 2).mean()
    train_loop(torch, m, mb, len(itr), 5)
    m.eval()
    def f(X, fids):
        ii = windows_idx(fids, W); s = np.full(len(X), np.nan); XT = torch.tensor(X)
        with torch.no_grad():
            for c in range(0, len(ii), 8192):
                idx = torch.tensor(ii[c:c + 8192])
                x = torch.stack([XT[idx - W + k] for k in range(W)], 1)
                s[ii[c:c + 8192]] = ((m(x) - XT[idx]) ** 2).mean(1).numpy()
        return fill_head(s, fids, W)
    hp = {"window": W, "epochs": 5, "train_stride": 10, "lr": 1e-3,
          "arch": "GRU 2x64" if kind == "gru" else "Conv1d(79,64,5)-Conv1d(64,64,5)-GAP-Linear"}
    return f(Xva, ftr_va), f(Xte, fte), hp

def det_gru():
    return det_forecast("gru")

def det_cnn():
    return det_forecast("cnn")

def det_usad():
    torch = torch_setup(); nn = torch.nn
    W = 10; IN = W * D; Z = 40
    enc = nn.Sequential(nn.Linear(IN, IN // 2), nn.ReLU(), nn.Linear(IN // 2, IN // 4), nn.ReLU(), nn.Linear(IN // 4, Z), nn.ReLU())
    mk = lambda: nn.Sequential(nn.Linear(Z, IN // 4), nn.ReLU(), nn.Linear(IN // 4, IN // 2), nn.ReLU(), nn.Linear(IN // 2, IN), nn.Sigmoid())
    d1, d2 = mk(), mk()
    itr = windows_idx(ftr_tr, W)[::10]
    T = torch.tensor(win_tensor(Xtr, itr, W).reshape(len(itr), -1))
    o1 = torch.optim.Adam(list(enc.parameters()) + list(d1.parameters()), 1e-3)
    o2 = torch.optim.Adam(list(enc.parameters()) + list(d2.parameters()), 1e-3)
    g = np.random.default_rng(SEED); E = 5
    for ep in range(1, E + 1):
        perm = g.permutation(len(T))
        for b in range(0, len(T), 256):
            x = T[perm[b:b + 256]]
            z = enc(x); w1 = d1(z); w2 = d2(z); w3 = d2(enc(w1))
            l1 = 1 / ep * ((x - w1) ** 2).mean() + (1 - 1 / ep) * ((x - w3) ** 2).mean()
            o1.zero_grad(); l1.backward(); o1.step()
            z = enc(x); w1 = d1(z); w2 = d2(z); w3 = d2(enc(w1))
            l2 = 1 / ep * ((x - w2) ** 2).mean() - (1 - 1 / ep) * ((x - w3) ** 2).mean()
            o2.zero_grad(); l2.backward(); o2.step()
        print(f"    ep{ep} l1 {l1.item():.5f} l2 {l2.item():.5f}", flush=True)
    def f(X, fids):
        ii = windows_idx(fids, W); s = np.full(len(X), np.nan)
        with torch.no_grad():
            for c in range(0, len(ii), 16384):
                jj = ii[c:c + 16384]
                x = torch.tensor(win_tensor(X, jj, W).reshape(len(jj), -1))
                w1 = d1(enc(x)); w3 = d2(enc(w1))
                s[jj] = (0.5 * ((x - w1) ** 2).mean(1) + 0.5 * ((x - w3) ** 2).mean(1)).numpy()
        return fill_head(s, fids, W)
    return f(Xva, ftr_va), f(Xte, fte), {"window": W, "latent": Z, "epochs": E, "alpha": 0.5, "beta": 0.5, "train_stride": 10}

DETS = {"range": det_range, "zmax": det_zmax, "mahal": det_mahal, "pca": det_pca, "iforest": det_iforest,
        "hbos": det_hbos, "knn": det_knn, "lof": det_lof, "ridge": det_ridge, "ae": det_ae, "gru": det_gru,
        "cnn": det_cnn, "usad": det_usad, "cusum": det_cusum}

for name, fn in DETS.items():
    if only and name not in only:
        continue
    if (SCORES / f"{ver}_{name}.parquet").exists() and not only:
        print("skip", name); continue
    t0 = time.time()
    try:
        sva, ste, hp = fn()
    except Exception as e:
        print("FAIL", name, repr(e), flush=True)
        with open(S0 / "detector_failures.txt", "a", encoding="utf-8") as fh:
            fh.write(f"{ver}\t{name}\t{e!r}\n")
        continue
    secs = time.time() - t0
    if secs > 2400:
        print("OVER 40 MIN", name)
        with open(S0 / "detector_failures.txt", "a", encoding="utf-8") as fh:
            fh.write(f"{ver}\t{name}\t>40min ({secs:.0f}s), dropped per prereg\n")
        continue
    save(name, sva, ste, secs, hp)
print("done")
