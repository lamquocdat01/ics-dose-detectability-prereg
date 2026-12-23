"""CC-1: attack dose and detection (cc/PREREG_CC_N03.md). Writes cc/cc1_*.csv, cc/cc1_gates.json.
Usage: python cc_1_dose.py [outdir]"""
import sys, json, warnings
from sklearn.linear_model import LogisticRegression
from cc_lib import *
warnings.filterwarnings("ignore")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else CC
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEEDCC)
S, TO = load_r0(); meta = r0_meta()


def logit(X, y, C=10.0):
    m = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)
    m.fit(X, y); return m


def build(kind="C", spec=0.95, thr="orc"):
    """attack table: version, id, log2D, y_d (14 columns), p; pseudo-label table likewise."""
    dt = dose_tables(S, TO, meta, kind, spec)
    A, P = [], []
    for vn, (a, p) in dt.items():
        ver = VN2VER[vn]; torc, tpt = thresholds(vn)
        th = torc if thr == "orc" else tpt
        a = a[[((vn, int(i)) in meta) for i in a.id]].copy()
        Ya = detect_matrix(ver, list(zip(a.s, a.e)), th); Yp = detect_matrix(ver, list(zip(p.s, p.e)), th)
        for d, (df, Y) in enumerate(((a, Ya), (p, Yp))):
            df = df.copy(); df["version"] = vn
            for j, det in enumerate(DETECTORS): df[det] = Y[:, j]
            df["p"] = Y.mean(1)
            (A if d == 0 else P).append(df)
    return pd.concat(A, ignore_index=True), pd.concat(P, ignore_index=True)


res = {"prereg_sha256": (CC / "PREREG_HASH.txt").read_text().split()[0]}
A, P = build()
A.to_csv(OUT / "cc1_attacks_main.csv", index=False); P.to_csv(OUT / "cc1_pseudo_main.csv", index=False)
Am = A[np.isfinite(A.R)]

# G-D0
d0 = {}
for vn in POOL:
    n = int(((Am.version == vn)).sum()); pr = float(P[P.version == vn][DETECTORS].values.mean())
    d0[vn] = dict(n_dose=n, pseudo_detect_rate=pr, ok=bool(n >= 30 and pr <= 0.15))
res["G-D0"] = dict(per_version=d0, verdict="ĐẠT" if all(x["ok"] for x in d0.values()) else "N/A")

# G-D1 + control (a)
def d1(Ax, Px=None, nperm=10000):
    r = {}
    for vn in POOL:
        x = Ax[(Ax.version == vn) & np.isfinite(Ax.R)]
        rho, p = perm_p(x.p.values, x.log2D.values, rng, nperm)
        r[vn] = dict(n=len(x), rho=rho, p=p)
        if Px is not None:
            q = x.log2D.quantile(0.25)
            r[vn].update(detect_low25=float(x[x.log2D <= q].p.mean()), detect_all=float(x.p.mean()),
                         pseudo_rate=float(Px[Px.version == vn][DETECTORS].values.mean()))
    return r
main_d1 = d1(A, P)
cells = {}
for name, kw in (("T_pt", dict(thr="pt")), ("tagset_A", dict(kind="A")), ("tagset_D", dict(kind="D")), ("spec_2pct", dict(spec=0.98))):
    Ax, Px = build(**kw); Ax.to_csv(OUT / f"cc1_attacks_{name}.csv", index=False)
    cells[name] = d1(Ax, Px, 2000)
ok1 = all(main_d1[v]["rho"] >= 0.5 and main_d1[v]["p"] <= 0.01 for v in POOL)
art = [f"{c}:{v}" for c, r in cells.items() for v in POOL if not (r[v]["rho"] >= 0.30)]
res["G-D1"] = dict(main=main_d1, cells=cells, artefact=art, verdict=("ĐẠT" if ok1 else "TRƯỢT") + (" + TẠO TÁC" if art else ""))

# G-D2: pooled logistic, bootstrap over attacks
def long(Ax):
    rows = []
    for _, r in Ax.iterrows():
        for det in DETECTORS:
            if r[det] >= 0: rows.append((r.version, int(r.id), det, float(r.log2D), int(r[det])))
    return pd.DataFrame(rows, columns=["version", "id", "det", "log2D", "y"])
L = long(Am)
def design(L, with_dose):
    X = np.column_stack([(L.version == "22.04").astype(float)] + [(L.det == d).astype(float) for d in DETECTORS[1:]] +
                        ([L.log2D.values] if with_dose else []))
    return X
def betas(L):
    b0 = logit(design(L, False), L.y.values).coef_[0][0]
    b1 = logit(design(L, True), L.y.values).coef_[0][0]
    return b0, b1
b0, b1 = betas(L)
keys = {vn: Am[Am.version == vn].id.values for vn in POOL}
grp = {k: g for k, g in L.groupby(["version", "id"])}
bs = []
for it in range(2000):
    parts = []
    for vn in POOL:
        for i in rng.choice(keys[vn], len(keys[vn]), replace=True):
            parts.append(grp[(vn, int(i))])
    Lb = pd.concat(parts, ignore_index=True)
    if Lb.y.nunique() < 2: continue
    bs.append(betas(Lb))
bs = np.array(bs)
ci0 = np.quantile(bs[:, 0], [0.05, 0.95]); ci1 = np.quantile(bs[:, 1], [0.05, 0.95])
red = 1 - abs(b1) / abs(b0)
c0 = not (ci0[0] <= 0 <= ci0[1]); c1 = ci1[0] <= 0 <= ci1[1]
v2 = "ĐẠT" if (c0 and c1 and red >= 0.60) else ("TRƯỢT" if red < 0.30 else "KHÔNG ĐẠT (giữa)")
res["G-D2"] = dict(beta_release_m0=b0, ci90_m0=ci0.tolist(), beta_release_m1=b1, ci90_m1=ci1.tolist(), reduction=red,
                   n_boot=len(bs), verdict=v2)

# G-D3 + LoD50
rows = []; fits = {}
for vn in POOL:
    x = Am[Am.version == vn]
    for det in DETECTORS:
        z = x[x[det] >= 0]
        if z[det].nunique() < 2:
            fits[(vn, det)] = None; continue
        m = logit(z[["log2D"]].values, z[det].values); fits[(vn, det)] = m
d3 = {}
for src, dst in (("21.03", "22.04"), ("22.04", "21.03")):
    xs, xd = Am[Am.version == src], Am[Am.version == dst]; err, errn = [], []
    for det in DETECTORS:
        obs = float(xd[det].mean()); naive = float(xs[det].mean()); m = fits[(src, det)]
        pred = float(m.predict_proba(xd[["log2D"]].values)[:, 1].mean()) if m is not None else naive
        err.append(abs(pred - obs)); errn.append(abs(naive - obs))
        rows.append(dict(src=src, dst=dst, detector=det, observed=obs, predicted=pred, naive=naive))
    d3[f"{src}->{dst}"] = dict(mae=float(np.mean(err)), mae_naive=float(np.mean(errn)))
ok3 = all(v["mae"] <= 0.15 and v["mae"] <= 0.5 * v["mae_naive"] for v in d3.values())
res["G-D3"] = dict(directions=d3, verdict="ĐẠT" if ok3 else "TRƯỢT")
pd.DataFrame(rows).to_csv(OUT / "cc1_transfer.csv", index=False)
lod = []
for vn in POOL:
    for det in DETECTORS:
        m = fits[(vn, det)]
        b0_, b1_ = (m.intercept_[0], m.coef_[0][0]) if m is not None else (np.nan, np.nan)
        lod.append(dict(version=vn, detector=det, b0=b0_, b1=b1_, log2_LoD50=(-b0_ / b1_) if b1_ > 0 else np.nan,
                        detect_rate=float(Am[Am.version == vn][det].mean())))
LOD = pd.DataFrame(lod); LOD.to_csv(OUT / "cc1_lod50.csv", index=False)
below = {}
for vn in POOL:
    mn = LOD[LOD.version == vn].log2_LoD50.min(); x = Am[Am.version == vn]
    below[vn] = dict(min_log2_LoD50=float(mn), frac_below_all=float((x.log2D < mn).mean()), frac_undetected_by_all=float((x.p == 0).mean()))
res["below_LoD50"] = below

# CC-1 outcome
v1 = res["G-D1"]["verdict"]
if res["G-D0"]["verdict"] == "N/A": out = "N/A"
elif not ok1: out = "TRƯỢT"
elif v2 == "ĐẠT" and ok3 and not art: out = "ĐẠT"
else: out = "MỘT PHẦN"
res["CC1"] = out

# 20.07 (reported separately)
a7 = pd.read_csv(N10W / "p2007" / "main" / "attacks_2007.csv", dtype={"version": str})
p7 = pd.read_csv(N10W / "p2007" / "main" / "pseudo_2007.csv", dtype={"version": str})
m7 = pd.read_parquet(DATA / "hai2007_test_meta.parquet"); lab = m7.lab.values.astype(bool)
li = np.flatnonzero(lab); brk = np.r_[True, np.diff(li) != 1]; s7 = li[brk]; e7 = li[np.r_[brk[1:], True]]
st = pd.to_datetime(m7.t.values[s7], unit="s").strftime("%Y-%m-%d %H:%M:%S")
idx = {x: i for i, x in enumerate(st)}
a7 = a7[a7.start.isin(idx)].copy(); a7["s"] = [s7[idx[x]] for x in a7.start]; a7["e"] = [e7[idx[x]] for x in a7.start]
r7 = {}
for kind in ("C", "A", "D"):
    for thn in ("orc", "pt"):
        c = float(np.nanquantile(p7[f"ratio_{kind}"], 0.95)); x = a7[np.isfinite(a7[f"ratio_{kind}"])].copy()
        x["log2D"] = np.log2(np.maximum(x[f"ratio_{kind}"] / c, 2.0 ** -8))
        torc, tpt = thresholds("20.07")
        Y = detect_matrix("hai2007", list(zip(x.s, x.e)), torc if thn == "orc" else tpt); x["p"] = Y.mean(1)
        rho, p = perm_p(x.p.values, x.log2D.values, rng, 2000)
        r7[f"{kind}_{thn}"] = dict(n=len(x), rho=rho, p=p, detect_mean=float(x.p.mean()), n_attacks_matched=len(a7))
        if kind == "C" and thn == "orc":
            for j, det in enumerate(DETECTORS): x[det] = Y[:, j]
            x.to_csv(OUT / "cc1_attacks_2007.csv", index=False)
res["v2007"] = dict(cells=r7, pseudo="N/A (pseudo_2007.csv không có vị trí)")
json.dump(res, open(OUT / "cc1_gates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: res[k] for k in ("G-D0", "G-D2", "G-D3", "CC1", "below_LoD50")}, indent=1, ensure_ascii=False, default=float))
print(json.dumps(res["G-D1"], indent=1, ensure_ascii=False, default=float))
print(json.dumps(res["v2007"], indent=1, ensure_ascii=False, default=float))
