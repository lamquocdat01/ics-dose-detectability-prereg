"""Post hoc analyses, round 2 (A1-A3), exactly as written in P3/posthoc2/NOTE_POSTHOC2.md (hashed before computing).

Reads released result tables only (no raw process data, no detector re-run); writes P3/posthoc2/*.csv and posthoc2.json.
Every result here is POST HOC and changes no gate label.
"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
OUT = P3 / "posthoc2"
SEED = 20261220
NB, NPERM, C_REG = 2000, 10000, 10.0
DET = ["range", "zmax", "mahal", "pca", "iforest", "hbos", "knn", "lof", "ridge", "ae", "gru", "cnn", "usad", "cusum"]
SIMPLE = ["range", "zmax", "mahal", "pca"]
LEARNED = [d for d in DET if d not in SIMPLE]

# the note must be unchanged since it was hashed
# (addendum 1 was appended later; the first 7,162 bytes are the note as hashed on 2026-12-21)
rec = (OUT / "NOTE_POSTHOC2_HASH.txt").read_text(encoding="ascii").splitlines()[0].split()[0]
assert hashlib.sha256((OUT / "NOTE_POSTHOC2.md").read_bytes()[:7162]).hexdigest() == rec, "NOTE_POSTHOC2.md changed after hashing"

R = {}


def rho(x, y):
    return float(spearmanr(x, y).correlation)


def ci(a, q=(2.5, 97.5)):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(v) for v in np.percentile(a, q)]


def perm_p(x, y, rng, n=NPERM):
    obs = rho(x, y); ry = np.array(y, float)
    ge = sum(rho(x, rng.permutation(ry)) >= obs for _ in range(n))
    return (1 + ge) / (1 + n)


def partial_rank(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


# ------------------------------------------------------------------------------------------------------------------- A1
g1 = np.random.default_rng(SEED)
H = pd.read_csv(ROOT / "l1" / "run_2305" / "h1_attacks_main.csv")
H = H[np.isfinite(H.log2D)].reset_index(drop=True)
gh = json.load(open(ROOT / "l1" / "run_2305" / "gates.json", encoding="utf-8"))
H["L"] = H.e - H.s
r_dose = rho(H.log2D, H.p)
assert abs(r_dose - gh["H1"]["cells"]["main"]["rho"]) < 1e-12 and len(H) == gh["H1"]["cells"]["main"]["n"]
n = len(H)
bd, bl, bdel, bpart = [], [], [], []
for _ in range(NB):
    i = g1.integers(0, n, n); h = H.iloc[i]
    a, b = rho(h.log2D, h.p), rho(h.L, h.p)
    bd.append(a); bl.append(b); bdel.append(a - b); bpart.append(partial_rank(h.log2D, h.p, h.L))
r_len = rho(H.L, H.p); r_part = partial_rank(H.log2D, H.p, H.L)
R["A1a"] = dict(n=n, rho_dose=r_dose, rho_dose_ci95=ci(bd), rho_length=r_len, rho_length_ci95=ci(bl),
                delta_dose_minus_length=r_dose - r_len, delta_ci95=ci(bdel), rho_dose_length=rho(H.log2D, H.L),
                length_s_median=float(H.L.median()), length_s_range=[float(H.L.min()), float(H.L.max())],
                max_abs_z="not computed: not in any released result file; needs raw process data (to be analysed later)")
R["A1b"] = dict(partial_rho_dose_given_length=r_part, ci95=ci(bpart))
sub = {}
for name, cols in (("learned_sequential_10", LEARNED), ("simple_4", SIMPLE)):
    pv = H[cols].mean(1).to_numpy()
    r = rho(H.log2D, pv); pp = perm_p(H.log2D.to_numpy(), pv, g1)
    bs = []
    for _ in range(NB):
        i = g1.integers(0, n, n); bs.append(rho(H.log2D.to_numpy()[i], pv[i]))
    sub[name] = dict(detectors=cols, rho=r, p_one_sided=pp, ci95=ci(bs))
R["A1c"] = sub
tpt = gh["H1"]["cells"]["T_pt"]
R["A1d"] = dict(main=dict(rho=r_dose, p=gh["H1"]["cells"]["main"]["p"], n=n),
                T_pt_validation_threshold=dict(rho=tpt["rho"], p=tpt["p"], n=tpt["n"], n_perm=tpt["n_perm"]))
pd.DataFrame([dict(analysis="A1a", quantity="rho(log2D, p)", value=r_dose, lo=ci(bd)[0], hi=ci(bd)[1]),
              dict(analysis="A1a", quantity="rho(length, p)", value=r_len, lo=ci(bl)[0], hi=ci(bl)[1]),
              dict(analysis="A1a", quantity="rho_dose - rho_length", value=r_dose - r_len, lo=ci(bdel)[0], hi=ci(bdel)[1]),
              dict(analysis="A1b", quantity="partial rho(log2D, p | length)", value=r_part, lo=ci(bpart)[0], hi=ci(bpart)[1])]
             + [dict(analysis="A1c", quantity=f"rho(log2D, p_{k}) [one-sided perm p={v['p_one_sided']:.5f}]", value=v["rho"],
                     lo=v["ci95"][0], hi=v["ci95"][1]) for k, v in sub.items()]).to_csv(OUT / "a1_h1_checks.csv", index=False)

# ------------------------------------------------------------------------------------------------------------------- A2
g2 = np.random.default_rng(SEED)
T = ROOT / "l1t" / "run_tep"
gt = json.load(open(T / "gates.json", encoding="utf-8"))
C = pd.read_csv(T / "cells_main.csv").dropna(subset=["det_rate", "log2D_med"])
f4 = sorted(k for k, g in C.groupby("idv") if g.mag.nunique() == 4)
C4 = C[C.idv.isin(f4)].copy()
RU = pd.read_csv(T / "runs_main.csv")
RU = RU[RU.set_index(["idv", "mag"]).index.isin(C.set_index(["idv", "mag"]).index)]
RU = RU[np.isfinite(RU.log2D)].reset_index(drop=True)


def centred_ranks(df, cols):
    out = df.copy()
    for c in cols:
        out[c + "_cr"] = df.groupby("idv")[c].transform(lambda s: rankdata(s) - rankdata(s).mean())
    return out


def strat(df, y, faults=None, w=None):
    if faults is not None:  # bootstrap: concatenate the drawn faults (a fault drawn twice enters twice)
        df = pd.concat([df[df.idv == k] for k in faults], ignore_index=True)
    a, b = df["mag_cr"].to_numpy(), df[y + "_cr"].to_numpy()
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


CC = centred_ranks(C4, ["mag", "det_rate", "log2D_med"])
RU4 = RU[RU.idv.isin(f4)].copy()
RR = centred_ranks(RU4, ["mag", "det_rate", "log2D"])
st = {}
boots_f = [g2.choice(f4, len(f4), replace=True) for _ in range(NB)]
for lvl, df, ys in (("cell", CC, ["det_rate", "log2D_med"]), ("run", RR, ["det_rate", "log2D"])):
    for y in ys:
        est = strat(df, y)
        bs = [strat(df, y, faults=b) for b in boots_f]
        st[f"{lvl}:{y}"] = dict(rho_strat=est, ci95=ci(bs), n_faults=len(f4), n_units=len(df))
R["A2a"] = st
pd.DataFrame([dict(level=k.split(":")[0], outcome=k.split(":")[1], **{kk: v for kk, v in d.items() if kk != "ci95"},
                   lo=d["ci95"][0], hi=d["ci95"][1]) for k, d in st.items()]).to_csv(OUT / "a2_stratified.csv", index=False)


def group_of(i):
    return ("step (IDV1-7)" if i <= 7 else "random variation (IDV8-12)" if i <= 12 else "slow drift (IDV13)" if i == 13 else
            "sticking valve (IDV14-15)" if i <= 15 else "unknown type (IDV16-20)" if i <= 20 else "Bathelt (IDV21-28)")


rows = []
for k, g in C4.groupby("idv"):
    g = g.sort_values("mag")
    rows.append(dict(idv=k, group=group_of(k), rho_det=rho(g.mag, g.det_rate), rho_dose=rho(g.mag, g.log2D_med),
                     det_monotone=bool(np.all(np.diff(g.det_rate.to_numpy()) >= 0)),
                     dose_monotone=bool(np.all(np.diff(g.log2D_med.to_numpy()) >= 0)),
                     dose_range_log2=float(g.log2D_med.max() - g.log2D_med.min()),
                     dose_flat=bool(g.log2D_med.max() - g.log2D_med.min() < 1),
                     det_25=float(g.det_rate.iloc[0]), det_100=float(g.det_rate.iloc[-1]),
                     dose_25=float(g.log2D_med.iloc[0]), dose_100=float(g.log2D_med.iloc[-1])))
BF = pd.DataFrame(rows); BF.to_csv(OUT / "a2_by_fault.csv", index=False)
GR = BF.groupby("group").agg(n_faults=("idv", "size"), median_rho_det=("rho_det", "median"), median_rho_dose=("rho_dose", "median"),
                             n_det_monotone=("det_monotone", "sum"), n_dose_monotone=("dose_monotone", "sum"),
                             n_dose_flat=("dose_flat", "sum")).reset_index()
GR.to_csv(OUT / "a2_by_group.csv", index=False)
# consistency with the per-fault values already released (gates.json R1/R2 per_fault)
pf1, pf2 = gt["R1"]["per_fault"], gt["R2"]["per_fault"]
def pfval(pf, k):
    v = pf.get(str(k), pf.get(k)) if isinstance(pf, dict) else None
    return v if not isinstance(v, dict) else v.get("rho")
dev = [abs(r.rho_dose - pfval(pf2, r.idv)) for r in BF.itertuples() if pfval(pf2, r.idv) is not None and np.isfinite(r.rho_dose)]
R["A2b"] = dict(n_faults=len(BF), n_det_monotone=int(BF.det_monotone.sum()), n_dose_monotone=int(BF.dose_monotone.sum()),
                n_dose_flat=int(BF.dose_flat.sum()), median_rho_det=float(BF.rho_det.median()), median_rho_dose=float(BF.rho_dose.median()),
                n_rho_dose_pos=int((BF.rho_dose > 0).sum()), n_rho_det_pos=int((BF.rho_det > 0).sum()),
                max_dev_vs_released_R2_per_fault=float(max(dev)) if dev else None, groups=GR.to_dict("records"))

PS = pd.read_csv(T / "pseudo.csv")
cw = {w: float(np.percentile(PS[w], 95)) for w in ("R_main", "R_s1_W100", "R_s2_whole")}
c_ok = abs(cw["R_main"] - gt["c_main"]) < 5e-4
win = []
for w in ("R_main", "R_s1_W100", "R_s2_whole"):
    for mg, g in RU.groupby("mag"):
        v = g[w].to_numpy(float); v = v[np.isfinite(v)]
        win.append(dict(window=w, c_w=cw[w], mag=int(mg), n_runs=len(v), share_D_below_1=float(np.mean(v / cw[w] < 1))))
pd.DataFrame(win).to_csv(OUT / "a2_windows.csv", index=False)
R["A2c"] = dict(c_by_window=cw, c_main_released=gt["c_main"], c_main_reproduced=bool(c_ok), table=win)


# ------------------------------------------------------------------------------------------------------------------- A3
def fit_lod50(x, y, W):
    """Weighted L2-penalised logistic regression, sklearn objective 0.5*b1^2 + C*sum w*logloss (intercept free),
    solved by Newton's method for every row of W at once. Returns LoD50 = -b0/b1 (NaN if one class or b1 <= 0)."""
    W = np.atleast_2d(W).astype(float); x = np.asarray(x, float); y = np.asarray(y, float)
    B = W.shape[0]; b0 = np.zeros(B); b1 = np.zeros(B)
    npos, ntot = W @ y, W.sum(1)
    one = (npos <= 0) | (npos >= ntot)
    for _ in range(100):
        z = np.clip(b0[:, None] + b1[:, None] * x[None, :], -35, 35); p = 1 / (1 + np.exp(-z))
        r = W * (p - y[None, :]); s = W * p * (1 - p)
        g0 = C_REG * r.sum(1); g1_ = b1 + C_REG * (r * x).sum(1)
        h00 = C_REG * s.sum(1) + 1e-12; h01 = C_REG * (s * x).sum(1); h11 = 1 + C_REG * (s * x * x).sum(1)
        det = h00 * h11 - h01 ** 2
        d0 = (h11 * g0 - h01 * g1_) / det; d1 = (h00 * g1_ - h01 * g0) / det
        b0 = np.where(one, b0, b0 - d0); b1 = np.where(one, b1, b1 - d1)
        if np.nanmax(np.abs(np.where(one, 0, d0)) + np.abs(np.where(one, 0, d1))) < 1e-12: break
    out = np.where((~one) & (b1 > 0), -b0 / np.where(b1 == 0, 1, b1), np.nan)
    return out


def r4_detector(x, y, Wb):
    est = float(fit_lod50(x, y, np.ones((1, len(x))))[0])
    bs = fit_lod50(x, y, Wb); nonfin = float(np.mean(~np.isfinite(bs)))
    if nonfin > 0.05: return est, np.nan, np.nan, np.inf, nonfin
    lo, hi = np.percentile(bs[np.isfinite(bs)], [5, 95]); return est, float(lo), float(hi), float(hi - lo), nonfin


def fault_weights(idv, boots):
    idx = {k: np.where(idv == k)[0] for k in np.unique(idv)}
    W = np.zeros((len(boots), len(idv)))
    for b, sel in enumerate(boots):
        ks, cnt = np.unique(sel, return_counts=True)
        for k, c in zip(ks, cnt): W[b, idx[k]] += c
    return W


# validation of the solver against the released R4 (hashed seed 20261206 + 4, as in l1t_pipeline.py)
DM = pd.read_csv(T / "detectors_main.csv").set_index("detector")
OK = list(DM.index)
rngb = np.random.default_rng(20261206 + 4)
faults_all = sorted(RU.idv.unique())
boots = [rngb.choice(faults_all, len(faults_all), replace=True) for _ in range(NB)]
Wfull = fault_weights(RU.idv.to_numpy(), boots)
val = []
for d in OK:
    est, lo, hi, wd, nf = r4_detector(RU.log2D.to_numpy(), RU["det_" + d].to_numpy(), Wfull)
    val.append(dict(detector=d, lod50=est, lod50_released=DM.loc[d, "lod50"], width=wd, width_released=DM.loc[d, "width"],
                    dlod=abs(est - DM.loc[d, "lod50"]), dwidth=abs(wd - DM.loc[d, "width"])))
VAL = pd.DataFrame(val); VAL.to_csv(OUT / "a3_solver_validation.csv", index=False)
solver_ok = bool((VAL.dlod <= 1e-4).all() and (VAL.dwidth <= 1e-3).all() and (VAL.width <= 3.5).sum() == (DM.width <= 3.5).sum())
R["A3_solver_validation"] = dict(max_abs_dev_lod50=float(VAL.dlod.max()), max_abs_dev_width=float(VAL.dwidth.max()),
                                 n_ok_reproduced=int((VAL.width <= 3.5).sum()), n_ok_released=int((DM.width <= 3.5).sum()), passed=solver_ok)
# NOTE rule: if the Newton solver does not reproduce the release within the stated tolerances, A3 uses the hashed
# estimator itself (sklearn, identical to l1t_lib.lod50) and A3b uses 200 bootstrap resamples per draw.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc2_a3b import lod50 as lod50_sk  # noqa: E402
NB3 = NB if solver_ok else 200
R["A3_solver_validation"]["consequence"] = ("Newton solver used" if solver_ok else
                                            "fallback: hashed sklearn estimator for A3a(ii) (2,000 resamples) and A3b (200 resamples per draw)")
print("solver validation passed:", solver_ok, flush=True)
g3 = np.random.default_rng(SEED)
# A3a (i) existing exploratory bootstrap, common ruler, 23.05
A1B = pd.read_csv(ROOT / "l1x" / "a1_lod50_bootstrap_KHAMPHA.csv")
def parse_ci(s):
    v = [float(t) for t in re.findall(r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|inf|nan)", str(s), re.I)]
    return v if len(v) == 2 else [np.nan, np.nan]
a3i = []
for r in A1B.itertuples():
    lo, hi = parse_ci(r.LoD50_new_ci90); fin = np.isfinite(lo) and np.isfinite(hi)
    a3i.append(dict(detector=r.detector, lod50_new=r.LoD50_new, ci90_lo=lo, ci90_hi=hi, width=(hi - lo) if fin else np.inf,
                    frac_boot_inf=r.frac_boot_new_inf, ok=bool(fin and (hi - lo) <= 3.5 and r.frac_boot_new_inf <= 0.05)))
A3I = pd.DataFrame(a3i)
# A3a (ii) own ruler, R4 procedure, bootstrap of attacks
att_boots = [g3.integers(0, n, n) for _ in range(NB)]
a3ii = []
xh = H.log2D.to_numpy()
for d in DET:
    yh = H[d].to_numpy()
    if solver_ok:
        Wa = np.stack([np.bincount(b, minlength=n) for b in att_boots]); est, lo, hi, wd, nf = r4_detector(xh, yh, Wa)
    else:
        est = float(lod50_sk(xh, yh)); bs = np.array([lod50_sk(xh[b], yh[b]) for b in att_boots]); nf = float(np.mean(~np.isfinite(bs)))
        if nf > 0.05: lo, hi, wd = np.nan, np.nan, np.inf
        else: lo, hi = np.percentile(bs[np.isfinite(bs)], [5, 95]); wd = float(hi - lo)
    a3ii.append(dict(detector=d, lod50=est, ci90_lo=lo, ci90_hi=hi, width=wd, frac_nonfinite=nf, ok=bool(wd <= 3.5),
                     detect_rate=float(H[d].mean())))
A3II = pd.DataFrame(a3ii)
A3 = A3I.add_prefix("common_ruler_A1_").rename(columns={"common_ruler_A1_detector": "detector"}).merge(
    A3II.add_prefix("own_ruler_R4_").rename(columns={"own_ruler_R4_detector": "detector"}), on="detector", how="outer")
A3.to_csv(OUT / "a3_hai_r4_rule.csv", index=False)
R["A3a"] = dict(common_ruler_A1_n_ok=int(A3I.ok.sum()), common_ruler_A1_n=len(A3I), own_ruler_R4_n_ok=int(A3II.ok.sum()), own_ruler_R4_n=len(A3II),
                need=int(np.ceil(8 * 14 / 14)))
# A3b TEP subsampled to 52 runs, stratified by cell
cells = C[["idv", "mag"]].drop_duplicates().to_numpy()
by_cell = {(int(a), int(b)): np.where((RU.idv.values == a) & (RU.mag.values == b))[0] for a, b in cells}
cells = [c for c in map(tuple, cells) if len(by_cell[(int(c[0]), int(c[1]))]) > 0]
all_rows, all_boots = [], []
for t in range(1000):  # all random draws are made here, in order, with g3
    pick = g3.choice(len(cells), 52, replace=False)
    rows_ = np.array([g3.choice(by_cell[(int(cells[j][0]), int(cells[j][1]))]) for j in pick])
    fl = sorted(set(RU.idv.to_numpy()[rows_].tolist()))
    all_rows.append(rows_); all_boots.append([g3.choice(fl, len(fl), replace=True) for _ in range(NB3)])
if solver_ok:
    nok, med_w = [], []
    for rows_, bts in zip(all_rows, all_boots):
        S = RU.iloc[rows_].reset_index(drop=True); Wt = fault_weights(S.idv.to_numpy(), bts)
        ws = [r4_detector(S.log2D.to_numpy(), S["det_" + d].to_numpy(), Wt)[3] for d in OK]
        nok.append(int(sum(w <= 3.5 for w in ws))); med_w.append(float(np.median(ws)))
    pd.DataFrame(dict(draw=range(1, 1001), n_ok=nok, median_width=med_w)).to_csv(OUT / "a3_tep_subsample52.csv", index=False)
else:
    import subprocess
    tmp_runs = OUT / "_a3b_runs_tmp.csv"; tmp_npz = OUT / "_a3b_draws_tmp.npz"
    RU[["idv", "mag", "log2D"] + ["det_" + d for d in OK]].to_csv(tmp_runs, index=False)
    bo = np.empty(len(all_boots), dtype=object); bo[:] = [np.array(b) for b in all_boots]
    np.savez(tmp_npz, rows=np.array(all_rows), boots=bo, detectors=np.array(OK), ru_index=np.arange(len(RU)))
    rc = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve().parent / "posthoc2_a3b.py"), str(tmp_npz), str(tmp_runs),
                         str(OUT / "a3_tep_subsample52.csv")]).returncode
    assert rc == 0, "A3b worker failed"
    tmp_runs.unlink(); tmp_npz.unlink()
    S3 = pd.read_csv(OUT / "a3_tep_subsample52.csv"); nok, med_w = S3.n_ok.tolist(), S3.median_width.tolist()
R["A3b"] = dict(n_draws=1000, n_runs=52, n_detectors=len(OK), bootstrap_resamples_per_draw=NB3, median_n_ok=float(np.median(nok)),
                p05_p95_n_ok=[float(v) for v in np.percentile(nok, [5, 95])], share_draws_n_ok_ge_8=float(np.mean(np.array(nok) >= 8)),
                median_of_median_width=float(np.median(med_w)))
# A3c TEP LoD50 by dose band
def band(v):
    return "<0" if v < 0 else "[0,2)" if v < 2 else "[2,5)" if v < 5 else ">=5"
B3 = DM.reset_index()[["detector", "lod50", "ci90_lo", "ci90_hi", "width"]].copy(); B3["band"] = B3.lod50.map(band)
B3.to_csv(OUT / "a3_tep_lod50_bands.csv", index=False)
runs_band = RU.log2D.map(band).value_counts().to_dict()
R["A3c"] = dict(detectors_by_band=B3.band.value_counts().to_dict(), runs_by_band=runs_band, n_runs=len(RU),
                hai_attacks_by_band_own_ruler=H.log2D.map(band).value_counts().to_dict())
json.dump(R, open(OUT / "posthoc2.json", "w", encoding="utf-8"), indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ("A2c",)}, indent=1, default=float)[:6000])
