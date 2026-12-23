"""CC-4: common dose scale for HAI 21.03 + 22.04 (cc4/PREREG_CC4_N03.md). Reuses the raw deviation scores, thresholds, and detection definition of CC-1.
Usage: python cc4_dose.py [outdir]   (default cc4/)"""
import sys, json, time, warnings
from sklearn.linear_model import LogisticRegression
from cc_lib import *
from lam import lam_star
warnings.filterwarnings("ignore")
CC4 = PROJ / "cc4"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else CC4
OUT.mkdir(parents=True, exist_ok=True)
NB = 2000
S, TO = load_r0(); meta = r0_meta()
TOLV = {vn: TO[TO.version == vn].set_index("tag").tol_T for vn in POOL}
COM = sorted(set(TOLV["21.03"].index) & set(TOLV["22.04"].index))
TP = pd.read_csv(DATA / "cc4" / "tol_pooled.csv").set_index("tag").tol_pooled
TOL = {"own": lambda vn: TOLV[vn],
       "max": lambda vn: pd.concat([TOLV["21.03"][COM], TOLV["22.04"][COM]], axis=1).max(1),
       "min": lambda vn: pd.concat([TOLV["21.03"][COM], TOLV["22.04"][COM]], axis=1).min(1),
       "pooled": lambda vn: TP[COM]}
META_COLS = ("version", "kind", "id", "template", "s", "e", "label_len", "window")


def dose(kind="C", tol="max", restrict=True, pooled_c=True, spec=0.95):
    """attack table + pseudo-labels with R, D, log2D (as cc_lib.dose_tables, replacing tolerance / tag set / coefficient)."""
    tabs = {}
    for vn in POOL:
        TAGS = [c for c in S.columns if c not in META_COLS and S.loc[S.version == vn, c].notna().any()]
        if restrict: TAGS = [t for t in TAGS if t in COM]
        tv = TOL[tol](vn)

        def tagset(seg):
            m = meta.get((vn, seg))
            if m is None: return []
            if kind == "A": return [t for t in m["resp"] if t in TAGS]
            return [t for t in TAGS if t.split("_")[0] in m["subs"]]

        def ratio(row, tags):
            if not tags: return np.nan
            v = np.array([row[t] for t in tags], float); d = np.array([tv[t] for t in tags], float)
            with np.errstate(invalid="ignore"):
                return np.nanmax(v / d) if np.isfinite(v).any() else np.nan
        A = S[(S.version == vn) & (S.kind == "attack") & (S.window == "lab")]
        P = S[(S.version == vn) & (S.kind == "pseudo") & (S.window == "lab")]
        a = pd.DataFrame(dict(id=A.id.astype(int).values, s=A.s.astype(int).values, e=A.e.astype(int).values,
                              R=[ratio(r, tagset(int(r.id))) for _, r in A.iterrows()]))
        p = pd.DataFrame(dict(id=P.id.astype(int).values, R=[ratio(r, tagset(int(r.template))) for _, r in P.iterrows()]))
        a["version"] = vn; p["version"] = vn
        a = a[[((vn, int(i)) in meta) for i in a.id]].copy()
        tabs[vn] = (a, p)
    if pooled_c:
        c = float(np.nanquantile(np.concatenate([tabs[v][1].R.values for v in POOL]), spec)); cs = {v: c for v in POOL}
    else:
        cs = {v: float(np.nanquantile(tabs[v][1].R, spec)) for v in POOL}
    for v in POOL:
        for d in tabs[v]:
            d["c"] = cs[v]; d["D"] = d.R / cs[v]; d["log2D"] = np.log2(np.maximum(d.D, 2.0 ** -8))
    return pd.concat([tabs[v][0] for v in POOL], ignore_index=True), pd.concat([tabs[v][1] for v in POOL], ignore_index=True)


_Y = {}
def ymat(vn, thr):
    """y (attacks x 14) for every attack with meta in release vn; does not depend on dose, so computed once."""
    if (vn, thr) not in _Y:
        a = S[(S.version == vn) & (S.kind == "attack") & (S.window == "lab")]
        a = a[[((vn, int(i)) in meta) for i in a.id]]
        torc, tpt = thresholds(vn)
        Y = detect_matrix(VN2VER[vn], list(zip(a.s.astype(int), a.e.astype(int))), torc if thr == "orc" else tpt)
        _Y[(vn, thr)] = pd.DataFrame(Y, columns=DETECTORS, index=a.id.astype(int).values)
    return _Y[(vn, thr)]


def logit(X, y):
    return LogisticRegression(C=10.0, solver="lbfgs", max_iter=2000).fit(X, y)


def long(Am):
    rows = []
    for _, r in Am.iterrows():
        for det in DETECTORS:
            if r[det] >= 0: rows.append((r.version, int(r.id), det, float(r.log2D), int(r[det])))
    return pd.DataFrame(rows, columns=["version", "id", "det", "log2D", "y"])


def design(L, with_dose):
    return np.column_stack([(L.version == "22.04").astype(float)] + [(L.det == d).astype(float) for d in DETECTORS[1:]] +
                           ([L.log2D.values] if with_dose else []))


def betas(L):
    return logit(design(L, False), L.y.values).coef_[0][0], logit(design(L, True), L.y.values).coef_[0][0]


def analyse(A, thr="orc", boot=True):
    A = A.copy()
    for vn in POOL:
        Y = ymat(vn, thr); m = A.version == vn
        for det in DETECTORS: A.loc[m, det] = Y.loc[A.loc[m, "id"].values, det].values
    A["p"] = A[DETECTORS].where(A[DETECTORS] >= 0).mean(1)
    Am = A[np.isfinite(A.R)].copy(); L = long(Am)
    b0, b1 = betas(L); r = dict(b0=b0, b1=b1, n={vn: int((Am.version == vn).sum()) for vn in POOL},
                               n_excluded={vn: int(((A.version == vn) & ~np.isfinite(A.R)).sum()) for vn in POOL})
    if boot:
        rng = np.random.default_rng(SEEDCC)
        keys = {vn: Am[Am.version == vn].id.values for vn in POOL}; grp = {k: g for k, g in L.groupby(["version", "id"])}
        bs = []
        for _ in range(NB):
            Lb = pd.concat([grp[(vn, int(i))] for vn in POOL for i in rng.choice(keys[vn], len(keys[vn]), replace=True)], ignore_index=True)
            if Lb.y.nunique() < 2: continue
            bs.append(betas(Lb))
        bs = np.array(bs)
        ci0 = np.quantile(bs[:, 0], [0.05, 0.95]); ci1 = np.quantile(bs[:, 1], [0.05, 0.95])
        has0 = bool(ci1[0] <= 0 <= ci1[1])
        lab = "KHE MẤT" if (has0 and abs(b1) <= 0.4 * abs(b0)) else ("KHE CÒN" if (not has0 and abs(b1) >= 0.7 * abs(b0)) else "KHÔNG RÕ")
        r.update(ci0=ci0.tolist(), ci1=ci1.tolist(), ratio_b1_b0=abs(b1) / abs(b0), n_boot=len(bs), label=lab)
    return r, Am


t0 = time.time(); res = {"prereg_sha256": (CC4 / "PREREG_HASH.txt").read_text().split()[0], "common_tags": len(COM)}
# self-check: own tolerance, all tags, c per release -> reproduces CC-1
Aown, _ = dose(kind="C", tol="own", restrict=False, pooled_c=False)
r_own, _ = analyse(Aown, boot=False)
g1 = json.load(open(CC / "cc1_gates.json", encoding="utf-8"))["G-D2"]
res["selfcheck_own"] = dict(b0=r_own["b0"], b1=r_own["b1"], cc1_b0=g1["beta_release_m0"], cc1_b1=g1["beta_release_m1"],
                            ok=bool(abs(r_own["b0"] - g1["beta_release_m0"]) <= 1e-6 and abs(r_own["b1"] - g1["beta_release_m1"]) <= 1e-6))
print("selfcheck", res["selfcheck_own"], f"{time.time() - t0:.0f}s", flush=True)

cells = {"main": dict(kind="C", tol="max", thr="orc"), "s1_min": dict(kind="C", tol="min", thr="orc"),
         "s2_pooled": dict(kind="C", tol="pooled", thr="orc"), "s3_tagsetA": dict(kind="A", tol="max", thr="orc"),
         "s4_T_pt": dict(kind="C", tol="max", thr="pt")}
out = {}; AM = {}
for name, kw in cells.items():
    A, P = dose(kind=kw["kind"], tol=kw["tol"])
    pp = {vn: float((P[P.version == vn].D > 1).mean()) for vn in POOL}; pp["pooled"] = float((P.D > 1).mean())
    r, Am = analyse(A, thr=kw["thr"]); r["pseudo_pos"] = pp; r["c"] = float(P.c.iloc[0])
    out[name] = r; AM[name] = Am; Am.to_csv(OUT / f"cc4_attacks_{name}.csv", index=False)
    if name == "main": P.to_csv(OUT / "cc4_pseudo_main.csv", index=False)
    print(name, {k: v for k, v in r.items() if k in ("b0", "b1", "ci1", "label", "n", "pseudo_pos")}, f"{time.time() - t0:.0f}s", flush=True)
res["cells"] = out
m = out["main"]
res["G-C0"] = dict(per_version={vn: dict(n=m["n"][vn], pseudo_pos=m["pseudo_pos"][vn]) for vn in POOL},
                   verdict="ĐẠT" if all(m["n"][vn] >= 30 and 0.02 <= m["pseudo_pos"][vn] <= 0.10 for vn in POOL) else "N/A")
opp = {"KHE MẤT": "KHE CÒN", "KHE CÒN": "KHE MẤT"}
art = [c for c in cells if c != "main" and m["label"] in opp and out[c]["label"] == opp[m["label"]]]
res["G-C1"] = dict(label=m["label"], artefact_cells=art, verdict="TẠO TÁC" if art else m["label"])

# G-C2 + LoD50
Am = AM["main"]; fits = {}; rows = []
for vn in POOL:
    x = Am[Am.version == vn]
    for det in DETECTORS:
        z = x[x[det] >= 0]
        fits[(vn, det)] = logit(z[["log2D"]].values, z[det].values.astype(int)) if z[det].nunique() >= 2 else None
c2 = {}
for src, dst in (("21.03", "22.04"), ("22.04", "21.03")):
    xs, xd = Am[Am.version == src], Am[Am.version == dst]; e, en = [], []
    for det in DETECTORS:
        obs = float(xd[det].mean()); naive = float(xs[det].mean()); f = fits[(src, det)]
        pred = float(f.predict_proba(xd[["log2D"]].values)[:, 1].mean()) if f is not None else naive
        e.append(abs(pred - obs)); en.append(abs(naive - obs))
        rows.append(dict(src=src, dst=dst, detector=det, observed=obs, predicted=pred, naive=naive))
    c2[f"{src}->{dst}"] = dict(mae=float(np.mean(e)), mae_naive=float(np.mean(en)))
res["G-C2"] = dict(directions=c2, verdict="ĐẠT" if all(v["mae"] <= 0.15 and v["mae"] <= 0.5 * v["mae_naive"] for v in c2.values()) else "TRƯỢT")
pd.DataFrame(rows).to_csv(OUT / "cc4_transfer.csv", index=False)
lod = []
for vn in POOL:
    for det in DETECTORS:
        f = fits[(vn, det)]; b0_, b1_ = (f.intercept_[0], f.coef_[0][0]) if f is not None else (np.nan, np.nan)
        lod.append(dict(version=vn, detector=det, b0=b0_, b1=b1_, log2_LoD50=(-b0_ / b1_) if b1_ > 0 else np.nan,
                        detect_rate=float(Am[Am.version == vn][det].mean())))
pd.DataFrame(lod).to_csv(OUT / "cc4_lod50.csv", index=False)

# accompanying descriptives
desc = {}
for vn in POOL:
    x = Am[Am.version == vn].log2D
    desc[vn] = dict(median=float(x.median()), q1=float(x.quantile(.25)), q3=float(x.quantile(.75)), frac_D_lt1=float((x < 0).mean()), n=len(x))
res["desc_log2D"] = desc
tr = pd.DataFrame({"tol_2103": TOLV["21.03"][COM], "tol_2204": TOLV["22.04"][COM]}); tr["ratio_2204_2103"] = tr.tol_2204 / tr.tol_2103
tr.to_csv(OUT / "cc4_tol_ratio.csv")
res["tol_ratio"] = dict(median=float(tr.ratio_2204_2103.median()), n_gt2=int((tr.ratio_2204_2103 > 2).sum()), n_lt05=int((tr.ratio_2204_2103 < 0.5).sum()))
NOM = lam_star(6) / 3600; tp = []
for vn in POOL:
    torc, _ = thresholds(vn)
    for det in DETECTORS:
        sva, _ = load_scores(VN2VER[vn], det); T = torc[det]
        tp.append(dict(version=vn, detector=det, T_orc_E2=T, val_quantile=float(np.mean(sva <= T)) if np.isfinite(T) else np.nan,
                       val_far_ratio=float(np.mean(sva > T) / NOM) if np.isfinite(T) else np.nan))
TPOS = pd.DataFrame(tp); TPOS.to_csv(OUT / "cc4_thr_position.csv", index=False)
res["thr_position_median"] = TPOS.groupby("version")[["val_quantile", "val_far_ratio"]].median().to_dict()

g1v, g2v = res["G-C1"]["verdict"], res["G-C2"]["verdict"]
if res["G-C0"]["verdict"] == "N/A" or g1v in ("KHÔNG RÕ", "TẠO TÁC"): oc = "Trình anh phương án tạm dừng N03; 23.05 giữ niêm phong"
elif g1v == "KHE MẤT": oc = "Bài M1, PLAN v1 + PREREG 23.05; cửa Q1 mở lại" if g2v == "ĐẠT" else "Bài M1 hẹp, Q2 mặc định"
else: oc = "Khe ở detector hoặc dữ liệu normal: bài mô tả Q2 hoặc tạm dừng (anh quyết)"
res["outcome"] = oc; res["seconds"] = round(time.time() - t0)
json.dump(res, open(OUT / "cc4_gates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: res[k] for k in ("G-C0", "G-C1", "G-C2", "outcome", "desc_log2D", "tol_ratio", "thr_position_median")}, indent=1, ensure_ascii=False, default=float))
