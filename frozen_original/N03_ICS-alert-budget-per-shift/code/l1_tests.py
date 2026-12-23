"""L1 (N03) — G0, H1–H6, ô độ nhạy và bảng mô tả theo l1/PREREG_L1_N03.md (mục 3–5). Một bản mới + một bản tham chiếu.
Dùng lại: cc_lib.dose_tables / detect_matrix / perm_p / spearman (CC-1), s0b_lib.vdata / kpi / t_pt / detect_rate / near_attack (S0b),
s0b_s3.sliding_thr (S3), cc_2_burst.poibin_sf (CC-2), fit_score + ratio của cc_3_session.py (nạp nguyên văn bằng AST).
Viết lại có tham số (ghi lệch): dose/analyse của cc4_dose.py (cặp bản bất kỳ thay cho 21.03/22.04), vòng fold của cc_3_session.py,
bảng mô tả của moloi3_desc_tables.py."""
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from l1_lib import *
import s0b_lib as SL
from s0b_s3 import sliding_thr
from cc_2_burst import poibin_sf
warnings.filterwarnings("ignore")

NB = 2000
DELTA_H2 = 1.15
DETS7 = ["range", "zmax", "mahal", "pca", "iforest", "hbos", "ridge"]
_C3 = load_defs(CODE / "cc_3_session.py", ["windows_idx", "fill_head", "win_tensor", "fit_score", "ratio"],
                dict(np=np, LedoitWolf=LedoitWolf, PCA=PCA, IsolationForest=IsolationForest, Ridge=Ridge, SEED_DET=20261203, NOM=NOM6))
fit_score, ratio7 = _C3["fit_score"], _C3["ratio"]
META_COLS = ("version", "kind", "id", "template", "s", "e", "label_len", "window")


class Ctx:
    """Mọi thứ đã dựng của một bản: khối, ngưỡng, điểm lệch thô, meta tấn công, tập detector."""
    def __init__(self, rel, B, T, V, S, TO, meta, match=None):
        self.rel, self.B, self.T, self.V, self.S, self.TO, self.meta, self.match = rel, B, T, V, S, TO, meta, match
        self.VN, self.ver = rel.VN, rel.ver
        self.torc, self.tpt = thr_dicts(T, 6)
        fin = lambda d: np.isfinite(self.torc.get(d, np.nan)) and np.isfinite(self.tpt.get(d, np.nan))
        self.dets = [d for d in available_detectors(rel) if fin(d)]
        b1 = B[B.L_h == 1]
        self.n_clean = {st: int(((b1.set == st) & b1.clean).sum()) for st in ("V-cal", "E1", "E2")}
        self._sc = {}

    def scores(self, ver, det):
        if det not in self._sc: self._sc[det] = self.rel.scores(ver, det)
        return self._sc[det]

    def ymat(self, s, e, which="orc", dets=None):
        dets = dets or self.dets; th = self.torc if which == "orc" else self.tpt
        Y = CL.detect_matrix(self.ver, list(zip(s, e)), {d: th.get(d, np.nan) for d in dets}, dets=dets, score_fn=self.scores)
        return pd.DataFrame(Y, columns=dets)


def logit(X, y):
    return LogisticRegression(C=10.0, solver="lbfgs", max_iter=2000).fit(X, y)


def own_dose(ctx, kind="C", spec=0.95):
    """Liều trên thước riêng của bản: gọi cc_lib.dose_tables với POOL = [bản]."""
    old = CL.POOL; CL.POOL = [ctx.VN]
    try: a, p = CL.dose_tables(ctx.S, ctx.TO, ctx.meta, kind, spec)[ctx.VN]
    finally: CL.POOL = old
    a = a[[((ctx.VN, int(i)) in ctx.meta) for i in a.id]].copy()
    return a, p


# ----------------------------------------------------------------------------------------------------------------- H1 (+ phần G0)
def h1(ctx, out, seed=SEED_L1):
    rng = np.random.default_rng(seed); res = {}; main = None
    for name, (kind, thr, nperm) in {"main": ("C", "orc", 10000), "T_pt": ("C", "pt", 2000), "tagset_A": ("A", "orc", 2000),
                                     "tagset_D": ("D", "orc", 2000)}.items():
        a, p = own_dose(ctx, kind)
        Y = ctx.ymat(a.s.values, a.e.values, thr); Y.index = a.index
        a = pd.concat([a, Y], axis=1); a["p"] = Y.where(Y >= 0).mean(1); a["version"] = ctx.VN
        x = a[np.isfinite(a.R)]
        rho, pv = CL.perm_p(x.p.values, x.log2D.values, rng, nperm) if len(x) >= 3 else (np.nan, np.nan)
        res[name] = dict(n=int(len(x)), n_no_dose=int(len(a) - len(x)), rho=rho, p=pv, n_perm=nperm)
        if name == "main":
            Yp = ctx.ymat(p.s.values, p.e.values, thr)
            a["row_id"] = [ctx.meta[(ctx.VN, int(i))].get("row_id", "") for i in a.id]
            a["codes"] = [ctx.meta[(ctx.VN, int(i))]["codes"] for i in a.id]; a["match"] = [ctx.meta[(ctx.VN, int(i))]["match"] for i in a.id]
            a.to_csv(out / "h1_attacks_main.csv", index=False)
            pp = p.copy(); pp["p"] = Yp.where(Yp >= 0).mean(1).values; pp.to_csv(out / "h1_pseudo_main.csv", index=False)
            q = x.log2D.quantile(0.25) if len(x) else np.nan
            res[name].update(pseudo_detect_rate=float(Yp.where(Yp >= 0).stack().mean()), pseudo_pos_own=float((p.D > 1).mean()),
                             detect_low25=float(x[x.log2D <= q].p.mean()) if len(x) else np.nan, detect_all=float(x.p.mean()) if len(x) else np.nan,
                             c=float(p.c.iloc[0]), n_time_ok=int(sum(ctx.meta[(ctx.VN, int(i))].get("time_ok", False) for i in x.id)))
            main = x
        else:
            a.to_csv(out / f"h1_attacks_{name}.csv", index=False)
    m = res["main"]
    ok = bool(np.isfinite(m["rho"]) and m["rho"] >= 0.50 and m["p"] <= 0.01)
    art = [c for c in ("T_pt", "tagset_A", "tagset_D") if not (res[c]["rho"] >= 0.30)]
    label = "TẠO TÁC" if (ok and art) else ("ĐẠT" if ok else "TRƯỢT")
    # LoD50 trên thước riêng + phần dưới LoD50 của mọi detector (mô tả, như CC-1)
    lod = []
    for det in ctx.dets:
        z = main[main[det] >= 0]
        f = logit(z[["log2D"]].values, z[det].values.astype(int)) if z[det].nunique() >= 2 else None
        b0_, b1_ = (f.intercept_[0], f.coef_[0][0]) if f is not None else (np.nan, np.nan)
        lod.append(dict(version=ctx.VN, detector=det, b0=b0_, b1=b1_, log2_LoD50=(-b0_ / b1_) if b1_ > 0 else np.nan,
                        detect_rate=float(z[det].mean()) if len(z) else np.nan))
    LOD = pd.DataFrame(lod); LOD.to_csv(out / "h1_lod50_own.csv", index=False)
    mn = LOD.log2_LoD50.min()
    below = dict(min_log2_LoD50=float(mn), frac_below_all=float((main.log2D < mn).mean()) if len(main) else np.nan,
                 frac_undetected_by_all=float((main.p == 0).mean()) if len(main) else np.nan)
    return dict(cells=res, artefact_cells=art, label=label, n_detectors=len(ctx.dets), below_LoD50_own=below,
                forecast=dict(point=0.75, interval=[0.55, 0.88], hit=bool(np.isfinite(m["rho"]) and 0.55 <= m["rho"] <= 0.88)))


# ----------------------------------------------------------------------------------------------------------------- H2
def common_tags(cr, cn):
    return sorted(set(cr.TO.tag) & set(cn.TO.tag))


def common_dose(cr, cn, kind="C", tol="max", restrict=True, pooled_c=True, spec=0.95, tol_pooled=None):
    """Bảng tấn công + nhãn giả với R*, D*, log2D* cho cặp (tham chiếu, mới). Như dose() của cc4_dose.py, cặp bản là tham số."""
    POOL = [cr, cn]; TOLV = {c.VN: c.TO.set_index("tag").tol_T for c in POOL}; COM = common_tags(cr, cn)
    both = pd.concat([TOLV[cr.VN][COM], TOLV[cn.VN][COM]], axis=1)
    tabs = {}
    for c in POOL:
        vn = c.VN; S = c.S
        TAGS = [t for t in S.columns if t not in META_COLS and S[t].notna().any()]
        if restrict: TAGS = [t for t in TAGS if t in COM]
        tv = {"own": TOLV[vn], "max": both.max(1), "min": both.min(1), "pooled": tol_pooled}[tol]

        def tagset(seg):
            m = c.meta.get((vn, seg))
            if m is None: return []
            if kind == "A": return [t for t in m["resp"] if t in TAGS]
            return [t for t in TAGS if t.split("_")[0] in m["subs"]]

        def rat(row, tags):
            if not tags: return np.nan
            v = np.array([row[t] for t in tags], float); d = np.array([tv[t] for t in tags], float)
            with np.errstate(invalid="ignore"):
                return np.nanmax(v / d) if np.isfinite(v).any() else np.nan
        A = S[(S.kind == "attack") & (S.window == "lab")]; P = S[(S.kind == "pseudo") & (S.window == "lab")]
        a = pd.DataFrame(dict(id=A.id.astype(int).values, s=A.s.astype(int).values, e=A.e.astype(int).values,
                              R=[rat(r, tagset(int(r.id))) for _, r in A.iterrows()]))
        p = pd.DataFrame(dict(id=P.id.astype(int).values, R=[rat(r, tagset(int(r.template))) for _, r in P.iterrows()]))
        a["version"] = vn; p["version"] = vn
        a = a[[((vn, int(i)) in c.meta) for i in a.id]].copy()
        tabs[vn] = (a, p)
    if pooled_c:
        cc = float(np.nanquantile(np.concatenate([tabs[c.VN][1].R.values for c in POOL]), spec)); cs = {c.VN: cc for c in POOL}
    else:
        cs = {c.VN: float(np.nanquantile(tabs[c.VN][1].R, spec)) for c in POOL}
    for c in POOL:
        for d in tabs[c.VN]:
            d["c"] = cs[c.VN]; d["D"] = d.R / cs[c.VN]; d["log2D"] = np.log2(np.maximum(d.D, 2.0 ** -8))
    return (pd.concat([tabs[c.VN][0] for c in POOL], ignore_index=True), pd.concat([tabs[c.VN][1] for c in POOL], ignore_index=True))


def pair_dets(cr, cn, thr="orc"):
    ok = lambda c, d: d in c.dets and np.isfinite((c.torc if thr == "orc" else c.tpt).get(d, np.nan))
    return [d for d in DETECTORS if ok(cr, d) and ok(cn, d)]


def analyse(A, cr, cn, thr="orc", boot=True, seed=SEED_L1):
    """Mô hình 0: y ~ 1[bản mới] + detector; mô hình 1: thêm log2 D*. b0, b1 = hệ số 1[bản mới]. Bootstrap theo tấn công trong từng bản."""
    dets = pair_dets(cr, cn, thr); A = A.copy(); POOL = [cr.VN, cn.VN]
    for c in (cr, cn):
        m = A.version == c.VN
        Y = c.ymat(A.loc[m, "s"].values, A.loc[m, "e"].values, thr, dets)
        for det in dets: A.loc[m, det] = Y[det].values
    A["p"] = A[dets].where(A[dets] >= 0).mean(1)
    Am = A[np.isfinite(A.R)].copy()
    rows = [(r.version, int(r.id), det, float(r.log2D), int(r[det])) for _, r in Am.iterrows() for det in dets if r[det] >= 0]
    L = pd.DataFrame(rows, columns=["version", "id", "det", "log2D", "y"])

    def design(L, with_dose):
        return np.column_stack([(L.version == cn.VN).astype(float)] + [(L.det == d).astype(float) for d in dets[1:]] +
                               ([L.log2D.values] if with_dose else []))

    def betas(L):
        return logit(design(L, False), L.y.values).coef_[0][0], logit(design(L, True), L.y.values).coef_[0][0]
    b0, b1 = betas(L)
    r = dict(b0=b0, b1=b1, n={vn: int((Am.version == vn).sum()) for vn in POOL},
             n_excluded={vn: int(((A.version == vn) & ~np.isfinite(A.R)).sum()) for vn in POOL}, n_detectors=len(dets), detectors=dets)
    if boot:
        rng = np.random.default_rng(seed)
        keys = {vn: Am[Am.version == vn].id.values for vn in POOL}; grp = {k: g for k, g in L.groupby(["version", "id"])}
        bs = []
        for _ in range(NB):
            Lb = pd.concat([grp[(vn, int(i))] for vn in POOL for i in rng.choice(keys[vn], len(keys[vn]), replace=True)], ignore_index=True)
            if Lb.y.nunique() < 2: continue
            bs.append(betas(Lb))
        bs = np.array(bs)
        ci0 = np.quantile(bs[:, 0], [0.05, 0.95]); ci1 = np.quantile(bs[:, 1], [0.05, 0.95])
        has0 = bool(ci1[0] <= 0 <= ci1[1])
        if -DELTA_H2 < ci1[0] and ci1[1] < DELTA_H2: lab = "ỔN ĐỊNH"
        elif abs(b1) >= DELTA_H2 and not has0: lab = "KHE LỚN"
        else: lab = "KHÔNG RÕ"
        # nhãn kiểu CC-4 (chỉ để đối chiếu tổng duyệt)
        cc4 = "KHE MẤT" if (has0 and abs(b1) <= 0.4 * abs(b0)) else ("KHE CÒN" if (not has0 and abs(b1) >= 0.7 * abs(b0)) else "KHÔNG RÕ")
        r.update(ci0=ci0.tolist(), ci1=ci1.tolist(), n_boot=len(bs), label=lab, label_cc4_style=cc4)
    return r, Am, dets


def h2(cr, cn, out):
    COM = common_tags(cr, cn); res = dict(common_tags=len(COM), ref=cr.VN, new=cn.VN, delta=DELTA_H2)
    tp = pooled_tolerance(cr.rel, cn.rel, COM); tp.to_csv(out / "h2_tol_pooled.csv")
    cells = {"main": dict(kind="C", tol="max", thr="orc"), "s1_min": dict(kind="C", tol="min", thr="orc"),
             "s2_pooled": dict(kind="C", tol="pooled", thr="orc"), "s3_tagsetA": dict(kind="A", tol="max", thr="orc"),
             "s4_T_pt": dict(kind="C", tol="max", thr="pt")}
    o = {}; AM = {}; PM = None; dets_main = None
    for name, kw in cells.items():
        A, P = common_dose(cr, cn, kind=kw["kind"], tol=kw["tol"], tol_pooled=tp)
        r, Am, dets = analyse(A, cr, cn, thr=kw["thr"])
        r["pseudo_pos"] = {vn: float((P[P.version == vn].D > 1).mean()) for vn in (cr.VN, cn.VN)}
        r["pseudo_pos"]["pooled"] = float((P.D > 1).mean()); r["c"] = float(P.c.iloc[0])
        o[name] = r; AM[name] = Am; Am.to_csv(out / f"h2_attacks_{name}.csv", index=False)
        if name == "main": P.to_csv(out / "h2_pseudo_main.csv", index=False); PM = P; dets_main = dets
    res["cells"] = o; m = o["main"]
    opp = {"ỔN ĐỊNH": "KHE LỚN", "KHE LỚN": "ỔN ĐỊNH"}
    art = [c for c in cells if c != "main" and m["label"] in opp and o[c]["label"] == opp[m["label"]]]
    res["artefact_cells"] = art; res["label"] = "TẠO TÁC" if art else m["label"]
    # LoD50 trên thước chung theo detector, ΔLoD50 = mới - tham chiếu; chuyển đường cong (mô tả)
    Am = AM["main"]; fits = {}; lod = []; rows = []
    for c in (cr, cn):
        x = Am[Am.version == c.VN]
        for det in dets_main:
            z = x[x[det] >= 0]
            f = logit(z[["log2D"]].values, z[det].values.astype(int)) if z[det].nunique() >= 2 else None
            fits[(c.VN, det)] = f
            b0_, b1_ = (f.intercept_[0], f.coef_[0][0]) if f is not None else (np.nan, np.nan)
            lod.append(dict(version=c.VN, detector=det, b0=b0_, b1=b1_, log2_LoD50=(-b0_ / b1_) if b1_ > 0 else np.nan,
                            detect_rate=float(z[det].mean()) if len(z) else np.nan))
    LOD = pd.DataFrame(lod); LOD.to_csv(out / "h2_lod50_common.csv", index=False)
    W = LOD.pivot(index="detector", columns="version", values="log2_LoD50").reindex(dets_main)
    W["delta_new_minus_ref"] = W[cn.VN] - W[cr.VN]; W.to_csv(out / "h2_lod50_delta.csv")
    both = W.dropna(subset=[cr.VN, cn.VN])
    res["lod50"] = dict(n_both=int(len(both)), n_abs_delta_le_1p75=int((both.delta_new_minus_ref.abs() <= 1.75).sum()),
                        median_delta=float(both.delta_new_minus_ref.median()) if len(both) else np.nan,
                        min_delta=float(both.delta_new_minus_ref.min()) if len(both) else np.nan,
                        max_delta=float(both.delta_new_minus_ref.max()) if len(both) else np.nan,
                        match_by_detector=bool(len(both) > 0 and (both.delta_new_minus_ref.abs() <= 1.75).sum() >= int(np.ceil(8 / 12 * len(both)))))
    c2 = {}
    for src, dst in ((cr.VN, cn.VN), (cn.VN, cr.VN)):
        xs, xd = Am[Am.version == src], Am[Am.version == dst]; e, en = [], []
        for det in dets_main:
            obs = float(xd[det].mean()); naive = float(xs[det].mean()); f = fits[(src, det)]
            pred = float(f.predict_proba(xd[["log2D"]].values)[:, 1].mean()) if f is not None else naive
            e.append(abs(pred - obs)); en.append(abs(naive - obs))
            rows.append(dict(src=src, dst=dst, detector=det, observed=obs, predicted=pred, naive=naive))
        c2[f"{src}->{dst}"] = dict(mae=float(np.mean(e)), mae_naive=float(np.mean(en)))
    pd.DataFrame(rows).to_csv(out / "h2_transfer.csv", index=False); res["transfer_desc"] = c2
    # mô tả: phân phối liều chung, phần D* < 1, bản đồ theo dải, phân rã Kitagawa (tham chiếu -> mới)
    desc = {}
    for c in (cr, cn):
        x = Am[Am.version == c.VN].log2D
        desc[c.VN] = dict(median=float(x.median()), q1=float(x.quantile(.25)), q3=float(x.quantile(.75)), frac_D_lt1=float((x < 0).mean()), n=int(len(x)))
    res["desc_log2D"] = desc
    labs = ["<0 (duoi muc nhieu)", "[0,2)", "[2,5)", ">=5"]
    df = Am.copy(); df["band"] = pd.cut(df["log2D"], bins=[-np.inf, 0, 2, 5, np.inf], labels=labs, right=False)
    mp = []
    for (v, b), g in df.groupby(["version", "band"], observed=False):
        n = len(g)
        mp.append(dict(version=v, band_log2Dstar=b, n_attacks=n, share_of_release=n / max((df.version == v).sum(), 1),
                       median_frac_detectors=g["p"].median() if n else np.nan, mean_frac_detectors=g["p"].mean() if n else np.nan,
                       n_detected_by_none=int((g[dets_main].sum(axis=1) == 0).sum()), n_detected_by_ge_half=int((g[dets_main].sum(axis=1) >= len(dets_main) / 2).sum())))
    pd.DataFrame(mp).to_csv(out / "desc_detectability_map.csv", index=False)
    v1, v2 = cr.VN, cn.VN; kr = []
    for d in dets_main:
        w = {v: df[df.version == v]["band"].value_counts(normalize=True).reindex(labs).fillna(0) for v in (v1, v2)}
        r_ = {v: df[df.version == v].groupby("band", observed=False)[d].mean().reindex(labs) for v in (v1, v2)}
        ok = (~r_[v1].isna()) & (~r_[v2].isna())
        if ok.sum() == 0: continue
        w1 = w[v1][ok] / w[v1][ok].sum(); w2 = w[v2][ok] / w[v2][ok].sum(); r1 = r_[v1][ok]; r2 = r_[v2][ok]
        comp = ((w1 - w2) * (r1 + r2) / 2).sum(); rate = ((r1 - r2) * (w1 + w2) / 2).sum()
        kr.append(dict(detector=d, crude_ref=df[df.version == v1][d].mean(), crude_new=df[df.version == v2][d].mean(),
                       crude_gap_ref_minus_new=df[df.version == v1][d].mean() - df[df.version == v2][d].mean(),
                       composition_part=comp, rate_part=rate, share_composition=comp / (comp + rate) if (comp + rate) != 0 else np.nan,
                       n_common_bands=int(ok.sum())))
    K = pd.DataFrame(kr); K.to_csv(out / "desc_kitagawa.csv", index=False)
    if len(K):
        res["kitagawa_median"] = dict(crude_gap=float(K.crude_gap_ref_minus_new.median()), composition_part=float(K.composition_part.median()),
                                      rate_part=float(K.rate_part.median()), share_composition=float(K.share_composition.median()))
    return res


def h2_selfcheck_own(cr, cn):
    """Chế độ 'dung sai riêng, mọi tag, c theo bản' (mục 6 PREREG CC-4): phải tái lập hệ số của CC-1."""
    A, _ = common_dose(cr, cn, kind="C", tol="own", restrict=False, pooled_c=False)
    r, _, _ = analyse(A, cr, cn, boot=False)
    return dict(b0=r["b0"], b1=r["b1"])


# ----------------------------------------------------------------------------------------------------------------- H3
def h3(rel, out, rng, log=print):
    """Giữ lại từng file train; 7 detector rẻ; ngưỡng trên val xáo trộn theo khối 1 h; R_out trên file giữ lại; R_in trong cùng file.
    Thân vòng fold của cc_3_session.py, có tham số (một bản, rng truyền vào)."""
    files, _ = rel.names(); LAB = {"attack", "attack_P1", "attack_P2", "attack_P3", "Attack", "time", "timestamp"}
    dfs = {f: rel.read(f) for f in files}
    TAGS = [c for c in dfs[files[0]].columns if c not in LAB]
    lab = NC.VERSIONS[rel.ver]["label"] if rel.source == "existing" else LABEL_OUT
    nlab = {f: int((d[lab] > 0).sum()) for f, d in dfs.items()}
    Q = 1 - NOM6; rows = []; t0 = time.time()
    if len(files) < 2: return None
    for h in files:
        rest = [f for f in files if f != h]
        Xr = np.concatenate([dfs[f][TAGS].values.astype(np.float64) for f in rest])
        fr = np.concatenate([np.full(len(dfs[f]), i) for i, f in enumerate(rest)])
        Xh = dfs[h][TAGS].values.astype(np.float64); fh = np.zeros(len(Xh), int)
        n = len(Xr)
        blk = np.concatenate([np.arange(len(dfs[f])) // 3600 + 100000 * i for i, f in enumerate(rest)])
        ub = np.unique(blk); cal_b = rng.choice(ub, int(round(0.2 * len(ub))), replace=False)
        half = rng.permutation(cal_b); A_b, B_b = half[: len(half) // 2], half[len(half) // 2:]
        cal_i = np.isin(blk, cal_b); A_i = np.isin(blk, A_b); B_i = np.isin(blk, B_b)
        cal_ii = np.zeros(n, bool); cal_ii[int(0.8 * n):] = True
        for scheme, cal in (("i_shuffled", cal_i), ("ii_temporal", cal_ii)):
            trm = ~cal
            mn, mx = Xr[trm].min(0), Xr[trm].max(0); rw = np.where(mx - mn > 0, mx - mn, 1.0)
            nm = lambda X: ((X - mn) / rw).astype(np.float32)
            Xn = nm(Xr); Xhn = nm(Xh)
            Sc = fit_score(Xn[trm], fr[trm], [(Xn, fr), (Xhn, fh)])
            for det in DETS7:
                sr, sh = Sc[det]
                if scheme == "i_shuffled":
                    thr = qtl(sr[A_i], Q); ra = ratio7(sr[B_i], thr)
                else:
                    thr = qtl(sr[cal], Q); ra = np.nan
                rh = ratio7(sh, thr)
                k = int(0.8 * len(sh)); tin = qtl(sh[:k], Q); rin = ratio7(sh[k:], tin)
                rows.append(dict(version=rel.VN, heldout=h, scheme=scheme, detector=det, thr=thr, ratio_cal_rest=ra, ratio_heldout=rh,
                                 ratio_within_file_ctrl=rin, n_train=int(trm.sum()), n_heldout=len(sh), heldout_label_samples=nlab[h]))
            log(f"[h3] {rel.VN} {h} {scheme} {time.time() - t0:.0f}s")
    R = pd.DataFrame(rows); R.to_csv(out / "h3_session.csv", index=False)
    x = R[R.scheme == "i_shuffled"]; xt = R[R.scheme == "ii_temporal"]
    r_out = float(x.ratio_heldout.median()); r_in = float(x.ratio_within_file_ctrl.median())
    label = "ĐẠT" if (r_out >= 3 and r_in <= 2) else ("TRƯỢT" if r_out < 2 else "KHÔNG RÕ")
    return dict(n_folds=len(files), R_out_median=r_out, R_in_median=r_in, R_cal_rest_median=float(x.ratio_cal_rest.median()),
                R_out_temporal_median=float(xt.ratio_heldout.median()), temporal_lower_than_shuffled=bool(xt.ratio_heldout.median() < r_out),
                R_out_median_by_fold=x.groupby("heldout").ratio_heldout.median().to_dict(), label=label,
                forecast=dict(R_out=[3, 15], R_in_max=2, hit=bool(3 <= r_out <= 15 and r_in <= 2)))


# ----------------------------------------------------------------------------------------------------------------- H4, H5, H6
def _vdata(ctx):
    SL._B_ALL = ctx.B
    return SL.vdata(ctx.ver)


def h4(ctx, out):
    v = ctx.V[(ctx.V.set == "E2") & (ctx.V.threshold == "T_pt") & (ctx.V.B == 6) & (ctx.V.g == 60) & (ctx.V.L_h == 1) & ctx.V.detector.isin(ctx.dets)]
    ratio = (v.far_real / v.far_nominal); D = _vdata(ctx); rows = []
    for det in ctx.dets:
        sva, ste = ctx.scores(ctx.ver, det); thr = SL.t_pt(SL.samples(sva, D["sets"]["V-cal"]), 12)
        r = dict(detector=det, T_pt_B12=thr)
        for st, part, s in (("E1", "val", sva), ("E2", "test", ste)):
            P = D[part]; k = SL.kpi(s, P["t"], P["seg"], D["sets"][st], thr, 12)
            r[f"long_s_{st}"] = k["long_s"] if k else np.nan
        rows.append(r)
    K = pd.DataFrame(rows); K["far_ratio_E2_B6"] = [float(ratio[v.detector == d].iloc[0]) if (v.detector == d).any() else np.nan for d in K.detector]
    K.to_csv(out / "h4_far_and_long.csv", index=False)
    med = float(np.nanmedian(K.far_ratio_E2_B6)); n2 = int((K.long_s_E2 >= 1800).sum()); n1 = int((K.long_s_E1 >= 1800).sum())
    n = len(K); need2, max1 = int(np.ceil(4 * n / 14)), int(np.floor(2 * n / 14))          # PREREG mục 12: đổi theo tỉ lệ khi n < 14
    a, b = bool(med >= 2), bool(n2 >= need2 and n1 <= max1)
    return dict(far_ratio_median=med, n_long30_E2=n2, n_long30_E1=n1, n_detectors=n, need_E2=need2, max_E1=max1, part_far=a, part_long=b,
                label="ĐẠT" if (a and b) else "KHÔNG ĐẠT")


def h5(ctx, out, W=24, B=6):
    D = _vdata(ctx); P = D["test"]; E2 = D["sets"]["E2"]; m = mask_of(E2, P["n"]); near = SL.near_attack(P["t"], D["att"]); rows = []
    nom = SL.LAM[B] / 3600
    for det in ctx.dets:
        sva, ste = ctx.scores(ctx.ver, det); st = SL.t_pt(SL.samples(sva, D["sets"]["V-cal"]), B)
        exc = ste > st; dr0, nd0, na = SL.detect_rate(exc, P["t"], P["seg"], P["lab"])
        thr = sliding_thr(ste, W, B, "blind", near, st); ex1 = ste > thr; dr1, nd1, _ = SL.detect_rate(ex1, P["t"], P["seg"], P["lab"])
        rows.append(dict(detector=det, n_attacks=na, detect_static=dr0, detect_blind=dr1, detect_drop_pts=100 * (dr0 - dr1),
                         r_static=float(exc[m].mean() / nom) if m.any() else np.nan, r_blind=float(ex1[m].mean() / nom) if m.any() else np.nan,
                         frac_E2_static=float((thr[m] == st).mean()) if m.any() else np.nan))
    R = pd.DataFrame(rows); R.to_csv(out / "h5_sliding.csv", index=False)
    idx = np.flatnonzero(m); frac_after = float((idx >= W * 3600).mean()) if len(idx) else np.nan
    drop = float(R.detect_drop_pts.median())
    return dict(W=W, B=B, median_drop_pts=drop, frac_E2_after_first_24h_of_stream=frac_after, frac_E2_static_median=float(R.frac_E2_static.median()),
                n_r_blind_le2=int((R.r_blind <= 2).sum()), n_detectors=len(R),
                label="N/A" if not (frac_after >= 0.5) else ("ĐẠT" if drop >= 10 else "KHÔNG ĐẠT"))


def h6(ctx, out, k=3):
    Bv = ctx.B[ctx.B.L_h == 1]
    sets = {"val": ("val", Bv[Bv.set.isin(["V-cal", "E1"])].sort_values("t0")), "E2": ("test", Bv[(Bv.set == "E2") & Bv.clean].sort_values("t0"))}
    rows = []; n = {p: len(pd.read_parquet(DATA / f"{ctx.ver}_{p}_meta.parquet")) for p in ("val", "test")}
    for st, (part, blk) in sets.items():
        cidx = np.flatnonzero(mask_of(blk, n[part]))
        EX = np.stack([(ctx.scores(ctx.ver, d)[0 if part == "val" else 1])[cidx] > ctx.tpt[d] for d in ctx.dets], 1)
        cnt = EX.sum(1); pm = EX.mean(0)
        for kk in (2, 3, 7):
            obs = float((cnt >= kk).mean()); pred = poibin_sf(pm, kk)
            rows.append(dict(set=st, k=kk, n_detectors=len(ctx.dets), far_obs=obs, far_indep=pred,
                             ratio=(obs / pred) if pred > 0 else (np.inf if obs > 0 else np.nan)))
    VT = pd.DataFrame(rows); VT.to_csv(out / "h6_vote.csv", index=False)
    rv = float(VT[(VT.set == "val") & (VT.k == k)].ratio.iloc[0]); re_ = float(VT[(VT.set == "E2") & (VT.k == k)].ratio.iloc[0])
    return dict(k=k, ratio_val=rv, ratio_E2=re_, label="ĐẠT" if (rv >= 10 and re_ <= 5) else "KHÔNG ĐẠT")


# ----------------------------------------------------------------------------------------------------------------- G0 + kết cục
def g0(H1, H2, cn):
    m = H1["cells"]["main"]; new = cn.VN
    c = dict(n_finite_dose_own=m["n"], n_finite_dose_common=(H2["cells"]["main"]["n"][new] if H2 else None),
             pseudo_pos_common_new=(H2["cells"]["main"]["pseudo_pos"][new] if H2 else None), pseudo_detect_rate_T_orc=m["pseudo_detect_rate"],
             common_tags=(H2["common_tags"] if H2 else None), n_detectors=H1["n_detectors"], n_clean_blocks_1h=cn.n_clean)
    c["ok_clean_blocks"] = bool(cn.n_clean["E2"] >= 6 and cn.n_clean["V-cal"] >= 6)
    c["ok_n"] = bool(m["n"] >= 30)
    c["ok_pseudo_pos"] = bool(H2 is not None and 0.02 <= c["pseudo_pos_common_new"] <= 0.10)
    c["ok_pseudo_detect"] = bool(m["pseudo_detect_rate"] <= 0.15)
    c["ok_common_tags"] = bool(H2 is not None and c["common_tags"] >= 60)
    c["ok_detectors"] = bool(H1["n_detectors"] >= 10)
    # PREREG mục 17 (điều khoản v): bốn điều khoá toàn bộ; các điều chỉ thuộc thước chung chỉ khoá H2
    c["verdict"] = "ĐẠT" if all(c[k] for k in ("ok_n", "ok_pseudo_detect", "ok_detectors", "ok_clean_blocks")) else "N/A"
    c["ok_n_common"] = bool(H2 is not None and c["n_finite_dose_common"] >= 30)
    c["ok_h2_detectors"] = bool(H2 is not None and H2["cells"]["main"]["n_detectors"] >= 10)
    c["h2_gate"] = "ĐẠT" if all(c[k] for k in ("ok_common_tags", "ok_pseudo_pos", "ok_n_common", "ok_h2_detectors")) else "N/A"
    return c


def outcome(G0, H1, H2, H3):
    """Bảng kết cục mục 5 của PREREG (đọc thẳng)."""
    if G0["verdict"] != "ĐẠT":
        return dict(row=6, text="G0 = N/A: chỉ báo mô tả; không tuyên bố; trình anh")
    a = H1["label"]; b = H2["label"] if H2 else "N/A"; c = H3["label"] if H3 else "N/A"
    if b == "N/A": b = "KHÔNG RÕ"                                  # điều khoản (v): H2 = N/A xử như KHÔNG RÕ trong bảng kết cục
    if a == "ĐẠT":
        if b in ("ỔN ĐỊNH", "KHE LỚN"):
            return dict(row=1, text="Bài L1 đầy đủ; cửa Q1 mở. Kết luận theo H2: " + ("giới hạn phát hiện là thuộc tính của detector × cấu hình" if b == "ỔN ĐỊNH"
                        else "giới hạn phát hiện không giữ được qua một đợt ghi mới") + ". H3 quyết định phần 'giá trị tới hạn' là kết quả hay là giới hạn")
        if c == "ĐẠT": return dict(row=2, text="Bài L1 hẹp (giao thức + mô tả), bậc Q2; cửa Q1 chỉ còn nếu SWaT cho kết quả rõ")
        return dict(row=3, text="HẠ BẬC: bài mô tả Q2 (lựa chọn nền), kèm phép thử này như phần xác nhận")
    if c == "ĐẠT": return dict(row=4, text="Bỏ nửa 'liều'; chuyển sang L2 (cảnh báo giả giữ nguyên đợt ghi), cần SWaT")
    return dict(row=5, text="Trình anh phương án tạm dừng N03; kết quả âm ghi vào STATUS_NEW60.md")
