"""CC-2: common burst hours and command events (cc/PREREG_CC_N03.md section B, C12-C19). Writes cc/cc2_*.csv, cc/cc2_gates.json.
Usage: python cc_2_burst.py [outdir]"""
import sys, json, math
from scipy.stats import poisson
from cc_lib import *
from lam import lam_star

NULL = 5000
TAUS = (600, 300, 1200)
LAM6 = lam_star(6); NOM = LAM6 / 3600
# command tag names per documentation -> possible column names per release
CMD = {"P1_B2004": ["P1_B2004"], "P1_B2016": ["P1_B2016"], "P1_B3004": ["P1_B3004"], "P1_B3005": ["P1_B3005"],
       "P1_B4002": ["P1_B4002"], "P1_B400B": ["P1_B400B"], "P1_B4022": ["P1_B4022"], "P1_PP04SP": ["P1_PP04SP"],
       "P2_AutoSD": ["P2_AutoSD", "P2_ASD", "P2_SD01"], "P2_ManualSD": ["P2_ManualSD", "P2_MSD"],
       "P3_LH01": ["P3_LH01", "P3_LH"], "P3_LL01": ["P3_LL01", "P3_LL"], "P4_HT_PS": ["P4_HT_PS"], "P4_ST_PS": ["P4_ST_PS"],
       "P2_AutoGO": ["P2_AutoGO", "P2_Auto"], "P2_ManualGO": ["P2_ManualGO"], "P2_Emerg": ["P2_Emerg", "P2_Emgy"],
       "P2_TripEx": ["P2_TripEx"], "P2_OnOff": ["P2_OnOff", "P2_On"], "P2_MASW": ["P2_MASW"], "P1_STSP": ["P1_STSP"]}
BOOL = {"P2_AutoGO", "P2_ManualGO", "P2_Emerg", "P2_TripEx", "P2_OnOff", "P2_MASW", "P1_STSP"}


def step_of(x):
    u = np.unique(x[np.isfinite(x)]); d = np.diff(u); d = d[d > 0]
    return float(d.min()) if len(d) else 1.0


def cmd_data(ver):
    """command tag values in the val / test order of meta (val = last 20 % of concatenated train)."""
    V = VERSIONS[ver]
    tr = [pd.read_parquet(PQ / f"{ver}_{n}.parquet") for n in V["train"]]
    te = [pd.read_parquet(PQ / f"{ver}_{n}.parquet") for n in V["test"]]
    cols = {}
    for k, names in CMD.items():
        for nm in names:
            if nm in te[0].columns: cols[k] = nm; break
    TR = pd.concat([d[list(cols.values())] for d in tr], ignore_index=True)
    TE = pd.concat([d[list(cols.values())] for d in te], ignore_index=True)
    ncut = int(0.8 * len(TR))
    info = {}
    for k, nm in cols.items():
        x = TR[nm].values.astype(float)
        isb = (k in BOOL) or (len(np.unique(x)) <= 2)
        info[k] = dict(col=nm, step=step_of(x), boolean=isb)
    return TR.iloc[ncut:].reset_index(drop=True), TE, info


def events(X, info, seg):
    """event times (indices): change > step (Boolean: any change) and held >= 5 s; within the same segment."""
    n = len(X); ev = np.zeros(n, bool); per_tag = {}
    for k, inf in info.items():
        x = X[inf["col"]].values.astype(float); st = inf["step"]
        d = np.abs(np.diff(x))
        ch = (d > 0) if inf["boolean"] else (d > st * (1 + 1e-9))
        ch = np.r_[False, ch] & np.r_[False, seg[1:] == seg[:-1]]
        hold = np.ones(n, bool)
        for kk in range(1, 5):
            dd = np.full(n, np.inf); dd[:-kk] = np.abs(x[kk:] - x[:-kk])
            same = np.r_[seg[kk:] == seg[:-kk], np.zeros(kk, bool)]
            hold &= ((dd == 0) if inf["boolean"] else (dd <= st * (1 + 1e-9))) & same
        e = ch & hold; per_tag[k] = int(e.sum()); ev |= e
    return np.flatnonzero(ev), per_tag


def seg_bounds(seg):
    b = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]]); e = np.r_[b[1:], len(seg)]
    return b, e


def window_mask(ev, tau, seg_id, sb, se, n):
    """mask [i, i + tau] clipped at the end of the segment."""
    if ev.size == 0: return np.zeros(n, bool)
    end = np.minimum(ev + tau + 1, se[seg_id[ev]])
    d = np.zeros(n + 1, np.int32); np.add.at(d, ev, 1); np.add.at(d, end, -1)
    return np.cumsum(d[:-1]) > 0


def shift_events(ev, seg_id, sb, se, rng):
    if ev.size == 0: return ev
    sid = seg_id[ev]; L = (se - sb)[sid]; off = rng.integers(0, se - sb)[sid]
    return np.sort(sb[sid] + (ev - sb[sid] + off) % L)


def phi_S(H):
    use = [i for i in range(H.shape[0]) if 0 < H[i].sum() < H.shape[1]]
    if len(use) < 8: return np.nan, use
    C = np.corrcoef(H[use].astype(float)); iu = np.triu_indices(len(use), 1)
    return float(C[iu].mean()), use


def q_share(H):
    cnt = H.sum(0); k = int(np.ceil(H.shape[1] / 4)); tot = cnt.sum()
    return float(np.sort(cnt)[::-1][:k].sum() / tot) if tot > 0 else np.nan


def poibin_sf(p, k):
    """P(sum Bernoulli(p_d) >= k)."""
    f = np.zeros(len(p) + 1); f[0] = 1.0
    for q in p:
        f[1:] = f[1:] * (1 - q) + f[:-1] * q; f[0] *= (1 - q)
    return float(f[k:].sum())


def run(outdir, score_fn=load_scores, dets=DETECTORS, versions=("21.03", "22.04", "20.07"), write=True, nnull=NULL, thr_fn=None,
        passes=(1, 2)):
    """pass 1 = (a) S, Q (G-R0); pass 2 = (b)-(d). Pass 2 is run only if G-R0 passes."""
    rng = np.random.default_rng(SEEDCC)
    thr_fn = thr_fn or (lambda vn: thresholds(vn)[1])
    B_all = pd.read_parquet(DATA / "blocks.parquet")
    enr_rows, sq_rows, vote_rows, ev_rows = [], [], [], []
    for vn in versions:
        ver = VN2VER[vn]; tpt = thr_fn(vn)
        Bv = B_all[(B_all.ver == ver) & (B_all.L_h == 1)]
        sets = {"val": ("val", Bv[Bv.set.isin(["V-cal", "E1"])].sort_values("t0")), "E1": ("val", Bv[Bv.set == "E1"].sort_values("t0")),
                "E2": ("test", Bv[(Bv.set == "E2") & Bv.clean].sort_values("t0"))}
        XV, XT, info = cmd_data(ver)
        parts = {}
        for part, X in (("val", XV), ("test", XT)):
            m = pd.read_parquet(DATA / f"{ver}_{part}_meta.parquet"); seg = segments(m); sb, se = seg_bounds(seg)
            ev, pt = events(X, info, seg)
            parts[part] = dict(seg=seg, sb=sb, se=se, ev=ev, n=len(m))
            ev_rows.append(dict(version=vn, part=part, n_events=len(ev), hours=len(m) / 3600, **{f"n_{k}": v for k, v in pt.items()}))
        scores = {d: score_fn(ver, d) for d in dets}
        for st, (part, blk) in sets.items():
            P = parts[part]; n = P["n"]; cm = mask_of(blk, n); cidx = np.flatnonzero(cm)
            EX = np.stack([(scores[d][0] if part == "val" else scores[d][1])[cidx] > tpt[d] for d in dets], 1)
            nb10 = len(cidx) // 600
            frac = EX[:nb10 * 600].reshape(nb10, 600, len(dets)).mean(1)
            H = (frac / NOM > 2).T
            bfile = blk.file.values.repeat(6)
            S, use = phi_S(H); Q = q_share(H)
            if 1 not in passes: S = np.nan
            if np.isfinite(S):
                groups = [np.flatnonzero(bfile == f) for f in pd.unique(bfile)]
                Sn, Qn = [], []
                for _ in range(nnull):
                    Hs = H.copy()
                    for g in groups:
                        for i in range(H.shape[0]):
                            Hs[i, g] = np.roll(H[i, g], rng.integers(0, len(g)))
                    s_, _ = phi_S(Hs); Sn.append(s_); Qn.append(q_share(Hs))
                Sn = np.array(Sn); pS = float((1 + (Sn >= S - 1e-12).sum()) / (1 + len(Sn)))
                sq_rows.append(dict(version=vn, set=st, n_blocks10=nb10, n_usable=len(use), S=S, p=pS, S_null=float(np.nanmean(Sn)),
                                    Q=Q, Q_null=float(np.nanmean(Qn)), n_blocks_ge7=int((H.sum(0) >= 7).sum())))
            else:
                sq_rows.append(dict(version=vn, set=st, n_blocks10=nb10, n_usable=len(use), S=np.nan, p=np.nan, Q=Q))
            if 2 not in passes: continue
            # (d) voting
            cnt = EX.sum(1); pm = EX.mean(0)
            for k in (2, 3, 7):
                obs = float((cnt >= k).mean()); pred = poibin_sf(pm, k)
                vote_rows.append(dict(version=vn, set=st, k=k, far_obs=obs, far_indep=pred,
                                      ratio=(obs / pred) if pred > 0 else (np.inf if obs > 0 else np.nan)))
            # (b), (c)
            seg_id = P["seg"]; fa_idx, fa_det = np.nonzero(EX)
            for tau in TAUS:
                W = window_mask(P["ev"], tau, seg_id, P["sb"], P["se"], n)[cidx]
                fT = float(W.mean()); nfa = EX.sum(0)
                fFA = np.bincount(fa_det, weights=W[fa_idx], minlength=len(dets)) / np.maximum(nfa, 1)
                enr = np.where(nfa > 0, fFA / fT if fT > 0 else np.nan, np.nan)
                ge = np.zeros(len(dets))
                for _ in range(nnull):
                    ws = window_mask(shift_events(P["ev"], seg_id, P["sb"], P["se"], rng), tau, seg_id, P["sb"], P["se"], n)[cidx]
                    ft = ws.mean()
                    fs = np.bincount(fa_det, weights=ws[fa_idx], minlength=len(dets)) / np.maximum(nfa, 1)
                    en = fs / ft if ft > 0 else np.full(len(dets), np.nan)
                    ge += (en >= enr - 1e-12)
                pv = (1 + ge) / (1 + nnull)
                out_rate = (EX & ~W[:, None]).sum(0) / max((~W).sum(), 1) / NOM
                unc = EX.mean(0) / NOM
                for j, d in enumerate(dets):
                    enr_rows.append(dict(version=vn, set=st, tau=tau, detector=d, n_fa=int(nfa[j]), f_T=fT, f_FA=float(fFA[j]),
                                         enrichment=float(enr[j]), p=float(pv[j]) if nfa[j] > 0 else np.nan,
                                         ratio_stable=float(out_rate[j]), ratio_uncond=float(unc[j])))
        print(vn, "done", flush=True)
    E = pd.DataFrame(enr_rows); SQ = pd.DataFrame(sq_rows); VT = pd.DataFrame(vote_rows); EV = pd.DataFrame(ev_rows)
    g = gates(E, SQ, VT, len(dets))
    if write:
        E.to_csv(outdir / "cc2_enrichment.csv", index=False); SQ.to_csv(outdir / "cc2_common_mode.csv", index=False)
        VT.to_csv(outdir / "cc2_vote.csv", index=False); EV.to_csv(outdir / "cc2_events.csv", index=False)
        json.dump(g, open(outdir / "cc2_gates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    return E, SQ, VT, EV, g


def gates(E, SQ, VT, nd):
    t8, t11, t6 = math.ceil(8 / 14 * nd), math.ceil(11 / 14 * nd), math.ceil(6 / 14 * nd)
    g = {"prereg_sha256": (CC / "PREREG_HASH.txt").read_text().split()[0]}
    r0 = {vn: dict(S=float(SQ[(SQ.version == vn) & (SQ.set == "E2")].S.iloc[0]), p=float(SQ[(SQ.version == vn) & (SQ.set == "E2")].p.iloc[0]),
                   Q=float(SQ[(SQ.version == vn) & (SQ.set == "E2")].Q.iloc[0])) for vn in SQ.version.unique()}
    for v in r0.values(): v["ok"] = bool(v["S"] >= 0.20 and v["p"] <= 0.05)
    g["G-R0"] = dict(per_version=r0, verdict="ĐẠT" if all(r0[v]["ok"] for v in POOL if v in r0) else "TRƯỢT")
    def r1(tau):
        out = {}
        for vn in E.version.unique():
            for st in ("val", "E2"):
                x = E[(E.version == vn) & (E.set == st) & (E.tau == tau)]
                n = int(((x.enrichment >= 3) & (x.p <= 0.05) & (x.f_FA >= 0.5)).sum())
                out[f"{vn}_{st}"] = dict(n_det=n, ok=bool(n >= t8), median_enrichment=float(x.enrichment.median()),
                                         median_f_FA=float(x.f_FA.median()), f_T=float(x.f_T.iloc[0]))
        ok = all(out[f"{v}_{s}"]["ok"] for v in POOL for s in ("val", "E2") if f"{v}_{s}" in out)
        return out, ok
    m, ok = r1(600); cells = {t: r1(t)[1] for t in (300, 1200)}
    g["G-R1"] = dict(main=m, verdict=("ĐẠT" if ok else "TRƯỢT") + (" + TẠO TÁC" if any(v != ok for v in cells.values()) else ""),
                     ok=ok, sens_ok={str(k): v for k, v in cells.items()})
    r2 = {}
    for vn in E.version.unique():
        x = E[(E.version == vn) & (E.set == "E2") & (E.tau == 600)]; e1 = E[(E.version == vn) & (E.set == "E1") & (E.tau == 600)]
        r2[vn] = dict(n_stable_le2=int((x.ratio_stable <= 2).sum()), n_uncond_gt2=int((x.ratio_uncond > 2).sum()),
                      E1_n_stable_le2=int((e1.ratio_stable <= 2).sum()))
    na = any(r2[v]["E1_n_stable_le2"] < t11 for v in POOL if v in r2)
    ok2 = all(r2[v]["n_stable_le2"] >= t11 for v in POOL if v in r2) and any(r2[v]["n_uncond_gt2"] >= t6 for v in POOL if v in r2)
    g["G-R2"] = dict(per_version=r2, verdict="N/A" if na else ("ĐẠT" if ok2 else "TRƯỢT"), ok=bool(ok2 and not na))
    r3 = {vn: float(VT[(VT.version == vn) & (VT.set == "E2") & (VT.k == 3)].ratio.iloc[0]) for vn in VT.version.unique()}
    ok3 = all(r3[v] >= 10 for v in POOL if v in r3)
    g["G-R3"] = dict(ratio_k3_E2=r3, verdict="ĐẠT" if ok3 else "TRƯỢT", ok=ok3)
    R0, R1, R2, R3 = g["G-R0"]["verdict"] == "ĐẠT", ok, g["G-R2"]["ok"], ok3
    g["CC2"] = "ĐẠT" if (R0 and R1 and R2) else ("MỘT PHẦN" if R0 and (R1 or R3) else "TRƯỢT")
    return g


if __name__ == "__main__":
    od = Path(sys.argv[1]) if len(sys.argv) > 1 else CC
    od.mkdir(parents=True, exist_ok=True)
    E, SQ, VT, EV, g = run(od)
    print(json.dumps(g, indent=1, ensure_ascii=False, default=float))
