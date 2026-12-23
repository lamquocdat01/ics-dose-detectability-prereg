"""B3: thresholds, episodes, per-block budget violations (per PREREG_S0_N03.md, hash 433d0d44...).
Usage: python b3_compute.py [outdir_suffix]   (B4 calls it again with a suffix for matching)
Writes: s0/thresholds.csv, s0/violations.csv, _data/N03/blockN_main.parquet, s0/detect_rate.csv, s0/robust_2103_gap60.csv"""
import sys, time
import numpy as np, pandas as pd
from scipy.stats import beta
from n03_common import *
from lam import lam_star

ALPHA, DELTA = 0.1, 0.1
BS = (1, 3, 6, 12)
GS = (30, 60, 120)
LS = (3600, 7200)
QGRID = 1 - np.logspace(-2, -5, 200)          # ascending: 0.99 ... 0.99999
N_MIN = 22


def qtl(x, q):
    return float(np.quantile(x, q, method="inverted_cdf"))


def cp_upper1(k, n, conf=1 - DELTA):
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def cp2(k, n, level=0.9):
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def episodes(s, t, seg, thr, g):
    """Return (start_idx, end_idx) of episodes: runs of s > thr, merged if in the same segment and t[next start] - t[previous end] <= g."""
    idx = np.flatnonzero(s > thr)
    if idx.size == 0:
        return idx, idx
    brk = np.r_[True, (np.diff(idx) != 1) | (seg[idx[1:]] != seg[idx[:-1]])]
    rs = idx[brk]; re_ = idx[np.r_[brk[1:], True]]
    if rs.size > 1:
        newep = np.r_[True, (seg[rs[1:]] != seg[re_[:-1]]) | ((t[rs[1:]] - t[re_[:-1]]) > g)]
    else:
        newep = np.array([True])
    es = rs[newep]; ee = re_[np.r_[newep[1:], True]]
    return es, ee


def block_counts(es, blk):
    """N per block = number of episodes whose first sample lies in [i0, i1]."""
    return np.searchsorted(es, blk.i1.values, side="right") - np.searchsorted(es, blk.i0.values, side="left")


def mask_of(blk, n):
    m = np.zeros(n, bool)
    for a, e in zip(blk.i0.values, blk.i1.values):
        m[a:e + 1] = True
    return m


def run_one(ver, det, sva, ste, B_all, out_thr, out_vio, out_blockN, out_det, gap60=None):
    VN = VERSIONS[ver]["VN"]
    D = {"val": dict(s=sva, m=pd.read_parquet(DATA / f"{ver}_val_meta.parquet")),
         "test": dict(s=ste, m=pd.read_parquet(DATA / f"{ver}_test_meta.parquet"))}
    for p in D.values():
        p["t"] = p["m"].t.values; p["seg"] = segments(p["m"])
    for L in LS:
        Lh = L // 3600
        Bv = B_all[(B_all.ver == ver) & (B_all.L_h == Lh)]
        sets = {"V-cal": Bv[Bv.set == "V-cal"].sort_values("t0"), "E1": Bv[Bv.set == "E1"].sort_values("t0"),
                "E2": Bv[Bv.set == "E2"].sort_values("t0")}
        sets["E2"] = sets["E2"][sets["E2"].clean]
        part_of = {"V-cal": "val", "E1": "val", "E2": "test"}
        xcal = sva[mask_of(sets["V-cal"], len(sva))]
        ncal = len(sets["V-cal"])
        grid = np.array([qtl(xcal, q) for q in QGRID])
        T999 = qtl(xcal, 0.999)
        # episode cache theo (part, thr, g)
        cache = {}
        def N_of(setname, thr, g):
            part = part_of[setname]; key = (part, thr, g)
            if key not in cache:
                P = D[part]; cache[key] = episodes(P["s"], P["t"], P["seg"], thr, g)
            return block_counts(cache[key][0], sets[setname])
        for B in BS:
            BL = B * Lh
            lam = lam_star(BL, ALPHA)
            Tpt = qtl(xcal, 1 - lam / L); Tnaive = qtl(xcal, 1 - BL / L)
            Torc = {}
            for st in ("E1", "E2"):
                xs = D[part_of[st]]["s"][mask_of(sets[st], len(D[part_of[st]]["s"]))]
                Torc[st] = qtl(xs, 1 - lam / L) if len(xs) else np.nan
            for g in GS:
                # T_blk: fixed-sequence from high to low
                Tblk, status, nk = np.nan, "uncalibrable", None
                if ncal >= 1:
                    for j in range(len(QGRID) - 1, -1, -1):
                        k = int((N_of("V-cal", grid[j], g) > BL).sum())
                        if cp_upper1(k, ncal) <= ALPHA:
                            Tblk, status, nk = grid[j], "ok", k
                        else:
                            break
                if status != "ok" and ncal < N_MIN:
                    status = "uncalibrable_n"
                Temp = np.nan
                for j in range(len(QGRID)):
                    Nc = N_of("V-cal", grid[j], g)
                    if len(Nc) and qtl(Nc, 1 - ALPHA) <= BL:
                        Temp = grid[j]; break
                out_thr.append(dict(version=VN, detector=det, B=B, g=g, L_h=Lh, lam_star=lam, n_vcal=ncal,
                                    T_pt=Tpt, T_naive=Tnaive, T_999=T999, T_blk=Tblk, T_blk_status=status,
                                    T_emp=Temp, T_orc_E1=Torc["E1"], T_orc_E2=Torc["E2"]))
                thrs = {"T_pt": (Tpt, lam / L), "T_naive": (Tnaive, BL / L), "T_999": (T999, 0.001),
                        "T_blk": (Tblk, np.nan), "T_emp": (Temp, np.nan)}
                for st in ("E1", "E2"):
                    P = D[part_of[st]]; msk = mask_of(sets[st], len(P["s"])); xs = P["s"][msk]
                    for tn, (thr, nom) in list(thrs.items()) + [("T_orc", (Torc[st], lam / L))]:
                        n = len(sets[st])
                        if not np.isfinite(thr) or n == 0:
                            out_vio.append(dict(version=VN, detector=det, set=st, threshold=tn, B=B, g=g, L_h=Lh, n_blocks=n,
                                                n_viol=np.nan, v=np.nan, ci_lo=np.nan, ci_hi=np.nan, far_real=np.nan,
                                                far_nominal=nom, N_median=np.nan, N_p90=np.nan, thr=thr))
                            continue
                        N = N_of(st, thr, g); k = int((N > BL).sum()); lo, hi = cp2(k, n)
                        out_vio.append(dict(version=VN, detector=det, set=st, threshold=tn, B=B, g=g, L_h=Lh, n_blocks=n,
                                            n_viol=k, v=k / n, ci_lo=lo, ci_hi=hi, far_real=float((xs > thr).mean()),
                                            far_nominal=nom, N_median=float(np.median(N)), N_p90=qtl(N, 0.9), thr=thr))
                        if B == 6 and g == 60 and tn in ("T_pt", "T_blk", "T_orc", "T_naive", "T_emp"):
                            b = sets[st]
                            out_blockN.append(pd.DataFrame(dict(version=VN, detector=det, set=st, threshold=tn, L_h=Lh,
                                                                seg=b.seg.values, t0=b.t0.values, N=N)))
                # detection rate per attack segment (descriptive): main cell
                if B == 6 and g == 60 and L == 3600:
                    P = D["test"]; lab = P["m"].lab.values.astype(bool)
                    brk = np.r_[True, (np.diff(np.flatnonzero(lab)) != 1)]
                    li = np.flatnonzero(lab); a_s = li[brk]; a_e = li[np.r_[brk[1:], True]]
                    for tn, thr in (("T_pt", Tpt), ("T_blk", Tblk)):
                        if not np.isfinite(thr):
                            out_det.append(dict(version=VN, detector=det, threshold=tn, n_attacks=len(a_s), n_detected=np.nan)); continue
                        es, ee = cache.get(("test", thr, g)) or episodes(P["s"], P["t"], P["seg"], thr, g)
                        # overlap: there exists an episode with es <= a_e and ee >= a_s
                        j = np.searchsorted(es, a_e, side="right") - 1
                        hit = (j >= 0) & (ee[np.maximum(j, 0)] >= a_s)
                        # an episode starting earlier may end later; also check every episode with es in [a_s, a_e] (already included in j)
                        out_det.append(dict(version=VN, detector=det, threshold=tn, n_attacks=len(a_s), n_detected=int(hit.sum()),
                                            rate=float(hit.mean())))
                # 21.03: E2 with a 60-minute clean gap (robustness, item (a) of the handover)
                if gap60 is not None and ver == "hai2103" and B == 6 and g == 60 and L == 3600:
                    b60 = gap60
                    for tn, thr in (("T_pt", Tpt), ("T_blk", Tblk), ("T_orc", Torc["E2"])):
                        if not np.isfinite(thr):
                            continue
                        P = D["test"]; es, _ = cache.get(("test", thr, g)) or episodes(P["s"], P["t"], P["seg"], thr, g)
                        N = block_counts(es, b60); k = int((N > BL).sum()); lo, hi = cp2(k, len(b60))
                        gap60_out.append(dict(version=VN, detector=det, threshold=tn, gap_min=60, n_blocks=len(b60), n_viol=k,
                                              v=k / len(b60), ci_lo=lo, ci_hi=hi))


if __name__ == "__main__":
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    outdir = S0 if not suffix else DATA / f"rerun_{suffix}"
    outdir.mkdir(parents=True, exist_ok=True)
    B_all = pd.read_parquet(DATA / "blocks.parquet")
    # 21.03 test blocks with a 60-minute clean gap
    m2103 = pd.read_parquet(DATA / "hai2103_test_meta.parquet")
    import n03_common as C
    C.CLEAN_GAP_S = 3600
    b60 = make_blocks(m2103, np.load(DATA / "hai2103_attack_times.npy"), 3600, "test", "hai2103")
    C.CLEAN_GAP_S = 1800
    b60 = b60[b60.clean].sort_values("t0")
    thr, vio, bN, dr, gap60_out = [], [], [], [], []
    t0 = time.time()
    for ver in VERSIONS:
        for det in DETECTORS:
            sva, ste = load_scores(ver, det)
            run_one(ver, det, sva, ste, B_all, thr, vio, bN, dr, gap60=b60)
            print(ver, det, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(thr).to_csv(outdir / "thresholds.csv", index=False)
    pd.DataFrame(vio).to_csv(outdir / "violations.csv", index=False)
    pd.concat(bN).to_parquet((DATA if not suffix else outdir) / "blockN_main.parquet")
    pd.DataFrame(dr).to_csv(outdir / "detect_rate.csv", index=False)
    pd.DataFrame(gap60_out).to_csv(outdir / "robust_2103_gap60.csv", index=False)
    print("done", f"{time.time() - t0:.0f}s")
