"""S0b B3 - S3: cost of recalibration (sliding quantile threshold on the test stream). Writes s3_sliding.csv, s3_gate.json.
Usage: python s0b_s3.py [outdir]"""
import sys, json, math, time
from s0b_lib import *

WS = (6, 24)
STEP = 600
MIN_KEEP = 3600


def sliding_thr(s, W, B, variant, near, static):
    """Effective per-sample threshold (array of n)."""
    n = len(s); w = W * 3600; q = 1 - LAM[B] / 3600
    thr = np.full(n, static, dtype=float)
    cur = static
    keep = np.ones(n, bool)              # for the filtered version: samples that do not trigger alerts
    for u in range(0, n, STEP):
        e = min(u + STEP, n)
        if u >= w:
            win = slice(u - w, u)
            if variant == "blind":
                x = s[win]
            elif variant == "label":
                x = s[win][~near[win]]
            else:
                x = s[win][keep[win]]
            if len(x) >= MIN_KEEP:
                cur = qtl(x, q)
        thr[u:e] = cur
        if variant == "filtered":
            keep[u:e] = ~(s[u:e] > cur)
    return thr


def run(outdir, score_fn=load_scores, dets=DETECTORS, write=True):
    rows = []; t0 = time.time()
    for ver in ("hai2103", "hai2204"):
        D = vdata(ver); P = D["test"]; E2 = D["sets"]["E2"]; m = mask_of(E2, P["n"])
        near = near_attack(P["t"], D["att"])
        for det in dets:
            sva, ste = score_fn(ver, det); xc = samples(sva, D["sets"]["V-cal"])
            for B in BS:
                nom = LAM[B] / 3600; st = t_pt(xc, B)
                exc = ste > st
                dr, nd, na = detect_rate(exc, P["t"], P["seg"], P["lab"])
                base = dict(version=VN[ver], detector=det, B=B, nom=nom, n_attacks=na)
                rows.append({**base, "W": 0, "variant": "static", "r": float(exc[m].mean() / nom), "detect": dr, "n_detected": nd,
                             "frac_samples_static": 1.0})
                for W in WS:
                    for var in ("label", "blind", "filtered"):
                        thr = sliding_thr(ste, W, B, var, near, st); exc = ste > thr
                        dr, nd, _ = detect_rate(exc, P["t"], P["seg"], P["lab"])
                        rows.append({**base, "W": W, "variant": var, "r": float(exc[m].mean() / nom), "detect": dr, "n_detected": nd,
                                     "frac_samples_static": float((thr == st).mean()), "frac_E2_static": float((thr[m] == st).mean())})
            print(ver, det, f"{time.time() - t0:.0f}s", flush=True)
    S = pd.DataFrame(rows)
    st = S[S.variant == "static"][["version", "detector", "B", "r", "detect"]].rename(columns={"r": "r_static", "detect": "detect_static"})
    S = S.merge(st, on=["version", "detector", "B"])
    S["detect_drop_pts"] = 100 * (S.detect_static - S.detect)
    nd = len(dets); t11 = math.ceil(11 / 14 * nd); t8 = math.ceil(8 / 14 * nd)
    gate = dict(prereg_sha256=(S0B / "PREREG_HASH.txt").read_text().split()[0], n_detectors=nd, cells={})
    for B in BS:
        for W in WS:
            for var in ("blind", "label", "filtered"):
                per = {}
                for vn in POOL:
                    x = S[(S.version == vn) & (S.B == B) & (S.W == W) & (S.variant == var)]
                    n2 = int((x.r <= 2).sum()); ngt = int((x.r > 2).sum()); drop = float(x.detect_drop_pts.median())
                    lab = ("CÓ GIÁ" if drop >= 10 else ("MIỄN PHÍ" if drop < 5 else "KHÔNG RÕ")) if n2 >= t11 else \
                          ("KHÔNG SỬA ĐƯỢC" if ngt >= t8 else "KHÔNG RÕ")
                    per[vn] = dict(n_r_le2=n2, n_r_gt2=ngt, median_drop_pts=drop, r_median=float(x.r.median()),
                                   r_static_median=float(x.r_static.median()), n_r_static_le2=int((x.r_static <= 2).sum()),
                                   detect_median=float(x.detect.median()), detect_static_median=float(x.detect_static.median()), label=lab)
                a, b = per["21.03"]["label"], per["22.04"]["label"]
                gate["cells"][f"B{B}_W{W}_{var}"] = dict(per_version=per, verdict=a if a == b else "KHÔNG RÕ")
    gate["verdict_main"] = gate["cells"]["B6_W24_blind"]["verdict"]
    if write:
        S.to_csv(outdir / "s3_sliding.csv", index=False)
        json.dump(gate, open(outdir / "s3_gate.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return S, gate


if __name__ == "__main__":
    od = Path(sys.argv[1]) if len(sys.argv) > 1 else S0B
    od.mkdir(parents=True, exist_ok=True)
    S, gate = run(od)
    print(json.dumps(gate["cells"]["B6_W24_blind"], indent=1, ensure_ascii=False))
