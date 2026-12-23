"""S0b — hàm dùng chung (theo s0b/PREREG_S0b_N03.md, băm 40fc7399...). Dùng lại episodes / block_counts / mask_of / qtl /
cp_upper1 / QGRID của b3_compute.py (không sửa file đó). Chỉ đọc _data/N10/scores_p2007 và _data/N03."""
import numpy as np, pandas as pd
from n03_common import *
from b3_compute import episodes, block_counts, mask_of, qtl, cp_upper1, QGRID
from lam import lam_star

S0B = PROJ / "s0b"
S0B.mkdir(exist_ok=True)
ALPHA = 0.1
BS = (1, 3, 6, 12)
G = 60
LAM = {B: lam_star(B, ALPHA) for B in BS}
POOL = ["21.03", "22.04"]
VN = {k: v["VN"] for k, v in VERSIONS.items()}

_B_ALL = None


def blocks_all():
    global _B_ALL
    if _B_ALL is None:
        _B_ALL = pd.read_parquet(DATA / "blocks.parquet")
    return _B_ALL


def vdata(ver):
    """meta + đoạn + khối sạch 1 h của một bản."""
    B = blocks_all(); B = B[(B.ver == ver) & (B.L_h == 1)]
    out = {}
    for part in ("val", "test"):
        m = pd.read_parquet(DATA / f"{ver}_{part}_meta.parquet")
        out[part] = dict(t=m.t.values, seg=segments(m), lab=m.lab.values.astype(bool), n=len(m))
    sets = {"V-cal": B[B.set == "V-cal"].sort_values("t0"), "E1": B[B.set == "E1"].sort_values("t0"),
            "E2": B[(B.set == "E2") & B.clean].sort_values("t0")}
    sets["VAL"] = pd.concat([sets["V-cal"], sets["E1"]]).sort_values("t0")
    out["sets"] = sets
    out["att"] = np.load(DATA / f"{ver}_attack_times.npy")
    return out


def samples(s, blk):
    return s[mask_of(blk, len(s))]


def t_pt(xcal, B):
    return qtl(xcal, 1 - LAM[B] / 3600)


def t_blk(sva, D, B):
    """T_blk như S0 (khối 1 h, g = 60): fixed-sequence từ q cao xuống."""
    vc = D["sets"]["V-cal"]; ncal = len(vc); xcal = samples(sva, vc)
    grid = np.array([qtl(xcal, q) for q in QGRID])
    P = D["val"]; thr = np.nan
    for j in range(len(QGRID) - 1, -1, -1):
        es, _ = episodes(sva, P["t"], P["seg"], grid[j], G)
        k = int((block_counts(es, vc) > B).sum())
        if cp_upper1(k, ncal) <= ALPHA:
            thr = grid[j]
        else:
            break
    return thr


def strips(blk):
    """Dải sạch: khối liền kề cùng đoạn (i0 sau = i1 trước + 1). Trả mảng (a, b) chỉ số mẫu."""
    b = blk.sort_values("i0"); a0 = b.i0.values; a1 = b.i1.values; sg = b.seg.values
    out = []; cs, ce = a0[0], a1[0]
    for k in range(1, len(b)):
        if sg[k] == sg[k - 1] and a0[k] == ce + 1:
            ce = a1[k]
        else:
            out.append((cs, ce)); cs, ce = a0[k], a1[k]
    out.append((cs, ce))
    return np.array(out)


def kpi(s, t, seg, blk, thr, B, exc=None):
    """KPI trên các khối blk (1 h). exc: chỉ báo vượt ngưỡng cho sẵn (ngưỡng thay đổi theo thời gian); nếu có thì thr bỏ qua."""
    if exc is None:
        if not np.isfinite(thr):
            return None
        exc = s > thr
    x = exc.astype(np.int8)
    es, ee = episodes(x, t, seg, 0.5, G)
    N = block_counts(es, blk)
    m = mask_of(blk, len(x))
    # K_long
    longest = 0
    for a, b in strips(blk):
        j0 = np.searchsorted(ee, a, side="left"); j1 = np.searchsorted(es, b, side="right")
        for j in range(j0, j1):
            lo, hi = max(es[j], a), min(ee[j], b)
            if hi >= lo:
                longest = max(longest, int(t[hi] - t[lo] + 1))
    # kích hoạt thô (g = 0)
    rs, _ = episodes(x, t, seg, 0.5, 0)
    nwin = nflood = nmin = nchat = 0
    for a, b in zip(blk.i0.values, blk.i1.values):
        r = rs[(rs >= a) & (rs <= b)] - a
        w = np.bincount(r // 600, minlength=6); mi = np.bincount(r // 60, minlength=60)
        nwin += 6; nflood += int((w > 10).sum()); nmin += 60; nchat += int((mi >= 3).sum())
    return dict(n_blocks=len(blk), sumN=int(N.sum()), n_viol=int((N > B).sum()), n_exc=int(x[m].sum()), n_samp=int(m.sum()),
                long_s=longest, n_win=nwin, n_flood=nflood, n_min=nmin, n_chat=nchat)


def attack_segments(lab):
    li = np.flatnonzero(lab)
    if li.size == 0:
        return li, li
    brk = np.r_[True, np.diff(li) != 1]
    return li[brk], li[np.r_[brk[1:], True]]


def detect_rate(exc, t, seg, lab):
    es, ee = episodes(exc.astype(np.int8), t, seg, 0.5, G)
    a_s, a_e = attack_segments(lab)
    if es.size == 0:
        return 0.0, 0, len(a_s)
    j = np.searchsorted(es, a_e, side="right") - 1
    hit = (j >= 0) & (ee[np.maximum(j, 0)] >= a_s)
    return float(hit.mean()), int(hit.sum()), len(a_s)


def near_attack(t, att, gap=1800):
    """mẫu cách mọi mẫu tấn công < gap giây."""
    j = np.searchsorted(att, t)
    d1 = np.where(j < len(att), np.abs(att[np.minimum(j, len(att) - 1)] - t), np.inf)
    d0 = np.where(j > 0, np.abs(t - att[np.maximum(j - 1, 0)]), np.inf)
    return np.minimum(d0, d1) < gap
