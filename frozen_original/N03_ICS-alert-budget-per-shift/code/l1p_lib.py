"""N03 P2 (PRONTO) — thư viện. Dùng lại bằng import (không sửa): l1_lib (step_of, run5min, runs, qtl, NOM6, DETECTORS, Q1),
cc_lib.spearman, l1_detworker.py (14 detector N10, gọi tiến trình con như l1_lib.run_detectors).
Luật: l1p/PREREG_APPENDIX_PRONTO.md. Mọi kết quả là của một lượt; không chạy lại sau dòng "R1"."""
import sys, json, time, subprocess, hashlib
from pathlib import Path
import numpy as np, pandas as pd

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from l1_lib import step_of, run5min, runs, qtl, NOM6, DETECTORS, Q1          # noqa: E402
import cc_lib as CL                                                           # noqa: E402
from l1p_config import *                                                      # noqa: E402,F401

PYEXE = sys.executable
LABEL_OUT = "Attack"


class FormatError(Exception):
    pass


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ nạp file quá trình
def read_process_csv(p, time_fmt="%m/%d/%Y %H:%M"):
    """CSV quá trình DeltaV: cột đầu = thời gian 'mm/dd/yyyy hh:mm' (chỉ tới phút, tr. 19), các cột sau = biến.
    Trả DataFrame: 'minute' (Timestamp tới phút), 'row' (chỉ số giây theo thứ tự dòng), các tag số.
    Không nội suy. Ô không đọc được thời gian -> NaT (đếm). Cột toàn không-số -> FormatError (mục 11)."""
    d = pd.read_csv(p, low_memory=False)
    tcol = d.columns[0]
    t = pd.to_datetime(d[tcol].astype(str).str.strip(), format=time_fmt, errors="coerce")
    out = pd.DataFrame({"minute": t, "row": np.arange(len(d))})
    info = dict(file=Path(p).name, n_rows=int(len(d)), time_col=str(tcol), n_time_nat=int(t.isna().sum()), tags=[], dropped_non_numeric=[])
    for c in d.columns[1:]:
        x = pd.to_numeric(d[c], errors="coerce")
        if x.notna().sum() == 0:
            info["dropped_non_numeric"].append(str(c)); continue
        nfill = int(x.isna().sum())
        out[str(c)] = x.ffill().bfill().values.astype(np.float64)
        info["tags"].append(str(c))
        if nfill: info.setdefault("n_filled", {})[str(c)] = nfill
    if not info["tags"]: raise FormatError(f"{p}: không có cột số")
    # số dòng mỗi phút (1 Hz -> 60), đếm và báo
    vc = out.minute.value_counts()
    info["minutes"] = int(len(vc)); info["minutes_not_60_rows"] = int((vc != 60).sum())
    return out, info


def minute_to_row(df, ts):
    """Mốc chỉ tới phút -> chỉ số dòng đầu tiên của phút đó trong file (None nếu không có)."""
    m = df.index[df.minute == pd.Timestamp(ts).floor("min")]
    return int(m[0]) if len(m) else None


# ------------------------------------------------------------------------------------------------ dung sai (PREREG mục 10)
def tolerances(train_dfs, tags):
    rows = []
    for t in tags:
        dv = []
        for d in train_dfs:
            x = pd.Series(d[t].values.astype(np.float64))
            med = x.rolling(600, min_periods=600).median().shift(300)
            dv.append((x - med).abs().dropna().values)
        dv = np.concatenate(dv); allx = np.concatenate([d[t].values for d in train_dfs]); stp = step_of(allx)
        q = float(np.quantile(dv, Q1)) if len(dv) else np.nan
        rows.append(dict(tag=t, q995=q, step=stp, tol_T=max(q, stp) if np.isfinite(q) else stp))
    return pd.DataFrame(rows).set_index("tag")


def dev_max(X, base, lo, hi):
    """max theo thời gian của run5min(|x - base|) trên [lo, hi), theo tag (như cc_r0_rebuild.score)."""
    if hi - lo < 5: return np.full(X.shape[1], np.nan)
    return run5min(np.abs(X[lo:hi] - base)).max(0)


def R_of(v, tol):
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanmax(v / tol)) if np.isfinite(v).any() else np.nan


# ------------------------------------------------------------------------------------------------ detector
def run_detectors(ver, pq_dir, scores_dir, train_names, test_names, log=print):
    """Như l1_lib.run_detectors: mỗi detector một tiến trình con l1_detworker.py, giới hạn 2.400 s."""
    scores_dir.mkdir(parents=True, exist_ok=True); res = {}
    for det in DETECTORS:
        pj, pp = scores_dir / f"{ver}_{det}.json", scores_dir / f"{ver}_{det}.parquet"
        if pj.exists() and pp.exists():
            res[det] = json.load(open(pj, encoding="utf-8")); log(f"[det] {det}: đã có"); continue
        t0 = time.time()
        cmd = [PYEXE, str(CODE / "l1_detworker.py"), ver, det, str(pq_dir), str(scores_dir), ",".join(train_names), ",".join(test_names), "PRONTO"]
        try:
            r = subprocess.run(cmd, cwd=str(CODE), timeout=DET_TIME_LIMIT_S, capture_output=True, text=True, encoding="utf-8", errors="replace")
            wall = time.time() - t0
            if r.returncode == 0 and pp.exists():
                m = json.load(open(pj, encoding="utf-8")); m["wall_seconds"] = round(wall, 1)
            else:
                m = dict(detector=det, status="fail", wall_seconds=round(wall, 1), error=(r.stderr or "")[-800:])
        except subprocess.TimeoutExpired:
            m = dict(detector=det, status="dropped_over_2400s", wall_seconds=DET_TIME_LIMIT_S)
            if pp.exists(): pp.unlink()
        json.dump(m, open(pj, "w", encoding="utf-8"), indent=1); res[det] = m
        log(f"[det] {det}: {m['status']} {m.get('wall_seconds')} s")
    return res


def load_scores(ver, scores_dir, det):
    d = pd.read_parquet(scores_dir / f"{ver}_{det}.parquet")
    return d.loc[d.part == "val", "score"].values, d.loc[d.part == "test", "score"].values


# ------------------------------------------------------------------------------------------------ thống kê
def spearman(x, y):
    return CL.spearman(x, y)


def pooled_rho(groups, rng=None, n_perm=0):
    """groups: list of (x, y) theo bài. x = thứ hạng mức trong bài, chuẩn về [0, 1] ((r - 1)/(k - 1)); y = đại lượng.
    rho gộp = Spearman trên các cặp gộp; p = hoán vị y TRONG từng bài (một phía, rho lớn)."""
    X = np.concatenate([g[0] for g in groups]); Y = np.concatenate([g[1] for g in groups])
    obs = spearman(X, Y)
    if not np.isfinite(obs) or not n_perm: return obs, np.nan
    null = np.empty(n_perm)
    for b in range(n_perm):
        Yb = np.concatenate([rng.permutation(g[1]) for g in groups])
        null[b] = spearman(X, Yb)
    null = np.where(np.isfinite(null), null, -np.inf)
    return obs, float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm))


def scaled_rank(sev):
    """sev: mức nghiêm trọng (số lớn = nặng hơn) -> thứ hạng trong bài chuẩn về [0, 1]."""
    r = pd.Series(sev).rank(method="average").values
    k = len(r)
    return (r - 1) / (k - 1) if k > 1 else np.zeros(k)
