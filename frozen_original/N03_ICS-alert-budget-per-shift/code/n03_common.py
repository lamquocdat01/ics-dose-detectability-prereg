"""N03 S0 — đường dẫn, cấu hình, nạp nhãn/thời gian và điểm (chỉ đọc dữ liệu N10). Seed cố định.
Không có HAI 23.05 ở đây và không được thêm."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

SEED = 20261205
ROOT = Path(r"D:\NEW60")
PROJ = ROOT / "02 Working" / "N03_ICS-alert-budget-per-shift"
S0 = PROJ / "s0"
DATA = ROOT / "_data" / "N03"
N10DATA = ROOT / "_data" / "N10"
PQ = N10DATA / "parquet"
SCORES_S0 = N10DATA / "scores"           # điểm S0 N10 (21.03 đủ 14; 22.04 thiếu usad)
SCORES_P = N10DATA / "scores_p2007"      # điểm P2007 N10 (đủ 14 x 3 bản, cùng mã b2)
for p in (S0, DATA):
    p.mkdir(parents=True, exist_ok=True)

VERSIONS = {
    "hai2007": dict(VN="20.07", train=["train1", "train2"], test=["test1", "test2"], label="attack"),
    "hai2103": dict(VN="21.03", train=["train1", "train2", "train3"], test=[f"test{i}" for i in range(1, 6)], label="attack"),
    "hai2204": dict(VN="22.04", train=[f"train{i}" for i in range(1, 7)], test=[f"test{i}" for i in range(1, 5)], label="Attack"),
}
DETECTORS = ["range", "zmax", "mahal", "pca", "iforest", "hbos", "knn", "lof", "ridge", "ae", "gru", "cnn", "usad", "cusum"]
# detector có điểm phân rã được theo tag (đọc mã b2_detectors.py): dùng cho chia B theo hệ con ở P1
PER_TAG = {"range": "max_j", "zmax": "max_j", "hbos": "sum_j", "pca": "sum_j residual^2", "ridge": "mean_j residual^2",
           "cusum": "max_j CUSUM", "ae": "mean_j recon^2", "gru": "mean_j forecast^2", "cnn": "mean_j forecast^2",
           "usad": "mean over window x tag", "mahal": "no (global)", "iforest": "no (global)", "knn": "no (global)",
           "lof": "no (global)"}

CLEAN_GAP_S = 1800      # khối sạch cách mọi mẫu tấn công >= 30 phút


def meta(ver):
    """Trả về dict: val/test -> DataFrame(time, file, lab) đúng thứ tự điểm của N10 (val = 20 % cuối train ghép),
    và attack_times (giây epoch, mọi file train+test của bản)."""
    V = VERSIONS[ver]
    def rd(n):
        d = pd.read_parquet(PQ / f"{ver}_{n}.parquet")
        tc = "time" if "time" in d.columns else "timestamp"
        tt = pd.to_datetime(d[tc]).values.astype("datetime64[s]").astype(np.int64)
        return pd.DataFrame({"t": tt, "file": n, "lab": (d[V["label"]].values > 0).astype(np.int8)})
    tr = pd.concat([rd(n) for n in V["train"]], ignore_index=True)
    te = pd.concat([rd(n) for n in V["test"]], ignore_index=True)
    ncut = int(0.8 * len(tr))
    va = tr.iloc[ncut:].reset_index(drop=True)
    trn = tr.iloc[:ncut].reset_index(drop=True)
    allt = pd.concat([tr, te], ignore_index=True)
    att = np.sort(allt.loc[allt.lab == 1, "t"].values)
    return dict(train=trn, val=va, test=te, attack_times=att, ncut=ncut)


def to_sec(t):
    return t


def segments(df):
    """Đoạn liên tục: đổi file hoặc bước thời gian != 1 s -> đoạn mới. Trả về mảng id đoạn."""
    t = df.t.values; f = df.file.values
    brk = np.r_[True, (np.diff(t) != 1) | (f[1:] != f[:-1])]
    return np.cumsum(brk) - 1


def make_blocks(df, att, L, part, ver):
    """Khối không chồng, dài L giây, trong từng đoạn; bỏ phần lẻ cuối. Sạch = không nhãn tấn công trong khối
    và không mẫu tấn công nào trong (t0 - 1800, t1 + 1800)."""
    seg = segments(df); rows = []
    t = df.t.values; lab = df.lab.values
    for s in np.unique(seg):
        ii = np.where(seg == s)[0]; n = len(ii)
        for b in range(n // L):
            a, e = ii[0] + b * L, ii[0] + (b + 1) * L - 1
            t0, t1 = int(t[a]), int(t[e])
            has_lab = bool(lab[a:e + 1].any())
            lo = np.searchsorted(att, t0 - CLEAN_GAP_S, side="right"); hi = np.searchsorted(att, t1 + CLEAN_GAP_S, side="left")
            near = hi > lo
            reason = "attack_label" if has_lab else ("within_30min_of_attack" if near else "")
            rows.append(dict(version=VERSIONS[ver]["VN"], ver=ver, part=part, seg=int(s), file=df.file.values[a], L_h=L // 3600,
                             i0=int(a), i1=int(e), t_start=pd.to_datetime(t0, unit="s").strftime("%Y-%m-%d %H:%M:%S"),
                             t0=t0, len_s=L, clean=not (has_lab or near), reason=reason))
        rem = n % L
    return pd.DataFrame(rows)


def load_scores(ver, det):
    p = SCORES_P / f"{ver}_{det}.parquet"
    d = pd.read_parquet(p)
    return d.loc[d.part == "val", "score"].values, d.loc[d.part == "test", "score"].values


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
