"""N10 P2007 — đường dẫn, cấu hình ba bản HAI, hằng số đã đóng băng (PREREG_P2007_N10). Import không đọc dữ liệu.
Bản 23.05 KHÔNG có ở đây và không được thêm."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

SEED_DET = 20261203          # detector: như S0 (b2_detectors.py)
SEED_R0 = 20261204           # nhãn giả, bootstrap, tiêm bước: như R0 (r0_scores.py, r0_analyse.py)
NBOOT = 2000
ROOT = Path(r"D:\NEW60")
PROJ = ROOT / "02 Working" / "N10_ICS-attack-label-audit"
CODE = PROJ / "code"
P2007 = PROJ / "p2007"
DATA = ROOT / "_data" / "N10"
REPO = DATA / "hai_repo"
PQ = DATA / "parquet"
SCORES_P = DATA / "scores_p2007"          # điểm detector của P2007 (không ghi đè điểm S0 ở DATA/scores)

VERSIONS = {
    "hai2007": dict(VN="20.07", dir=REPO / "hai-20.07", train=["train1", "train2"], test=["test1", "test2"], ext=".csv.gz",
                    label="attack", sublabels=["attack_P1", "attack_P2", "attack_P3"]),
    "hai2103": dict(VN="21.03", dir=REPO / "hai-21.03", train=["train1", "train2", "train3"],
                    test=["test1", "test2", "test3", "test4", "test5"], ext=".csv.gz",
                    label="attack", sublabels=["attack_P1", "attack_P2", "attack_P3"]),
    "hai2204": dict(VN="22.04", dir=REPO / "hai-22.04", train=[f"train{i}" for i in range(1, 7)],
                    test=[f"test{i}" for i in range(1, 5)], ext=".csv", label="Attack", sublabels=[]),
}
VN2VER = {v["VN"]: k for k, v in VERSIONS.items()}
LABEL_COLS = {"attack", "attack_P1", "attack_P2", "attack_P3", "Attack"}
TIME_COLS = {"time", "timestamp"}

# ---- detector (giống S0) ----
DETECTORS = ["range", "zmax", "mahal", "pca", "iforest", "hbos", "knn", "lof", "ridge", "ae", "gru", "cnn", "usad", "cusum"]
DET_TIME_LIMIT_S = 2400      # luật S0: detector > 40 phút bị bỏ
THR_Q = 0.999                # ngưỡng = q99,9 điểm trên val
MIN_DET = 12                 # >= 12 detector (R0 mục 8)

# ---- phép đo (đóng băng từ moloi_boundary.py / r0_scores.py) ----
TOL_Q = 0.995                # tol_T = max(q99,5 |x - median trượt 600 dời 300| trên train, bước lượng tử)
E_MARG = 0.02                # lề E = max(bước, 2 % dải train gộp)
REF0, REF1 = 900, 300        # tham chiếu = median x[s-900, s-300)
RUN_K = 5                    # lệch = chuỗi >= 5 mẫu
QUIET_W = 60                 # hết lệch = 60 s yên liên tục
CAP_S = 3600                 # cửa sổ sau nhãn tối đa 3600 s (cắt ở nhãn kế / hết file)
POST5 = 300                  # tái lệch 0-5 phút
N_PSEUDO = 500               # nhãn giả mỗi bản
PSEUDO_STOP = 1800           # nhãn giả: cửa sổ sau tối đa 1800 s
CLEAN_AFTER, CLEAN_BEFORE = 1800, 300   # vùng nền sạch: >= 30 phút sau nhãn, >= 5 phút trước nhãn kế
SPECS = (0.01, 0.02, 0.05, 0.10)        # đường cong đặc hiệu (tỉ lệ dương ở nhãn giả)
SPEC_MAIN = 0.05
TAGSETS = ("A", "B", "C", "D")          # A PV vòng | B PV + tag bị thao tác | C mọi tag hệ con | D toàn nhà máy
TAIL_S, OVERHANG_S = 60, 60             # P-a: đuôi > 60 s; phủ quá: end_off <= -60 s
FA_WIN = 120                             # P-b: cảnh báo 0-120 s sau nhãn
MIN_FA_ELIG = 20                         # P-b: detector đủ điều kiện có >= 20 cảnh báo trên test normal (bỏ cusum)
W_PHYS = {"P1": 71, "P2": 38, "P3": 5}   # cửa sổ W (S0b, đóng băng) theo hệ con
INJ_AMPS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)   # tiêm bước: biên độ theo % dải train (max - min trên train)
INJ_N, INJ_LEN = 100, 120                # 100 vị trí / tag, bước giữ 120 s

# ---- tên tag 20.07 (tech PDF tr. 12-14: cột 20.07, tên trong ngoặc) ----
ALIAS_2007 = {"P2_AutoGo": "P2_Auto", "P2_AutoSD": "P2_SD01", "P2_Emerg": "P2_Emgy", "P2_OnOff": "P2_On",
              "P2_VIBTR01": "P2_VYT02", "P2_VIBTR02": "P2_VXT02", "P2_VIBTR03": "P2_VYT03", "P2_VIBTR04": "P2_VXT03",
              "P3_LIT01": "P3_LT01"}


def pq_path(ver, name):
    return PQ / f"{ver}_{name}.parquet"


def load(ver, name):
    return pd.read_parquet(pq_path(ver, name))


def tag_cols(df):
    return [c for c in df.columns if c not in LABEL_COLS and c not in TIME_COLS]


def runs(mask):
    m = np.asarray(mask).astype(np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), (np.where(d == -1)[0] - 1).tolist()))


def step_of(x):
    u = np.unique(x[np.isfinite(x)]); d = np.diff(u); d = d[d > 0]
    return float(d.min()) if len(d) else 1.0


def norm_code(c):
    """Mã kịch bản chuẩn hoá để phân tầng giữa các bản: CV -> CO; bỏ số sau -ST/-LT; sắp xếp các primitive."""
    if not isinstance(c, str) or not c:
        return ""
    return ";".join(sorted(re.sub(r"(-ST|-LT)\d*", lambda m: m.group(1), x.replace("CV", "CO")) for x in c.split(";") if x))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_prereg():
    """Trước khi đọc dữ liệu 20.07: PREREG phải đã băm (file .sha256 khớp) và mọi file liệt kê trong PREREG
    (dòng '<sha256>  <đường dẫn tương đối PROJ>') phải còn đúng băm. Sai -> dừng."""
    pre = P2007 / "PREREG_P2007_N10.md"; shaf = P2007 / "PREREG_P2007_N10.sha256"
    if not pre.exists() or not shaf.exists():
        raise SystemExit("PREREG chưa có hoặc chưa băm -> không được đọc dữ liệu 20.07")
    rec = shaf.read_text(encoding="utf-8").split()
    h = sha256_file(pre)
    if rec[0] != h:
        raise SystemExit("Băm PREREG không khớp file .sha256 -> dừng")
    n = 0
    for line in pre.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([0-9a-f]{64})\s{2}((?:code|p2007|s0b|moloi)/\S+)\s*$", line)
        if m:
            got = sha256_file(PROJ / m.group(2)); n += 1
            if got != m.group(1):
                raise SystemExit(f"Băm không khớp PREREG: {m.group(2)}")
    if n == 0:
        raise SystemExit("PREREG không liệt kê băm mã -> dừng")
    return dict(prereg_sha256=h, prereg_hash_record=" ".join(rec), n_files_verified=n)
