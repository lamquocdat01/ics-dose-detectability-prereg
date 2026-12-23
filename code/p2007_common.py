"""N10 P2007 - paths, configuration of the three HAI versions, frozen constants (PREREG_P2007_N10). Import does not read data.
Version 23.05 is NOT here and must not be added."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

SEED_DET = 20261203          # detector: as in S0 (b2_detectors.py)
SEED_R0 = 20261204           # pseudo-labels, bootstrap, step injection: as in R0 (r0_scores.py, r0_analyse.py)
NBOOT = 2000
ROOT = Path(r"D:\NEW60")
PROJ = ROOT / "02 Working" / "N10_ICS-attack-label-audit"
CODE = PROJ / "code"
P2007 = PROJ / "p2007"
DATA = ROOT / "_data" / "N10"
REPO = DATA / "hai_repo"
PQ = DATA / "parquet"
SCORES_P = DATA / "scores_p2007"          # P2007 detector scores (do not overwrite S0 scores in DATA/scores)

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

# ---- detector (same as S0) ----
DETECTORS = ["range", "zmax", "mahal", "pca", "iforest", "hbos", "knn", "lof", "ridge", "ae", "gru", "cnn", "usad", "cusum"]
DET_TIME_LIMIT_S = 2400      # S0 rule: detectors taking > 40 minutes are dropped
THR_Q = 0.999                # threshold = q99.9 of scores on val
MIN_DET = 12                 # >= 12 detectors (R0 section 8)

# ---- measurement (frozen from moloi_boundary.py / r0_scores.py) ----
TOL_Q = 0.995                # tol_T = max(q99.5 |x - rolling median 600 shifted 300| on train, quantisation step)
E_MARG = 0.02                # margin E = max(step, 2 % of pooled train range)
REF0, REF1 = 900, 300        # reference = median x[s-900, s-300)
RUN_K = 5                    # deviation = run of >= 5 samples
QUIET_W = 60                 # end of deviation = 60 s of continuous quiet
CAP_S = 3600                 # post-label window at most 3600 s (cut at next label / end of file)
POST5 = 300                  # re-deviation 0-5 minutes
N_PSEUDO = 500               # pseudo-labels per version
PSEUDO_STOP = 1800           # pseudo-labels: post window at most 1800 s
CLEAN_AFTER, CLEAN_BEFORE = 1800, 300   # clean background region: >= 30 minutes after a label, >= 5 minutes before the next label
SPECS = (0.01, 0.02, 0.05, 0.10)        # specificity curve (positive rate at pseudo-labels)
SPEC_MAIN = 0.05
TAGSETS = ("A", "B", "C", "D")          # A loop PV | B PV + manipulated tag | C all subsystem tags | D whole plant
TAIL_S, OVERHANG_S = 60, 60             # P-a: tail > 60 s; over-coverage: end_off <= -60 s
FA_WIN = 120                             # P-b: alarm 0-120 s after label
MIN_FA_ELIG = 20                         # P-b: eligible detector has >= 20 alarms on test normal (cusum excluded)
W_PHYS = {"P1": 71, "P2": 38, "P3": 5}   # window W (S0b, frozen) per subsystem
INJ_AMPS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)   # step injection: amplitude as % of train range (max - min on train)
INJ_N, INJ_LEN = 100, 120                # 100 positions / tag, step held 120 s

# ---- 20.07 tag names (tech PDF pp. 12-14: column 20.07, name in parentheses) ----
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
    """Scenario code normalised for stratification across versions: CV -> CO; drop the number after -ST/-LT; sort the primitives."""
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
    """Before reading 20.07 data: PREREG must already be hashed (.sha256 file matches) and every file listed in PREREG
    (line '<sha256>  <path relative to PROJ>') must still match its hash. Mismatch -> stop."""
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
