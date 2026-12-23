"""N03 P2 (PRONTO) - configuration. Data paths are set only here (drive D chosen by the user on card CP2, 14-12-2026 21:44)."""
from pathlib import Path

PRONTO_DIR = Path(r"D:\NEW60\_data\N03\pronto")           # zip + selectively extracted files
ZIP_NAME = "PRONTO benchmark case study.zip"
ZIP_SIZE = 1720560937
ZIP_MD5 = "13b7464b88bd0a011c20cb26712e48e5"              # record page zenodo.org/records/1341583

PROJ = Path(__file__).resolve().parents[1]
L1P = PROJ / "l1p"
RUN_DIR = L1P / "run_pronto"
WORK = PRONTO_DIR / "work"                                # parquet, detector scores (outside the cloud-synced folder)

SEED_DET = 20261203        # as in N10
SEED_PSEUDO = 20261204     # as in PREREG section 10
SEED_TEST = 20261206       # permutation
N_PSEUDO = 500
N_PERM = 10000
TRIM_S = 60                # drop 60 s at both ends of a segment (time points only to the minute)
WIN_S = 300                # fixed window of the main cell
BASE_S = 600               # cumulative baseline: median of the last 600 s of the normal segment
BASE_GAP_S = 60            # shift back 60 s from the valve-adjustment time point
DET_TIME_LIMIT_S = 2400
