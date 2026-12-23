"""N03 P2t (extended TEP, Mode 1) - configuration. Data paths are set only here (drive D chosen by the user, 15-12-2026)."""
from pathlib import Path

TEP_DIR = Path(r"D:\00 DATASETS\N03\tep")                  # HDF5 file + working directory (outside the cloud-synced folder)
H5_NAME = "TEP_Mode1.h5"
H5_SIZE = 23924710848
H5_MD5 = "c79ecc6d12a5ccb49caffcd8f531feae"                # Figshare API, s0c/tep_docs/tep_record.json

PROJ = Path(__file__).resolve().parents[1]
L1T = PROJ / "l1t"
RUN_DIR = L1T / "run_tep"
WORK = TEP_DIR / "work"

VER = "TEP1"
SEED_DET = 20261203        # as in N10
SEED_PSEUDO = 20261204     # as in PREREG section 10
SEED_TEST = 20261206       # permutation, bootstrap
N_PSEUDO = 500
N_PERM = 10000
N_BOOT = 2000
R_RUN = 20                 # first 20 runs per cell (fault x magnitude)
MIN_RUNS_CELL = 5          # a cell needs >= 5 completed runs
MAGS = (25, 50, 75, 100)   # levels 1..4
SAMPLES_PER_HOUR = 20      # 3-minute sampling

# dose scale of the main cell (unit changed vs PREREG section 10; S0c_DECISION section 2)
BASE_N = 20                # baseline = median of the last 20 samples before onset
BASE_GAP = 1               # shift back 1 sample
TOL_WIN, TOL_SHIFT = 20, 10
W_MAIN = 20                # event window 20 samples (1 hour)
W_SENS = 100
# sensitivity cell "same number of samples as HAI"
HAI_BASE_LO, HAI_BASE_HI = 900, 300
HAI_TOL_WIN, HAI_TOL_SHIFT = 600, 300

DET_TIME_LIMIT_S = 2400

# healthy data = pre-onset segments of faulty runs outside the cells (P2t_A3_DECISION_N03_20261217, sections 2 and 3)
H_FIRST_RUN = 21           # source: Run >= 21 in SimulationCompleted
H_HEAD = 40                # drop the first 40 samples (2-hour warm-up)
H_TAIL = 1                 # drop 1 sample right before onset: segment = sample 40 up to before i0 - 1
H_ONSET_HOUR = 30.0        # onset other than hour 30 -> excluded
H_N = 300                  # number of segments
H_TRAIN, H_A = 200, 50     # 1-200 train; 201-250 pseudo-labels (A); 251-300 control (B)
H_MIN_SEG, H_MIN_LEN = 250, 500
H_MAX_DUP = 0.05           # > 5 % identical segments -> G0-T = N/A
H_VAL_FRAG = 40            # val fragment of a segment cut by the 80/20 split must be 0 or >= 40 samples
R2B_EXCL = (3, 9, 15)     # R2b (descriptive): drop the three faults the TEP literature classes as nearly unobservable
N_EXT = 500                # window placed within the 5 SpMagnitude100 runs (sensitivity cell s6)
