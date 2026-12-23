"""N03 P2 (PRONTO) — cấu hình. Đường dẫn dữ liệu chỉ đặt ở đây (anh chọn ổ D trên thẻ CP2, 14-12-2026 21:44)."""
from pathlib import Path

PRONTO_DIR = Path(r"D:\NEW60\_data\N03\pronto")           # zip + file giải nén chọn lọc
ZIP_NAME = "PRONTO benchmark case study.zip"
ZIP_SIZE = 1720560937
ZIP_MD5 = "13b7464b88bd0a011c20cb26712e48e5"              # trang bản ghi zenodo.org/records/1341583

PROJ = Path(__file__).resolve().parents[1]
L1P = PROJ / "l1p"
RUN_DIR = L1P / "run_pronto"
WORK = PRONTO_DIR / "work"                                # parquet, điểm detector (ngoài OneDrive)

SEED_DET = 20261203        # như N10
SEED_PSEUDO = 20261204     # như PREREG mục 10
SEED_TEST = 20261206       # hoán vị
N_PSEUDO = 500
N_PERM = 10000
TRIM_S = 60                # bỏ 60 s hai đầu đoạn (mốc chỉ tới phút)
WIN_S = 300                # cửa sổ cố định của ô chính
BASE_S = 600               # nền tích luỹ: trung vị 600 s cuối của đoạn bình thường
BASE_GAP_S = 60            # lùi 60 s khỏi mốc chỉnh van
DET_TIME_LIMIT_S = 2400
