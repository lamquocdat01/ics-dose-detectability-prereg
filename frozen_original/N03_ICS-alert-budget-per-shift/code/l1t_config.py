"""N03 P2t (TEP mở rộng, Mode 1) — cấu hình. Đường dẫn dữ liệu chỉ đặt ở đây (anh chọn ổ D, 15-12-2026)."""
from pathlib import Path

TEP_DIR = Path(r"D:\00 DATASETS\N03\tep")                  # file HDF5 + thư mục làm việc (ngoài OneDrive)
H5_NAME = "TEP_Mode1.h5"
H5_SIZE = 23924710848
H5_MD5 = "c79ecc6d12a5ccb49caffcd8f531feae"                # Figshare API, s0c/tep_docs/tep_record.json

PROJ = Path(__file__).resolve().parents[1]
L1T = PROJ / "l1t"
RUN_DIR = L1T / "run_tep"
WORK = TEP_DIR / "work"

VER = "TEP1"
SEED_DET = 20261203        # như N10
SEED_PSEUDO = 20261204     # như PREREG mục 10
SEED_TEST = 20261206       # hoán vị, bootstrap
N_PSEUDO = 500
N_PERM = 10000
N_BOOT = 2000
R_RUN = 20                 # 20 lần chạy đầu mỗi ô (lỗi × độ lớn)
MIN_RUNS_CELL = 5          # ô cần >= 5 lần chạy hoàn tất
MAGS = (25, 50, 75, 100)   # bậc 1..4
SAMPLES_PER_HOUR = 20      # lấy mẫu 3 phút

# thước liều ô chính (đổi đơn vị so với PREREG mục 10; S0c_DECISION mục 2)
BASE_N = 20                # nền = trung vị 20 mẫu cuối trước khởi phát
BASE_GAP = 1               # lùi 1 mẫu
TOL_WIN, TOL_SHIFT = 20, 10
W_MAIN = 20                # cửa sổ sự kiện 20 mẫu (1 giờ)
W_SENS = 100
# ô độ nhạy "đúng số mẫu của HAI"
HAI_BASE_LO, HAI_BASE_HI = 900, 300
HAI_TOL_WIN, HAI_TOL_SHIFT = 600, 300

DET_TIME_LIMIT_S = 2400

# dữ liệu lành = đoạn trước khởi phát của các lần chạy lỗi ngoài ô (P2t_A3_DECISION_N03_20261217, mục 2 và 3)
H_FIRST_RUN = 21           # nguồn: Run >= 21 trong SimulationCompleted
H_HEAD = 40                # bỏ 40 mẫu đầu (2 giờ khởi động)
H_TAIL = 1                 # bỏ 1 mẫu sát khởi phát: đoạn = mẫu 40 tới trước i0 - 1
H_ONSET_HOUR = 30.0        # khởi phát khác giờ 30 thì loại
H_N = 300                  # số đoạn
H_TRAIN, H_A = 200, 50     # 1-200 train; 201-250 nhãn giả (A); 251-300 đối chứng (B)
H_MIN_SEG, H_MIN_LEN = 250, 500
H_MAX_DUP = 0.05           # > 5 % đoạn trùng hệt thì G0-T = N/A
H_VAL_FRAG = 40            # mảnh val của đoạn bị mốc 80/20 cắt phải là 0 hoặc >= 40 mẫu
R2B_EXCL = (3, 9, 15)     # R2b (mô tả): bỏ ba lỗi tài liệu TEP xếp là gần như không quan sát được
N_EXT = 500                # cửa sổ đặt trong 5 lần chạy SpMagnitude100 (ô độ nhạy s6)
