"""L1: tiến trình con huấn luyện + chấm MỘT detector bằng nguyên hàm worker() của N10/code/p2007_detectors.py
(bản gọi được của b2_detectors.py: cùng 14 detector, siêu tham số, chuẩn hoá min-max trên 80 % train, val = 20 % cuối train,
seed 20261203). Chỉ đổi nơi đọc parquet và nơi ghi điểm bằng cách gán lại biến toàn cục của module; không sửa, không chép thân hàm.
Usage: python l1_detworker.py <ver> <det> <pq_dir> <scores_dir> <train1,train2,...> <test1,...> <VN>"""
import sys
from pathlib import Path
import pandas as pd
N10CODE = r"D:\NEW60\02 Working\N10_ICS-attack-label-audit\code"
sys.path.insert(0, N10CODE)
import p2007_detectors as PD

ver, det, pq_dir, scores_dir, tr, te, vn = sys.argv[1:8]
pq_dir, scores_dir = Path(pq_dir), Path(scores_dir)
PD.VERSIONS[ver] = dict(VN=vn, train=tr.split(","), test=te.split(","), label="Attack", sublabels=[])
PD.load = lambda v, n: pd.read_parquet(pq_dir / f"{v}_{n}.parquet")
PD.SCORES_P = scores_dir
PD.worker(ver, det)
