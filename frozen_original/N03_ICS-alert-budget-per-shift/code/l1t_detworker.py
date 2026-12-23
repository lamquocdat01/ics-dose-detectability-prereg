"""N03 P2t: tiến trình con huấn luyện + chấm MỘT detector bằng nguyên hàm worker() của N10/code/p2007_detectors.py
(14 detector, siêu tham số, min-max trên 80 % train, val = 20 % cuối train, seed 20261203), như l1_detworker.py.
Khác l1_detworker.py một chỗ: danh sách train/test đọc từ file JSON, vì ~2.500 tên lần chạy vượt giới hạn dòng lệnh Windows.
Usage: python l1t_detworker.py <ver> <det> <pq_dir> <scores_dir> <lists.json>"""
import sys, json
from pathlib import Path
import pandas as pd
N10CODE = r"D:\NEW60\02 Working\N10_ICS-attack-label-audit\code"
sys.path.insert(0, N10CODE)
import p2007_detectors as PD

ver, det, pq_dir, scores_dir, lists = sys.argv[1:6]
pq_dir, scores_dir = Path(pq_dir), Path(scores_dir)
L = json.load(open(lists, encoding="utf-8"))
PD.VERSIONS[ver] = dict(VN=ver, train=L["train"], test=L["test"], label="Attack", sublabels=[])
PD.load = lambda v, n: pd.read_parquet(pq_dir / f"{v}_{n}.parquet")
PD.SCORES_P = scores_dir
PD.worker(ver, det)
