"""L1: child process that trains + scores ONE detector using the unmodified worker() function of N10/code/p2007_detectors.py
(callable version of b2_detectors.py: same 14 detectors, hyperparameters, min-max normalisation on 80 % of train, val = last 20 % of train,
seed 20261203). Only the parquet read location and score write location change, by reassigning module globals; no function body is edited or copied.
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
