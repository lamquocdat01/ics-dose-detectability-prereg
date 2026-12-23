"""N03 P2t: child process that trains + scores ONE detector using the worker() primitive of N10/code/p2007_detectors.py
(14 detectors, hyperparameters, min-max on 80 % of train, val = last 20 % of train, seed 20261203), as in l1_detworker.py.
Differs from l1_detworker.py in one place: train/test lists are read from a JSON file, since ~2,500 run names exceed the Windows command-line limit.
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
