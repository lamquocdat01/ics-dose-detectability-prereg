"""CC-4 cell s2: tolerance computed on the POOLED train of both releases (21.03 + 22.04), same formula as cc_r0_rebuild.py, only on the 67 common tags.
Writes _data/N03/cc4/tol_pooled.csv"""
import numpy as np, pandas as pd
from pathlib import Path
PQ = Path("D:/NEW60/_data/N10/parquet"); OUT = Path("D:/NEW60/_data/N03/cc4"); OUT.mkdir(parents=True, exist_ok=True)
TR = {"hai2103": ["train1", "train2", "train3"], "hai2204": [f"train{i}" for i in range(1, 7)]}
T = pd.read_csv("D:/NEW60/_data/N03/cc/r0_tolerances_alltags.csv", dtype={"version": str})
COM = sorted(set(T[T.version == "21.03"].tag) & set(T[T.version == "22.04"].tag))
step = T.set_index(["version", "tag"]).step
dfs = [pd.read_parquet(PQ / f"{v}_{n}.parquet", columns=COM) for v, ns in TR.items() for n in ns]
rows = []
for t in COM:
    dv = []
    for d in dfs:
        x = pd.Series(d[t].values.astype(np.float64))
        med = x.rolling(600, min_periods=600).median().shift(300)
        dv.append((x - med).abs().dropna().values)
    q = float(np.quantile(np.concatenate(dv), 0.995)); st = max(step[("21.03", t)], step[("22.04", t)])
    rows.append(dict(tag=t, q995_pooled=q, step=st, tol_pooled=max(q, st)))
pd.DataFrame(rows).to_csv(OUT / "tol_pooled.csv", index=False); print("ok", len(rows))
