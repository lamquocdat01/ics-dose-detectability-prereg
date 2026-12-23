"""N03 P2t - select runs within cells, 300 healthy segments and 5 SpMagnitude100 runs (TEP appendix section T2; P2t_A3_DECISION section 2).
Reads metadata only: group tree, seed attribute, idv_init, time_info and the time column. Does NOT read measurement columns.
  python l1t_select.py   -> l1t/SELECTION_HEALTHY.csv, SELECTION_CELLS.csv, SELECTION_EXT.csv, SELECTION_COUNTS.json
The pipeline calls select() again and requires the result to match the three hashed tables."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import h5py

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from l1t_config import *          # noqa: E402,F401
import l1t_layout as LY           # noqa: E402

SEL_FILES = {"cells": "SELECTION_CELLS.csv", "healthy": "SELECTION_HEALTHY.csv", "ext": "SELECTION_EXT.csv"}


def select(h5, inv, pl):
    jt = LY.time_col(pl)
    fc = inv[(inv.kind == "fault") & (inv.status == "completed")].sort_values(["idv", "mag", "run"])
    # ---- runs within a cell: first 20 by Run number (the real file numbers runs consecutively from 1, so Run 1-20)
    F = fc[fc.run < H_FIRST_RUN].groupby(["idv", "mag"], group_keys=False).head(R_RUN).reset_index(drop=True)
    on = [LY.onset_of(h5, r.path, r.idv, r.mag, jt) for r in F.itertuples()]
    F["i0"], F["onset_hour"], F["t_first"] = [x[0] for x in on], [x[1] for x in on], [x[2] for x in on]
    used = set(F.seed)
    # ---- healthy segments: round-robin over cells, each pass takes the smallest unexamined Run that meets the rules; if rejected, examine the next Run immediately
    cells = [(k, m) for k in range(1, 29) for m in MAGS]
    pool = {c: list(g.itertuples()) for c, g in fc[(fc.run >= H_FIRST_RUN) & ~fc.path.isin(F.path)].groupby(["idv", "mag"])}
    cnt = dict(pool=int(sum(len(v) for v in pool.values())), cells_with_pool=len(pool), examined=0, rej_seed_in_cells=0,
               rej_seed_in_healthy=0, rej_seed_missing=0, rej_onset=0, rej_short=0)
    rows, seen = [], set()
    while len(rows) < H_N and any(pool.values()):
        for c in cells:
            while pool.get(c) and len(rows) < H_N:
                r = pool[c].pop(0); cnt["examined"] += 1
                if r.seed < 0: cnt["rej_seed_missing"] += 1; continue
                if r.seed in used: cnt["rej_seed_in_cells"] += 1; continue
                if r.seed in seen: cnt["rej_seed_in_healthy"] += 1; continue
                i0, hr, t0 = LY.onset_of(h5, r.path, r.idv, r.mag, jt)
                if abs(hr - H_ONSET_HOUR) > LY.T_EPS: cnt["rej_onset"] += 1; continue
                a, b = H_HEAD, i0 - H_TAIL
                if b - a < H_MIN_LEN: cnt["rej_short"] += 1; continue
                seen.add(r.seed); o = len(rows) + 1
                rows.append(dict(order=o, role="train" if o <= H_TRAIN else "A" if o <= H_TRAIN + H_A else "B", path=r.path,
                                 idv=r.idv, mag=r.mag, run=r.run, seed=r.seed, n_rows=r.n_rows, t_first=t0, i0=i0, a=a, b=b, L=b - a))
                break
    H = pd.DataFrame(rows)
    # ---- external control: one group per seed, first group by (SP, tRamp)
    E = inv[inv.kind == "ext"].sort_values("run").drop_duplicates("seed").reset_index(drop=True)
    cnt.update(selected=len(H), train=int((H.role == "train").sum()), A=int((H.role == "A").sum()), B=int((H.role == "B").sum()),
               min_len=int(H.L.min()), max_len=int(H.L.max()), cell_runs=len(F), cells=int(F.groupby(["idv", "mag"]).ngroups),
               cell_runs_onset_not_30=int((np.abs(F.onset_hour - H_ONSET_HOUR) > LY.T_EPS).sum()),
               i0_by_rows={f"{a}->{b}": int(n) for (a, b), n in pd.concat([F, H]).groupby(["n_rows", "i0"]).size().items()},
               ext_groups=int((inv.kind == "ext").sum()), ext_seeds=len(E))
    cols = ["path", "idv", "mag", "run", "seed", "n_rows", "t_first", "onset_hour", "i0"]
    return F[cols], H, E[["path", "run", "seed", "n_rows"]], cnt


def main():
    with h5py.File(TEP_DIR / H5_NAME, "r") as h5:
        inv = LY.inventory(h5); pl, _ = LY.labels(h5)
        F, H, E, cnt = select(h5, inv, pl)
    for k, d in (("cells", F), ("healthy", H), ("ext", E)):
        d.to_csv(L1T / SEL_FILES[k], index=False, lineterminator="\n")
    json.dump(cnt, open(L1T / "SELECTION_COUNTS.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(cnt, indent=1, ensure_ascii=False))
    print(E.to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
