"""N03 P2t - HDF5 loader (the "loading" part per PREREG section 11: only this part may be edited before the "R1" line).
Actual group tree (H5_TREE.txt): /Mode1/SingleFault/<SimulationCompleted|SimulationStopped>/IDV<k>/Mode1_IDVInfo_<k>_<m>/Run<n>/
{processdata, additional_meas, economic_data, idv_init, setpoint_init, time_info}; group attributes include 'seed'.
No separate healthy branch: healthy segments are chosen by l1t_select.py. /Mode1/SpVariation/.../SpMagnitude100 = external control (cell s6)."""
import re
import numpy as np
import pandas as pd

RUN_DATA = "processdata"
EXTRA_DATA = "additional_meas"
IDV_INIT = "idv_init"
T_EPS = 1e-6          # hours; tolerance when comparing time points (step 0.05 hour)
RE_FAULT = re.compile(r"/SingleFault/(SimulationCompleted|SimulationStopped)/IDV(\d+)/[^/]*IDVInfo_(\d+)_(\d+)/Run(\d+)$")
RE_EXT = re.compile(r"/SpVariation/SimulationCompleted/SP(\d+)/tRamp_(\d+)/SpMagnitude100$")


class FormatError(SystemExit):
    pass


def inventory(h5):
    """All run groups (groups with a processdata dataset) -> DataFrame: path, kind, status, idv, mag, run, n_rows, n_cols, seed."""
    rows = []

    def visit(name, obj):
        if hasattr(obj, "keys") and RUN_DATA in obj:
            p = "/" + name
            ds = obj[RUN_DATA]
            r = dict(path=p, n_rows=int(ds.shape[0]), n_cols=int(ds.shape[1]) if ds.ndim > 1 else 1,
                     seed=int(np.ravel(obj.attrs["seed"])[0]) if "seed" in obj.attrs else -1)
            m = RE_FAULT.search(p); h = RE_EXT.search(p)
            if m:
                r.update(kind="fault", status="completed" if m.group(1) == "SimulationCompleted" else "stopped",
                         idv=int(m.group(2)), mag=int(m.group(4)), run=int(m.group(5)))
                if int(m.group(3)) != r["idv"]:
                    raise FormatError(f"IDV không khớp tên nhóm: {p}")
            elif h:
                r.update(kind="ext", status="completed", idv=0, mag=100, run=int(h.group(1)) * 100 + int(h.group(2)))
            else:
                r.update(kind="other", status="", idv=-1, mag=-1, run=-1)
            rows.append(r)
    h5.visititems(visit)
    if not rows:
        raise FormatError("không thấy nhóm nào có processdata")
    return pd.DataFrame(rows)


def labels(h5):
    """Column names: Processdata_Labels, Additional_Meas_Labels at the file root."""
    def dec(a):
        out = []
        for x in np.asarray(a).ravel():
            out.append(x.decode("utf-8", "replace").strip() if isinstance(x, (bytes, np.bytes_)) else str(x).strip())
        return out
    pl = dec(h5["Processdata_Labels"][()]) if "Processdata_Labels" in h5 else None
    al = dec(h5["Additional_Meas_Labels"][()]) if "Additional_Meas_Labels" in h5 else None
    return pl, al


TIME_LABELS = {"time", "Time", "TIME", "t"}


def tag_names(pl, n_cols):
    """Unique column names. The real file has 'A Feed', 'E Feed', 'A and C Feed' twice (measurement and valve); repeated names get the column index appended."""
    names = list(pl) if pl and len(pl) == n_cols else [f"pd{j}" for j in range(n_cols)]
    return [n if names.count(n) == 1 else f"{n} #{j}" for j, n in enumerate(names)]


def read_run(h5, path, pl, use_extra=False, al=None, a=0, b=None):
    """Array (n, k) float64 of the tags (time column dropped) for rows a up to before b, and the list of tag names."""
    X = np.asarray(h5[path][RUN_DATA][a:b], dtype=np.float64)
    names = tag_names(pl, X.shape[1])
    keep = [j for j, n in enumerate(names) if n not in TIME_LABELS]
    X, names = X[:, keep], [names[j] for j in keep]
    if use_extra and EXTRA_DATA in h5[path]:
        E = np.asarray(h5[path][EXTRA_DATA][a:b], dtype=np.float64)
        if E.shape[0] == X.shape[0]:
            en = tag_names(al, E.shape[1])
            keepe = [j for j, n in enumerate(en) if n not in TIME_LABELS]
            X = np.hstack([X, E[:, keepe]]); names += [f"am_{en[j]}" for j in keepe]
    return X, names


def time_col(pl):
    """Index of the processdata time column. There must be exactly one such column, otherwise stop."""
    j = [i for i, n in enumerate(pl or []) if n in TIME_LABELS]
    if len(j) != 1:
        raise FormatError(f"cột thời gian không xác định: {j}")
    return j[0]


def onset_of(h5, path, idv, mag, jt):
    """(i0, onset hour, hour of the first sample). Reads only idv_init, time_info and ONE time column (column jt of processdata).
    idv_init has shape 3 x 28: row 0 = initial level, row 1 = fault level (0.25 to 1), row 2 = switch-on hour.
    i0 = first sample whose time >= switch-on hour."""
    g = h5[path]
    V = np.asarray(g[IDV_INIT][()], float)
    if V.shape != (3, 28):
        raise FormatError(f"idv_init cỡ {V.shape}: {path}")
    k = idv - 1
    if np.any(np.delete(V, k, axis=1) != 0) or V[0, k] != 0 or abs(V[1, k] - mag / 100) > 1e-9:
        raise FormatError(f"idv_init không khớp tên nhóm: {path}")
    t = np.asarray(g[RUN_DATA][:, jt], float)
    step = float(np.ravel(g["time_info"][()])[2])
    if np.abs(np.diff(t) - step).max() > T_EPS:
        raise FormatError(f"nhịp thời gian không đều: {path}")
    w = np.where(t >= V[2, k] - T_EPS)[0]
    if not len(w):
        raise FormatError(f"khởi phát nằm ngoài lần chạy: {path}")
    return int(w[0]), float(V[2, k]), float(t[0])
