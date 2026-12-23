"""N03 P2t A4 - TEP pipeline rehearsal ONLY on synthetic data, built with the actual group tree (H5_TREE.txt):
28 faults x 4 levels, level 100 % is 2,001 samples long (from hour 0), other levels 2,000 (from hour 0.05), IDV6 level 100 all emergency-stopped, real column labels
(with duplicate names), idv_init 3 x 28, time_info, seed, 60 SpMagnitude100 groups with 5 seeds. 4 traps planted to test the healthy-segment selection rules.
  python l1t_rehearsal.py correct        -> 'effect' case (deviation grows with magnitude) and 'null' case (no effect), 20 runs per cell,
                                            seed 3 (T18); compared with oracle labels computed from the planted amplitudes (P2t_A3_DECISION section 6)
  python l1t_rehearsal.py timing <rpc>   -> one 'effect' case with rpc runs per cell (20 = real-run scale); measures time, RAM
Writes to l1t/rehearsal/. Does not read the real TEP file: column labels are copied below."""
import sys, json, time, subprocess, shutil, ctypes, threading
from pathlib import Path
import numpy as np
import h5py
import pandas as pd
from scipy.signal import lfilter

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from l1t_config import L1T, MAGS, TEP_DIR, N_PERM, SEED_TEST  # noqa: E402
import l1t_lib as TL                       # noqa: E402

OUT = L1T / "rehearsal"
LABELS = ["Time", "A Feed", "D Feed", "E Feed", "A and C Feed", "Recycle Flow", "Reactor Feed Rate", "Reactor Pressure", "Reactor Level",
          "Reactor Temperature", "Purge Rate", "Product Sep Temp", "Product Sep Level", "Product Sep Pressure", "Product Sep Underflow",
          "Stripper Level", "Stripper Pressure", "Stripper Underflow", "Stripper Temp", "Stripper Steam Flow", "Compressor Work",
          "Reactor Coolant Temp", "Separator Coolant Temp", "Component A to Reactor", "Component B to Reactor", "Component C to Reactor",
          "Component D to Reactor", "Component E to Reactor", "Component F to Reactor", "Component A in Purge", "Component B in Purge",
          "Component C in Purge", "Component D in Purge", "Component E in Purge", "Component F in Purge", "Component G in Purge",
          "Component H in Purge", "Component D in Product", "Component E in Product", "Component F in Product", "Component G in Product",
          "Component H in Product", "D feed", "E Feed", "A Feed", "A and C Feed", "Recycle", "Purge", "Separator", "Stripper", "Steam",
          "Reactor Coolant", "Condenser Coolant", "Agitator"]
D = len(LABELS) - 1
T = np.arange(2001) * 0.05          # common time grid, hour 0 to 100
I30 = 600                           # position of hour 30 on the common grid
RPC, SEED = 20, 3                   # real-run scale; seed predetermined in T18
EXPECT = dict(rej_seed_in_cells=1, rej_seed_in_healthy=1, rej_onset=1, duplicates=1)


def amp_of(k):
    """planted amplitude at level 100 % of fault k: 0.55 to 4.6 noise units"""
    return 0.4 + 0.15 * k


def simulate(rng, mix):
    x = lfilter([1.0], [1.0, -0.8], rng.standard_normal((2001, D)) @ mix, axis=0)
    x[:, -1] = 50.0                 # one constant tag (like a manually set valve)
    return x


def write_run(h, path, x, mag, idv, hour, seed):
    g = h.create_group(path); g.attrs["seed"] = np.array([float(seed)])
    a = 0 if mag == 100 and idv else 1
    g["processdata"] = np.c_[T, x][a:]
    V = np.zeros((3, 28))
    if idv: V[1, idv - 1] = mag / 100; V[2, idv - 1] = hour
    g["idv_init"] = V
    g["time_info"] = np.array([[0.0, 100.0, 0.05, 0.0005, 70.0]])


def build(fp, case, rpc=6, n_pool=4, seed=1):
    rng = np.random.default_rng(seed)
    mix = np.eye(D) + 0.2 * rng.standard_normal((D, D)) / np.sqrt(D / 20)
    base = "/Mode1/SingleFault/{st}/IDV{k}/Mode1_IDVInfo_{k}_{m}/Run{n}"
    sd = 1000; twin = None
    with h5py.File(fp, "w") as h:
        h["Processdata_Labels"] = np.array([s.encode() for s in LABELS], dtype=h5py.string_dtype())
        h["Additional_Meas_Labels"] = np.array([b"Time", b"XMEAS(42)"], dtype=h5py.string_dtype())
        for k in range(1, 29):
            tags = rng.choice(D - 1, 3, replace=False); amp = amp_of(k)
            for m in MAGS:
                for n in list(range(1, rpc + 1)) + list(range(21, 21 + n_pool)):
                    sd += 1; s = sd; hour = 30.0; x = simulate(rng, mix)
                    st = "SimulationStopped" if (k, m) == (6, 100) else "SimulationCompleted"
                    if (k, m, n) == (2, 25, 21): s = 1001                           # trap 1: seed identical to Run 1 of IDV1 level 25
                    if (k, m, n) == (3, 25, 21): s = seed_1_50                       # trap 2: seed identical to a previously chosen healthy segment
                    if (k, m, n) == (1, 50, 21): seed_1_50 = s
                    if (k, m, n) == (4, 75, 21): hour = 20.0                         # trap 3: onset other than hour 30
                    if (k, m, n) == (5, 25, 21): twin = x.copy()
                    if (k, m, n) == (5, 100, 21): x[:I30] = twin[:I30]               # trap 4: identical segment, different seed, different file length
                    if case == "effect":
                        x[int(hour * 20):, tags] += amp * m / 100 * 3.0
                    write_run(h, base.format(st=st, k=k, m=m, n=n), x, m, k, hour, s)
        ext = [simulate(rng, mix) for _ in range(5)]
        for sp in range(1, 13):
            for i in range(5):
                write_run(h, f"/Mode1/SpVariation/SimulationCompleted/SP{sp}/tRamp_{i * 10}/SpMagnitude100", ext[i], 100, 0, 0, 3010000 + i)


class RamWatch:
    """Lowest free RAM of the machine during the run (GlobalMemoryStatusEx)."""
    class S(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in "abcdefg"]

    def __enter__(s):
        s.lo, s.stop = 1e9, False
        s.start = s.read(); s.th = threading.Thread(target=s.loop, daemon=True); s.th.start(); return s

    def read(s):
        m = s.S(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.b / 2 ** 30

    def loop(s):
        while not s.stop: s.lo = min(s.lo, s.read()); time.sleep(0.5)

    def __exit__(s, *a): s.stop = True; s.th.join()


def run_pipe(case, fp, extra=()):
    od = OUT / f"case_{case}"
    shutil.rmtree(od, ignore_errors=True); shutil.rmtree(TEP_DIR / "rehearsal_work" / od.name, ignore_errors=True)
    if (od / "run.log").exists(): (od / "run.log").unlink()
    t0 = time.time()
    r = subprocess.run([sys.executable, str(CODE / "l1t_pipeline.py"), "--rehearsal", str(od), "--h5", str(fp), *extra],
                       cwd=str(CODE), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (OUT / f"case_{case}_stdout.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-5000:], encoding="utf-8")
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-3000:]); sys.exit(f"pipeline lỗi ở ca {case}")
    return json.load(open(od / "gates.json", encoding="utf-8")), time.time() - t0, od


def oracle(od, g):
    """R1, R2 labels when detection rate and dose are replaced by the actual planted amplitudes, on the same cells of faults having all 4 levels."""
    C = pd.read_csv(od / "cells_main.csv"); f4 = sorted(int(k) for k in g["R2"]["per_fault"])
    C["truth"] = C.idv.map(amp_of) * C.mag / 100
    rho, p1, per = TL.r_test(C, "truth", f4, np.random.default_rng(SEED_TEST), N_PERM)
    _, p2, _ = TL.r_test(C, "truth", f4, np.random.default_rng(SEED_TEST + 100), N_PERM)
    S = C[C.idv.isin(f4)]
    return dict(rho=rho, p1=p1, p2=p2, R1=TL.label_r(rho, p1, sum(v > 0 for v in per.values()) > len(per) / 2, 0.50),
                R2=TL.label_r(rho, p2, True, 0.60), spearman_dose_truth=TL.spearman(S.log2D_med.values, S.truth.values), n_cells=len(S))


def correct():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(runs_per_cell=RPC, seed=SEED)
    for case in ("effect", "null"):
        fp = TEP_DIR / f"synthetic_{case}.h5"
        build(fp, case, rpc=RPC, seed=SEED)
        with RamWatch() as w:
            g, secs, od = run_pipe(case + "20", fp)
        c = g["G0_T"]["selection"]
        traps = {k: c[k] for k in EXPECT if k in c}
        traps["duplicates"] = open(od / "healthy_duplicates.csv", encoding="utf-8").read().count("\n") - 1
        res[case] = dict(G0=g["G0_T"]["label"], R1=g["R1"]["label"], R1_rho=g["R1"]["rho"], R2=g["R2"]["label"], R2_rho=g["R2"]["rho"],
                         R2b_rho=g["R2b"]["rho"], R4=g["R4"]["label"], outcome=g["outcome_row"], n_cells=g["G0_T"]["n_cells"],
                         n_faults4=g["G0_T"]["n_faults_4levels"], ctrl=g["G0_T"]["ctrl_med"], pseudo_pos=g["G0_T"]["pseudo_pos"],
                         pseudo_det=g["G0_T"]["pseudo_det"], healthy=g["G0_T"]["n_healthy"], i0_by_rows=c["i0_by_rows"], traps=traps,
                         traps_ok=traps == EXPECT, s6=g["s6_external_control"]["all"], detectors=len(g["detectors_ok"]),
                         seconds=round(secs, 1), ram_free_min_gb=round(w.lo, 1))
        if case == "effect": res["oracle"] = oracle(od, g)
        json.dump(res, open(OUT / "rehearsal_correct_rpc20.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
        fp.unlink()
    e, n, o = res["effect"], res["null"], res["oracle"]
    res["criteria"] = {
        "null: R1 và R2 TRƯỢT": n["R1"] == "TRƯỢT" and n["R2"] == "TRƯỢT",
        "effect: nhãn R1, R2 trùng oracle": e["R1"] == o["R1"] and e["R2"] == o["R2"],
        "Spearman liều - biên độ thật >= 0,85": o["spearman_dose_truth"] >= 0.85,
        "rho R2 >= rho oracle - 0,10": e["R2_rho"] >= o["rho"] - 0.10,
        "bẫy chọn đoạn đúng và đủ 14 detector ở cả hai ca": all(x["traps_ok"] and x["detectors"] == 14 for x in (e, n))}
    res["verdict"] = "ĐẠT" if all(res["criteria"].values()) else "KHÔNG ĐẠT"
    json.dump(res, open(OUT / "rehearsal_correct_rpc20.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))


def timing(rpc):
    OUT.mkdir(parents=True, exist_ok=True)
    fp = TEP_DIR / "work_rehearsal_timing.h5"
    build(fp, "effect", rpc=rpc, seed=2)
    with RamWatch() as w:
        g, secs, od = run_pipe("timing", fp)
    det = json.load(open(od / "detectors.json", encoding="utf-8"))
    out = dict(runs_per_cell=rpc, seconds_total=round(secs, 1), ram_free_start_gb=round(w.start, 1), ram_free_min_gb=round(w.lo, 1),
               det_wall={k: v.get("wall_seconds") for k, v in det.items()}, status={k: v.get("status") for k, v in det.items()},
               G0=g["G0_T"]["label"], R1=g["R1"]["label"], R2=g["R2"]["label"])
    json.dump(out, open(OUT / f"rehearsal_timing_rpc{rpc}_tree.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    fp.unlink(); shutil.rmtree(TEP_DIR / "rehearsal_work" / od.name, ignore_errors=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1] == "correct": correct()
    else: timing(int(sys.argv[2]))
