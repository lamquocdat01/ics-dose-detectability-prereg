"""N03 P2t - one TEP Mode 1 run per l1t/PREREG_APPENDIX_TEP.md.
Real run:    python l1t_pipeline.py
Rehearsal:   python l1t_pipeline.py --rehearsal <out_dir> --h5 <synthetic.h5> [--dets range,zmax,...]
The real run refuses to start if: appendix hash or code hash mismatches; l1t/NOVELTY_CHECK.md is missing; l1t/run_tep/gates.json already exists.
Print order: G0-T -> R1 -> R2 -> R3 -> R1s -> R2b -> R4 -> sensitivity cells."""
import sys, json, time, argparse, subprocess, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import h5py
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from l1t_lib import *            # noqa: E402,F401
import l1t_lib as TL             # noqa: E402
import l1t_layout as LY          # noqa: E402
import l1t_select as SL          # noqa: E402

CODE_FILES = ["l1t_config.py", "l1t_layout.py", "l1t_lib.py", "l1t_pipeline.py", "l1t_detworker.py", "l1t_select.py",
              "l1_lib.py", "l1_tests.py", "l1p_lib.py", "l1p_config.py", "cc_lib.py", "cc_r0_rebuild.py", "n03_common.py",
              "b3_compute.py", "lam.py", "s0b_lib.py", "s0b_s3.py", "cc_2_burst.py", "cc_3_session.py"]
N10_FILES = [r"D:\NEW60\02 Working\N10_ICS-attack-label-audit\code\p2007_detectors.py",
             r"D:\NEW60\02 Working\N10_ICS-attack-label-audit\code\p2007_common.py"]
GROUPS = {"bước (IDV1-7)": range(1, 8), "biến thiên ngẫu nhiên (IDV8-12)": range(8, 13), "trôi chậm (IDV13)": [13],
          "kẹt van (IDV14-15)": [14, 15], "chưa rõ (IDV16-20)": range(16, 21), "Bathelt (IDV21-28, loại UNVERIFIED)": range(21, 29)}
RANDOM_VAR = set(range(8, 13))


class Log:
    def __init__(s, p):
        s.f = open(p, "a", encoding="utf-8")

    def __call__(s, *a):
        msg = " ".join(str(x) for x in a)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True); s.f.write(line + "\n"); s.f.flush()


def check_hashes(log):
    ah = (L1T / "APPENDIX_HASH.txt").read_text(encoding="utf-8").split()[0]
    if sha256_file(L1T / "PREREG_APPENDIX_TEP.md") != ah: sys.exit("băm phụ lục không khớp")
    lines = [l.split() for l in (L1T / "CODE_HASHES.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    want = {Path(" ".join(x[1:])).name if len(x) > 1 else "": x[0] for x in lines}
    for f in CODE_FILES + N10_FILES:
        p = Path(f) if Path(f).is_absolute() else CODE / f
        if want.get(p.name) != sha256_file(p): sys.exit(f"băm mã không khớp: {p.name}")
    for f in SL.SEL_FILES.values():
        if want.get(f) != sha256_file(L1T / f): sys.exit(f"băm bảng chọn không khớp: {f}")
    if not (L1T / "NOVELTY_CHECK.md").exists(): sys.exit("thiếu l1t/NOVELTY_CHECK.md (B0 ii)")
    log("[B0] băm phụ lục và", len(CODE_FILES) + len(N10_FILES), "file mã,", len(SL.SEL_FILES), "bảng chọn khớp; NOVELTY_CHECK.md có")


# ------------------------------------------------------------------------------------------------ run selection
def select_runs(h5, inv, pl, out, reh, log):
    """Re-select via l1t_select.select; the real run requires byte-identical match with the three hashed SELECTION_*.csv tables."""
    F, H, E, cnt = SL.select(h5, inv, pl)
    for k, d in (("cells", F), ("healthy", H), ("ext", E)):
        f = SL.SEL_FILES[k]; d.to_csv(out / f, index=False, lineterminator="\n")
        if not reh and sha256_file(out / f) != sha256_file(L1T / f): sys.exit(f"bảng chọn khác bản đã băm: {f}")
    stopped = inv[(inv.kind == "fault") & (inv.status == "stopped")].groupby(["idv", "mag"]).size().rename("n_stopped")
    completed_all = inv[(inv.kind == "fault") & (inv.status == "completed")].groupby(["idv", "mag"]).size().rename("n_completed_all")
    log(f"[chọn] đoạn lành {len(H)} (train {cnt['train']}, A {cnt['A']}, B {cnt['B']}; dài {cnt['min_len']}-{cnt['max_len']} mẫu); xét {cnt['examined']}, "
        f"loại: seed trùng ô {cnt['rej_seed_in_cells']}, seed trùng đoạn lành {cnt['rej_seed_in_healthy']}, khởi phát khác giờ 30 {cnt['rej_onset']}, "
        f"ngắn {cnt['rej_short']}, thiếu seed {cnt['rej_seed_missing']}; lỗi chọn {len(F)} lần chạy ở {cnt['cells']} ô; đối chứng ngoài {len(E)}; "
        f"dừng khẩn tổng {int(stopped.sum()) if len(stopped) else 0}")
    return F, H, E, cnt, stopped, completed_all


def seg_hash(X, r):
    """Hash healthy segments on a common time grid (hour 2.05 to 29.90): runs of 2,001 samples start at hour 0 and are thus offset by one row."""
    lo = int(round((0.05 * (H_HEAD + 1) - r.t_first) * SAMPLES_PER_HOUR)) - r.a
    hi = int(round((H_ONSET_HOUR - 0.1 - r.t_first) * SAMPLES_PER_HOUR)) - r.a + 1
    return hashlib.sha256(np.ascontiguousarray(X[max(lo, 0):hi]).tobytes()).hexdigest()


def guard_val_fragment(trX):
    """worker() splits 80/20 on the concatenated series. If the val fragment of a cut segment is shorter than the detector window, fill_head fails.
    Drop samples one by one from the end of the last train segment until that fragment is 0 or >= H_VAL_FRAG samples. Returns the number of samples dropped."""
    L = [len(x) for x in trX]; k = 0
    while True:
        L2 = L[:-1] + [L[-1] - k]; e = np.cumsum(L2); c = int(0.8 * e[-1])
        frag = int(e[np.searchsorted(e, c, side="right")] - c)
        start = int(np.r_[0, e][np.searchsorted(e, c, side="right")])
        if start == c or frag >= H_VAL_FRAG: break
        k += 1
    if k: trX[-1] = trX[-1][:-k]
    return k


def rname(row):
    return f"f{int(row.idv):02d}_{int(row.mag):03d}_r{int(row.run):04d}"


# ------------------------------------------------------------------------------------------------ pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal"); ap.add_argument("--h5"); ap.add_argument("--dets"); ap.add_argument("--use-extra", action="store_true")
    a = ap.parse_args()
    reh = a.rehearsal is not None
    out = Path(a.rehearsal) if reh else RUN_DIR
    out.mkdir(parents=True, exist_ok=True)
    if not reh and (out / "gates.json").exists(): sys.exit("gates.json đã có: lượt đã chạy (PREREG mục 13)")
    work = (TEP_DIR / "rehearsal_work" / out.name) if reh else WORK
    work.mkdir(parents=True, exist_ok=True)
    log = Log(out / "run.log")
    log("=" * 20, "l1t_pipeline", "REHEARSAL" if reh else "LƯỢT THẬT", "=" * 20)
    if not reh: check_hashes(log)
    fp = Path(a.h5) if a.h5 else TEP_DIR / H5_NAME
    dets = a.dets.split(",") if a.dets else list(DETECTORS)
    t_all = time.time()

    with h5py.File(fp, "r") as h5:
        inv = LY.inventory(h5)
        inv.to_csv(out / "inventory.csv", index=False)
        pl, al = LY.labels(h5)
        F, H, E, cnt, stopped, completed_all = select_runs(h5, inv, pl, out, reh, log)
        # ---- healthy segments: read, check for exact duplicates (keep the first segment)
        segX, seen, dup = {}, {}, []
        for r in H.itertuples():
            X, names = LY.read_run(h5, r.path, pl, a.use_extra, al, r.a, r.b)
            hh = seg_hash(X, r); nm = f"h{r.order:04d}"
            if hh in seen: dup.append(dict(name=nm, same_as=seen[hh], path=r.path)); continue
            seen[hh] = nm; segX[nm] = X
        HK = H.assign(name=[f"h{o:04d}" for o in H.order]); HK = HK[HK.name.isin(segX)].reset_index(drop=True)
        pd.DataFrame(dup, columns=["name", "same_as", "path"]).to_csv(out / "healthy_duplicates.csv", index=False)
        nH, dup_share, min_len = len(HK), len(dup) / len(H), int(HK.L.min())
        rolesN = {k: HK[HK.role == k].name.tolist() for k in ("train", "A", "B")}
        nh = len(rolesN["train"])
        log(f"[kiểm trùng] {len(dup)}/{len(H)} đoạn trùng hệt bị bỏ; còn train {nh}, A {len(rolesN['A'])}, B {len(rolesN['B'])}")
        # ---- train: tol
        trX = [segX[n] for n in rolesN["train"]]
        ntrim = guard_val_fragment(trX)
        log(f"[train] {sum(map(len, trX))} mẫu; bỏ {ntrim} mẫu cuối để mảnh val không ngắn hơn {H_VAL_FRAG}")
        tol = {"main": TL.tol_table(trX, names, TOL_WIN, TOL_SHIFT), "hai": TL.tol_table(trX, names, HAI_TOL_WIN, HAI_TOL_SHIFT)}
        tol["main"].to_csv(out / "tol_main.csv", index=False); tol["hai"].to_csv(out / "tol_hai.csv", index=False)
        log(f"[tol] {len(names)} tag; tol_main hữu hạn {int(np.isfinite(tol['main'].q995).sum())}")
        pq = work / "pq"; pq.mkdir(exist_ok=True)
        meta = []
        for nm, X in zip(rolesN["train"], trX):
            pd.DataFrame(X, columns=names).to_parquet(pq / f"{VER}_{nm}.parquet", index=False)
            meta.append(dict(name=nm, role="train", idv=0, mag=0, run=int(nm[1:]), L=len(X), onset=-1, off=0))
        del trX
        # ---- pseudo-labels: positions predetermined by seed
        rng = np.random.default_rng(SEED_PSEUDO)
        lenA = {n: len(segX[n]) for n in rolesN["A"]}; lenB = {n: len(segX[n]) for n in rolesN["B"]}
        lo_main = BASE_N + BASE_GAP
        PS = {"A": TL.draw_pseudo(lenA, N_PSEUDO, rng, lo_main, W_SENS), "A_hai": TL.draw_pseudo(lenA, N_PSEUDO, rng, HAI_BASE_LO, W_MAIN)}
        pseudo_rows = []
        for setn in ("A", "B"):
            for nm in rolesN[setn]:
                X = segX[nm]
                pd.DataFrame(X, columns=names).to_parquet(pq / f"{VER}_{nm}.parquet", index=False)
                meta.append(dict(name=nm, role=setn, idv=0, mag=0, run=int(nm[1:]), L=len(X), onset=-1, off=0))
                for key in ((setn, setn + "_hai") if setn == "A" else ()):      # set B used only for control
                    for j, (k, p) in enumerate(PS[key]):
                        if k != nm: continue
                        row = dict(set=key, j=j, name=nm, p=p, L=len(X))
                        for cell in (["s3_hai_samples"] if key.endswith("_hai") else ["main", "s1_W100", "s2_whole"]):
                            c = TL.CELLS_DOSE[cell]
                            row["R_" + cell] = TL.raw_R(X, p, tol[c["tol"]].tol_T.values, TL.w_end(cell, p, len(X)), c["base_lo"], c["base_hi"])
                        pseudo_rows.append(row)
        PSD = pd.DataFrame(pseudo_rows)
        CTL = [(n, lenB[n]) for n in rolesN["B"]]          # control: one window in the middle of each B segment
        del segX
        # ---- external control: 5 SpMagnitude100 runs, first 40 samples dropped (cell s6, descriptive)
        lenE = {f"e{r.run:04d}": r.n_rows for r in E.itertuples()}
        PE = TL.draw_pseudo(lenE, N_EXT, np.random.default_rng(SEED_PSEUDO), H_HEAD + BASE_N + BASE_GAP, W_MAIN)
        ext_rows = []
        for r in E.itertuples():
            nm = f"e{r.run:04d}"; X, _ = LY.read_run(h5, r.path, pl, a.use_extra, al)
            pd.DataFrame(X[H_HEAD:], columns=names).to_parquet(pq / f"{VER}_{nm}.parquet", index=False)
            meta.append(dict(name=nm, role="ext", idv=0, mag=100, run=r.run, L=len(X), onset=-1, off=H_HEAD))
            for j, (k, p) in enumerate(PE):
                if k == nm:
                    ext_rows.append(dict(j=j, name=nm, p=p, L=len(X), R_main=TL.raw_R(X, p, tol["main"].tol_T.values, p + W_MAIN, BASE_N + BASE_GAP, BASE_GAP)))
        EXT = pd.DataFrame(ext_rows)
        # ---- faults: onset time, dose, parquet cut from onset - 60
        runs_rows = []
        for r in F.itertuples():
            nm = rname(r)
            X, _ = LY.read_run(h5, r.path, pl, a.use_extra, al)
            o = int(r.i0)
            row = dict(name=nm, idv=r.idv, mag=r.mag, run=r.run, L=len(X), onset=o, excluded="")
            if o < BASE_N + BASE_GAP or o + W_MAIN > len(X):
                row["excluded"] = "trước khởi phát < 21 mẫu hoặc sau khởi phát < 20 mẫu"
            for cell, c in TL.CELLS_DOSE.items():
                row["R_" + cell] = TL.raw_R(X, o, tol[c["tol"]].tol_T.values, TL.w_end(cell, o, len(X)), c["base_lo"], c["base_hi"])
            off = max(0, o - 60)
            pd.DataFrame(X[off:], columns=names).to_parquet(pq / f"{VER}_{nm}.parquet", index=False)
            meta.append(dict(name=nm, role="fault", idv=r.idv, mag=r.mag, run=r.run, L=len(X), onset=o, off=off))
            runs_rows.append(row)
        RUNS = pd.DataFrame(runs_rows)
    META = pd.DataFrame(meta)
    META.to_csv(out / "runs_meta.csv", index=False)
    log(f"[nạp] xong {len(META)} lần chạy ({time.time() - t_all:.0f} s); lỗi bị loại vì mốc: {int((RUNS.excluded != '').sum())}")

    # ---- detector
    train_names = META[META.role == "train"].name.tolist()
    test_names = META[META.role != "train"].name.tolist()
    lists = work / "lists.json"; json.dump(dict(train=train_names, test=test_names), open(lists, "w", encoding="utf-8"))
    sc = work / "scores"; sc.mkdir(exist_ok=True)
    detres = {}
    for det in dets:
        pj, pp = sc / f"{VER}_{det}.json", sc / f"{VER}_{det}.parquet"
        if pj.exists() and (pp.exists() or json.load(open(pj, encoding="utf-8")).get("status") != "ok"):
            detres[det] = json.load(open(pj, encoding="utf-8")); log(f"[det] {det}: đã có, dùng lại"); continue
        t0 = time.time()
        cmd = [sys.executable, str(CODE / "l1t_detworker.py"), VER, det, str(pq), str(sc), str(lists)]
        try:
            rr = subprocess.run(cmd, cwd=str(CODE), timeout=DET_TIME_LIMIT_S, capture_output=True, text=True, encoding="utf-8", errors="replace")
            wall = time.time() - t0
            if rr.returncode == 0 and pp.exists():
                m = json.load(open(pj, encoding="utf-8")); m["wall_seconds"] = round(wall, 1)
            else:
                m = dict(detector=det, status="fail", wall_seconds=round(wall, 1), error=(rr.stderr or "")[-800:])
        except subprocess.TimeoutExpired:
            m = dict(detector=det, status="dropped_over_2400s", wall_seconds=DET_TIME_LIMIT_S)
            if pp.exists(): pp.unlink()
        json.dump(m, open(pj, "w", encoding="utf-8"), indent=1); detres[det] = m
        log(f"[det] {det}: {m['status']} {m.get('wall_seconds')} s")
    OK = [d for d in dets if detres[d].get("status") == "ok"]
    json.dump(detres, open(out / "detectors.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    # ---- per-run scores
    TM = META[META.role != "train"].reset_index(drop=True)
    lens = TM.L - TM.off
    starts = np.r_[0, np.cumsum(lens.values)[:-1]]
    pos = {n: (int(s), int(o)) for n, s, o in zip(TM.name, starts, TM.off)}
    Ld = dict(zip(TM.name, TM.L.astype(int)))
    THR = {}; SC = {}
    hour_q = 1 - NOM6 * 3600 / SAMPLES_PER_HOUR
    for d in OK:
        s = pd.read_parquet(sc / f"{VER}_{d}.parquet")
        va = s.loc[s.part == "val", "score"].values; te = s.loc[s.part == "test", "score"].values
        if len(te) != int(lens.sum()): sys.exit(f"{d}: số điểm test {len(te)} khác {int(lens.sum())}")
        THR[d] = dict(main=qtl(va[np.isfinite(va)], 1 - NOM6), hour=qtl(va[np.isfinite(va)], hour_q))
        SC[d] = te

    def seg(d, nm, a_, b_):
        st, off = pos[nm]; return SC[d], st + a_ - off, st + min(b_, Ld[nm]) - off

    def det_rate(rows, W_of, thr_key):
        """rows: list (name, time point). Returns DataFrame runs x detectors (0/1)."""
        M = np.zeros((len(rows), len(OK)), np.int8)
        for i, (nm, o, L) in enumerate(rows):
            for j, d in enumerate(OK):
                s, a_, b_ = seg(d, nm, o, W_of(o, L))
                M[i, j] = detected(s, a_, b_, THR[d][thr_key])
        return M

    Wf = {"main": lambda o, L: o + W_MAIN, "s1_W100": lambda o, L: o + W_SENS, "s2_whole": lambda o, L: L,
          "s3_hai_samples": lambda o, L: o + W_MAIN, "s4_hour": lambda o, L: o + W_MAIN}
    thr_of = {"main": "main", "s1_W100": "main", "s2_whole": "main", "s3_hai_samples": "main", "s4_hour": "hour"}
    dose_of = {"main": "main", "s1_W100": "s1_W100", "s2_whole": "s2_whole", "s3_hai_samples": "s3_hai_samples", "s4_hour": "main"}

    RES = {}; G = {}
    ok_runs = RUNS[RUNS.excluded == ""].reset_index(drop=True)
    for cell in ["main", "s1_W100", "s2_whole", "s3_hai_samples", "s4_hour"]:
        dc = dose_of[cell]
        setA = "A_hai" if dc == "s3_hai_samples" else "A"
        colR = PSD["R_" + dc] if ("R_" + dc) in PSD else pd.Series(np.nan, index=PSD.index)
        RA = colR[PSD.set == setA].values
        RAf = RA[np.isfinite(RA)]
        c = float(np.quantile(RAf, 0.95)) if len(RAf) >= 50 else np.nan
        runs_c = ok_runs.copy()
        runs_c["log2D"] = log2D(runs_c["R_" + dc].values, c) if np.isfinite(c) else np.nan
        runs_c.loc[~np.isfinite(runs_c["R_" + dc]), "log2D"] = np.nan
        M = det_rate(list(zip(runs_c.name, runs_c.onset, runs_c.L)), Wf[cell], thr_of[cell]) if OK else np.zeros((len(runs_c), 0))
        runs_c["det_rate"] = M.mean(1) if OK else np.nan
        for j, d in enumerate(OK): runs_c["det_" + d] = M[:, j]
        rs = []
        if cell == "main":
            for i in range(len(runs_c)):
                nm, o, L = runs_c.name[i], runs_c.onset[i], runs_c.L[i]
                v = [max5_ratio(*seg(d, nm, o, o + W_MAIN), THR[d]["main"]) for d in OK]
                rs.append(np.nanmedian(v) if len(v) else np.nan)
            runs_c["r1s"] = rs
        pa = PSD[PSD.set == setA]
        MA = det_rate(list(zip(pa.name, pa.p, pa.L)), Wf[cell], thr_of[cell]) if OK else np.zeros((len(pa), 0))
        Wc = W_SENS if cell == "s1_W100" else W_MAIN       # control: window of W samples in the middle of each B segment (s2: from there to the end of the segment)
        MB = det_rate([(n, (L - Wc) // 2, L) for n, L in CTL], Wf[cell], thr_of[cell]) if OK else np.zeros((len(CTL), 0))
        pseudo_det = float(MA.mean()) if MA.size else np.nan
        ctrl_by_det = MB.mean(0) if MB.size else np.array([])
        ctrl_med = float(np.median(ctrl_by_det)) if len(ctrl_by_det) else np.nan
        pseudo_pos = float(np.mean(RAf / c > 1)) if np.isfinite(c) and len(RAf) else np.nan
        # cell
        cg = runs_c[np.isfinite(runs_c.log2D)].groupby(["idv", "mag"])
        CELLS = cg.agg(n_runs=("name", "size"), det_rate=("det_rate", "mean"), log2D_med=("log2D", "median"),
                       **({"r1s": ("r1s", "median")} if cell == "main" else {})).reset_index()
        CELLS = CELLS[CELLS.n_runs >= MIN_RUNS_CELL]
        nlev = CELLS.groupby("idv").size()
        f4 = sorted(nlev[nlev == 4].index.tolist()); f3 = sorted(nlev[nlev >= 3].index.tolist())
        RES[cell] = dict(c=c, runs=runs_c, cells=CELLS, f4=f4, f3=f3, pseudo_det=pseudo_det, ctrl_med=ctrl_med,
                         ctrl_by_det=dict(zip(OK, map(float, ctrl_by_det))), pseudo_pos=pseudo_pos)

    # ---- G0-T
    m = RES["main"]
    g0 = dict(n_cells=int(len(m["cells"])), n_faults_4levels=len(m["f4"]), pseudo_pos=m["pseudo_pos"], pseudo_det=m["pseudo_det"],
              n_detectors=len(OK), ctrl_med=m["ctrl_med"], n_healthy=nH, N_h=nh, healthy_min_len=min_len, dup_share=dup_share, selection=cnt)
    g0_ok = (g0["n_cells"] >= 30 and g0["n_faults_4levels"] >= 15 and 0.02 <= (g0["pseudo_pos"] or -1) <= 0.10
             and (g0["pseudo_det"] if np.isfinite(g0["pseudo_det"]) else 1) <= 0.15 and g0["n_detectors"] >= 10
             and (g0["ctrl_med"] if np.isfinite(g0["ctrl_med"]) else 1) <= 0.30
             and nH >= H_MIN_SEG and min_len >= H_MIN_LEN and dup_share <= H_MAX_DUP)
    g0["label"] = "ĐẠT" if g0_ok else "KHÔNG ĐẠT"
    log(f"G0-T {g0['label']}: ô {g0['n_cells']} (≥30); lỗi đủ 4 mức {g0['n_faults_4levels']} (≥15); nhãn giả dương {g0['pseudo_pos']:.4f} "
        f"(2-10 %); phát hiện nhãn giả {g0['pseudo_det']:.4f} (≤0,15); detector {g0['n_detectors']} (≥10); đối chứng trung vị "
        f"{g0['ctrl_med']:.4f} (≤0,30); đoạn lành {nH} (≥{H_MIN_SEG}), ngắn nhất {min_len} (≥{H_MIN_LEN}), trùng {dup_share:.3f} (≤{H_MAX_DUP}); train {nh}")

    def r12(cell, faults, n_perm, seed_off):
        R = RES[cell]; C = R["cells"]
        rng1 = np.random.default_rng(SEED_TEST + seed_off)
        rho1, p1, per1 = TL.r_test(C, "det_rate", faults, rng1, n_perm)
        nonsat = [k for k, v in per1.items() if np.isfinite(v)]
        nsat = len(per1) - len(nonsat)
        pos_major = sum(per1[k] > 0 for k in nonsat) > len(nonsat) / 2 if nonsat else False
        sat_na = nsat > len(per1) / 2 if per1 else True
        lab1 = "N/A" if (not g0_ok or sat_na) else TL.label_r(rho1, p1, pos_major, 0.50)
        rng2 = np.random.default_rng(SEED_TEST + 100 + seed_off)
        rho2, p2, per2 = TL.r_test(C, "log2D_med", faults, rng2, n_perm)
        lab2 = "N/A" if not g0_ok else TL.label_r(rho2, p2, True, 0.60)
        return dict(R1=dict(rho=rho1, p=p1, per_fault=per1, n_faults=len(per1), n_saturated=nsat,
                            n_pos=int(sum(per1[k] > 0 for k in nonsat)), n_nonsat=len(nonsat), saturated_NA=sat_na, label=lab1),
                    R2=dict(rho=rho2, p=p2, per_fault=per2, label=lab2))

    main = r12("main", m["f4"], N_PERM, 0)
    log(f"R1 {main['R1']['label']}: ρ gộp {main['R1']['rho']:.4f}, p {main['R1']['p']:.5f}; ρ>0 ở {main['R1']['n_pos']}/{main['R1']['n_nonsat']} "
        f"lỗi không bão hoà; bão hoà {main['R1']['n_saturated']}/{main['R1']['n_faults']}")
    log(f"R2 {main['R2']['label']}: ρ gộp {main['R2']['rho']:.4f}, p {main['R2']['p']:.5f}")
    C = m["cells"]
    r3 = spearman(C.log2D_med.values, C.det_rate.values)
    log(f"R3 (mô tả): Spearman log2D–tỉ lệ phát hiện trên {len(C)} ô = {r3:.4f}")
    rng = np.random.default_rng(SEED_TEST + 7)
    r1s, r1s_p, _ = TL.r_test(C, "r1s", m["f4"], rng, N_PERM)
    log(f"R1s (mô tả): ρ gộp {r1s:.4f}, p {r1s_p:.5f}")

    # ---- R2b (descriptive): R2 on faults excluding IDV3, 9, 15
    fb = [k for k in m["f4"] if k not in R2B_EXCL]
    r2b, r2b_p, _ = TL.r_test(C, "log2D_med", fb, np.random.default_rng(SEED_TEST + 8), N_PERM)
    log(f"R2b (mô tả, bỏ IDV3/9/15): {len(fb)} lỗi, ρ gộp {r2b:.4f}, p {r2b_p:.5f}")

    # ---- R4
    RU = m["runs"][m["runs"].set_index(["idv", "mag"]).index.isin(C.set_index(["idv", "mag"]).index)]
    RU = RU[np.isfinite(RU.log2D)].reset_index(drop=True)
    rngb = np.random.default_rng(SEED_TEST + 4)
    faults_all = sorted(RU.idv.unique())
    boots = [rngb.choice(faults_all, len(faults_all), replace=True) for _ in range(N_BOOT)]
    r4 = {}
    for d in OK:
        x, y = RU.log2D.values, RU["det_" + d].values
        est = lod50(x, y)
        bs = []
        for bsel in boots:
            idx = np.concatenate([np.where(RU.idv.values == k)[0] for k in bsel])
            bs.append(lod50(x[idx], y[idx]))
        bs = np.array(bs); nonfin = float(np.mean(~np.isfinite(bs)))
        if nonfin > 0.05: lo, hi, width = np.nan, np.nan, np.inf
        else:
            f = bs[np.isfinite(bs)]; lo, hi = np.percentile(f, [5, 95]); width = float(hi - lo)
        r4[d] = dict(lod50=est, ci90=[lo, hi], width=width, frac_nonfinite=nonfin)
    need = int(np.ceil(8 * len(OK) / 14)) if OK else 8
    n_ok4 = sum(v["width"] <= 3.5 for v in r4.values())
    lab4 = "N/A" if not g0_ok else ("ƯỚC LƯỢNG ĐƯỢC" if n_ok4 >= need else "KHÔNG ƯỚC LƯỢNG ĐƯỢC")
    log(f"R4 {lab4}: CI90 LoD50 rộng ≤ 3,5 log2 ở {n_ok4}/{len(OK)} detector (cần ≥ {need})")

    # ---- sensitivity
    sens = {}
    for k, (cell, faults_key) in enumerate([("s1_W100", "f4"), ("s2_whole", "f4"), ("s3_hai_samples", "f4"), ("s4_hour", "f4"), ("main", "f3")]):
        nmk = cell if faults_key == "f4" else "s5_faults_ge3_levels"
        rr = r12(cell, RES[cell][faults_key], 2000, 10 + k)
        sens[nmk] = dict(R1=rr["R1"], R2=rr["R2"], n_cells=int(len(RES[cell]["cells"])), n_faults=len(RES[cell][faults_key]),
                         ctrl_med=RES[cell]["ctrl_med"], pseudo_pos=RES[cell]["pseudo_pos"])
        log(f"[độ nhạy {nmk}] ô {sens[nmk]['n_cells']}, lỗi {sens[nmk]['n_faults']}: R1 {rr['R1']['label']} ρ {rr['R1']['rho']:.4f} p {rr['R1']['p']:.4f}; "
            f"R2 {rr['R2']['label']} ρ {rr['R2']['rho']:.4f} p {rr['R2']['p']:.4f}; đối chứng {RES[cell]['ctrl_med']:.4f}")
    # s6: external control on 5 SpMagnitude100 runs (descriptive)
    s6 = dict(n_windows=len(EXT), n_runs=int(EXT.name.nunique()))
    if OK and len(EXT):
        ME = det_rate(list(zip(EXT.name, EXT.p, EXT.L)), Wf["main"], "main")
        for j, d in enumerate(OK): EXT["det_" + d] = ME[:, j]
        early = EXT.p.values < int(H_ONSET_HOUR * SAMPLES_PER_HOUR) - W_MAIN
        for k, mask in (("all", np.ones(len(EXT), bool)), ("before_h30", early), ("after_h30", ~early)):
            s6[k] = dict(n=int(mask.sum()), det_median=float(np.median(ME[mask].mean(0))), det_mean=float(ME[mask].mean()),
                         dose_pos=float(np.mean(EXT.R_main.values[mask] / m["c"] > 1)))
        s6["by_detector"] = dict(zip(OK, map(float, ME.mean(0))))
        log(f"[độ nhạy s6 đối chứng ngoài] {s6['n_windows']} cửa sổ ở {s6['n_runs']} lần chạy: phát hiện trung vị {s6['all']['det_median']:.4f} "
            f"(trước giờ 30: {s6['before_h30']['det_median']:.4f}; sau: {s6['after_h30']['det_median']:.4f}); D > 1: {s6['all']['dose_pos']:.4f}")
    # fault groups (descriptive)
    grp = {}
    for gname, ks in GROUPS.items():
        ks = [k for k in m["f4"] if k in ks]
        if not ks: grp[gname] = dict(n=0); continue
        rho, p, per = TL.r_test(C, "det_rate", ks, np.random.default_rng(SEED_TEST + 50), 2000)
        rho2, p2, _ = TL.r_test(C, "log2D_med", ks, np.random.default_rng(SEED_TEST + 51), 2000)
        grp[gname] = dict(n=len(ks), R1_rho=rho, R1_p=p, R2_rho=rho2, R2_p=p2)
        log(f"[nhóm {gname}] {len(ks)} lỗi: R1 ρ {rho:.4f}; R2 ρ {rho2:.4f}")

    # ---- outcome
    l1, l2 = main["R1"]["label"], main["R2"]["label"]
    if l1 == "ĐẠT" and l2 == "ĐẠT": row = "1: R1 và R2 ĐẠT — bài hai testbed, chuỗi venue Q1"
    elif {l1, l2} == {"ĐẠT", "KHÔNG RÕ"}: row = "2: một ĐẠT, một KHÔNG RÕ — bài hai testbed viết hẹp"
    elif l1 == "TRƯỢT" or (l1 == "N/A" and l2 == "N/A"): row = "3: R1 TRƯỢT hoặc cả hai N/A — bài một testbed, hỏi anh trước khi hạ Q2"
    else: row = f"ngoài bảng (R1 {l1}, R2 {l2}) — chờ CP3"
    log(f"KẾT CỤC: hàng {row}")

    # ---- ghi
    m["runs"].to_csv(out / "runs_main.csv", index=False)
    C.to_csv(out / "cells_main.csv", index=False)
    stopped_df = pd.concat([completed_all, stopped], axis=1).fillna(0).astype(int).reset_index()
    stopped_df.to_csv(out / "stopped_by_cell.csv", index=False)
    pd.DataFrame([dict(detector=d, thr_main=THR[d]["main"], thr_hour=THR[d]["hour"], ctrl_rate_main=m["ctrl_by_det"].get(d),
                       wall_s=detres[d].get("wall_seconds"), **{k: v for k, v in r4[d].items() if k != "ci90"},
                       ci90_lo=r4[d]["ci90"][0], ci90_hi=r4[d]["ci90"][1]) for d in OK]).to_csv(out / "detectors_main.csv", index=False)
    PSD.to_csv(out / "pseudo.csv", index=False); EXT.to_csv(out / "ext_windows.csv", index=False)
    RUNS.to_csv(out / "runs_all_doses.csv", index=False)
    gates = dict(G0_T=g0, R1=main["R1"], R2=main["R2"], R3=dict(rho=r3), R1s=dict(rho=r1s, p=r1s_p), R2b=dict(rho=r2b, p=r2b_p, n_faults=len(fb), excluded=list(R2B_EXCL)),
                 R4=dict(label=lab4, n_ok=n_ok4, need=need, per_detector=r4), sensitivity=sens, s6_external_control=s6, groups=grp,
                 c_main=m["c"], outcome_row=row, detectors_ok=OK, rehearsal=reh, seconds_total=round(time.time() - t_all, 1))
    json.dump(gates, open(out / "gates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    log(f"[xong] {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
