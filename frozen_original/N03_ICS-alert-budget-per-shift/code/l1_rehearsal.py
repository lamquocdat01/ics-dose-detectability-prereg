"""L1 B4 (N03 P0) — tổng duyệt pipeline trên các bản ĐÃ THẤY (21.03, 22.04). Không đụng 23.05.
  r1  : tái lập số cũ từ điểm đã có (CC-4 b0/b1/CI, CC-1 rho, CC-3 R_out/R_in, S0/S0b/CC-2 cho H4-H6)
  r2  : chạy pipeline trên 22.04 TỪ CSV THÔ (huấn luyện lại, chấm lại); so điểm mới với điểm N10 cũ; so parquet, dung sai, điểm lệch
  r3  : chạy lần hai từ CSV thô (thư mục làm việc mới) -> cùng số
  lay : thử bộ nạp trên bố cục kiểu 23.05 (hai-train*/hai-test*, nhãn ở file riêng) dựng từ CSV 22.04
Usage: python l1_rehearsal.py r1|r2|r3|lay"""
import shutil
import l1_pipeline as LP
from l1_tests import *

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RH = L1 / "rehearsal"; RH.mkdir(exist_ok=True)
J = lambda p: json.load(open(p, encoding="utf-8"))


def dump(name, o):
    json.dump(o, open(RH / name, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(o, indent=1, ensure_ascii=False, default=float))


def find_cells(o, path=""):
    if isinstance(o, dict):
        if "b1" in o and "ci1" in o: yield path, o
        for k, v in o.items(): yield from find_cells(v, f"{path}/{k}")


def r1():
    out = {}
    # (a) hướng tái lập CC-4: tham chiếu 21.03, "mới" 22.04 (chỉ báo 1[22.04], thứ tự gộp [21.03, 22.04])
    a = LP.main(["--release", "2204", "--ref", "2103", "--source", "existing", "--skip", "h3", "--out", str(RH / "r1_2204_ref2103")])
    # (b) hướng của phép thử thật: bản mới 21.03, tham chiếu 22.04
    b = LP.main(["--release", "2103", "--ref", "2204", "--source", "existing", "--skip", "h3", "--out", str(RH / "r1_2103_ref2204")])
    old = J(PROJ / "cc4" / "cc4_gates.json"); oc = dict(find_cells(old))
    out["cc4_cells_in_old_file"] = {k: dict(b0=v["b0"], b1=v["b1"], ci1=v["ci1"]) for k, v in oc.items()}
    m = a["H2"]["cells"]
    tgt = dict(b0=-2.47235929636291, b1=-2.313012665345977)
    out["H2_main_ref2103_new2204"] = dict(b0=m["main"]["b0"], b1=m["main"]["b1"], ci1=m["main"]["ci1"], d_b0=abs(m["main"]["b0"] - tgt["b0"]),
                                          d_b1=abs(m["main"]["b1"] - tgt["b1"]), ok=bool(abs(m["main"]["b0"] - tgt["b0"]) <= 1e-6 and abs(m["main"]["b1"] - tgt["b1"]) <= 1e-6))
    cmp = []
    for k, v in oc.items():
        best = min(m.items(), key=lambda kv: abs(kv[1]["b1"] - v["b1"]))
        cmp.append(dict(old_cell=k, old_b1=v["b1"], new_cell=best[0], new_b1=best[1]["b1"], d_b1=abs(best[1]["b1"] - v["b1"]),
                        old_ci1=v["ci1"], new_ci1=best[1]["ci1"], d_ci=float(np.abs(np.array(v["ci1"]) - np.array(best[1]["ci1"])).max())))
    out["H2_cells_vs_cc4"] = cmp
    out["H2_own_ruler_selfcheck"] = dict(new=a["selfcheck_own"], old_b1=-2.388584249534737, d=abs(a["selfcheck_own"]["b1"] + 2.388584249534737))
    out["H2_flipped_ref2204_new2103"] = dict(b0=b["H2"]["cells"]["main"]["b0"], b1=b["H2"]["cells"]["main"]["b1"], ci1=b["H2"]["cells"]["main"]["ci1"],
                                             note="đổi vai hai bản: hệ số đổi dấu; lệch nhỏ so với 2.3130 do phạt L2 (C = 10) không bất biến khi đổi mã hoá chỉ báo")
    c1 = J(PROJ / "cc" / "cc1_gates.json") if (PROJ / "cc" / "cc1_gates.json").exists() else None
    out["H1_rho"] = {"21.03": b["H1"]["cells"]["main"], "22.04": a["H1"]["cells"]["main"], "target": "0.77 / 0.77 (CC-1)"}
    if c1 is not None: out["H1_cc1_old_file"] = {k: v for k, v in c1.items() if not isinstance(v, (list,))} if isinstance(c1, dict) else None
    out["G0"] = {"21.03": b["G0"], "22.04": a["G0"]}
    out["outcome"] = {"21.03": b["outcome"], "22.04": a["outcome"]}; out["H2_label"] = {"21.03": b["H2"]["label"], "22.04": a["H2"]["label"]}
    out["H4"] = {"21.03": b["H4"], "22.04": a["H4"], "target": "FAR 2.05 / 13.66; episode dai E2 3 / 6, E1 0 / 1"}
    out["H5"] = {"21.03": b["H5"]["median_drop_pts"], "22.04": a["H5"]["median_drop_pts"], "target": "52.0 / 15.5"}
    out["H6"] = {"21.03": [b["H6"]["ratio_val"], b["H6"]["ratio_E2"]], "22.04": [a["H6"]["ratio_val"], a["H6"]["ratio_E2"]], "target": "val 755 / 137; E2 2.14 / 0.99"}
    # (c) H3: tái lập CC-3 = một rng (seed CC) chạy 21.03 rồi 22.04, như cc_3_session.py
    t = time.time(); rng = np.random.default_rng(CL.SEEDCC); h = {}
    for key in ("2103", "2204"):
        d = RH / f"r1_h3_{key}"; d.mkdir(exist_ok=True)
        h[key] = h3(Rel(key, "existing", run_dir=d), d, rng)
    old3 = J(PROJ / "cc" / "cc3_gates.json")
    out["H3"] = dict(new={k: dict(R_out=v["R_out_median"], R_in=v["R_in_median"], temporal=v["R_out_temporal_median"], label=v["label"]) for k, v in h.items()},
                     target="R_out 8.2837 / 5.6004; R_in 1.0231 / 0.1968; temporal 2.03 / 1.33", old_file=old3, seconds=round(time.time() - t, 1),
                     ok=bool(abs(h["2103"]["R_out_median"] - 8.2837) < 1e-3 and abs(h["2204"]["R_out_median"] - 5.6004) < 1e-3))
    dump("r1_reproduce.json", out)


def cmp_scores(rel_ver_dir, tag):
    rows = []
    for det in DETECTORS:
        pn = rel_ver_dir / "scores" / f"hai2204r_{det}.parquet"
        if not pn.exists(): rows.append(dict(detector=det, status="missing")); continue
        n = pd.read_parquet(pn); o = pd.read_parquet(SCORES_P / f"hai2204_{det}.parquet")
        r = dict(detector=det, n_new=len(n), n_old=len(o))
        if len(n) == len(o):
            a, b = n.score.values.astype(float), o.score.values.astype(float); f = np.isfinite(a) & np.isfinite(b)
            r.update(max_abs_diff=float(np.abs(a[f] - b[f]).max()), max_rel_diff=float((np.abs(a[f] - b[f]) / np.maximum(np.abs(b[f]), 1e-12)).max()),
                     pearson=float(np.corrcoef(a[f], b[f])[0, 1]), spearman=float(pd.Series(a[f][::20]).corr(pd.Series(b[f][::20]), method="spearman")),
                     identical=bool(np.array_equal(a, b, equal_nan=True)), part_equal=bool((n.part.values == o.part.values).all()))
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(RH / f"{tag}_scores_new_vs_n10.csv", index=False); return R


def raw_run(tag):
    work = L1DATA / "hai2204r"
    if work.exists(): raise SystemExit(f"{work} đã có: đổi tên/xoá trước khi chạy {tag}")
    res = LP.main(["--release", "2204", "--ref", "2103", "--source", "raw", "--out", str(RH / f"{tag}_raw2204_ref2103")])
    R = cmp_scores(work, tag)
    out = dict(timing_s=res["timing_s"], detectors=res["detectors_new"], dropped=res["detectors_dropped"],
               scores_identical=int(R.get("identical", pd.Series(dtype=bool)).sum()), scores_min_pearson=float(R.pearson.min()),
               scores_max_abs_diff=float(R.max_abs_diff.max()))
    # parquet thô mới = parquet N10 cũ?
    eq = []
    for n in J(work / "load_manifest.json")["train"] + J(work / "load_manifest.json")["test"]:
        a = pd.read_parquet(work / "parquet" / f"hai2204r_{n}.parquet"); b = pd.read_parquet(PQ / f"hai2204_{n}.parquet")
        tags = [c for c in a.columns if c not in ("timestamp", "Attack")]
        eq.append(dict(file=n, rows_equal=len(a) == len(b), tags_equal=bool(len(a) == len(b) and np.array_equal(a[tags].values, b[tags].values.astype(float))),
                       label_equal=bool(len(a) == len(b) and np.array_equal(a.Attack.values, b.Attack.values))))
    out["parquet_vs_n10"] = eq
    S, TO = pd.read_parquet(work / "r0_scores_raw.parquet"), pd.read_csv(work / "r0_tolerances_alltags.csv", dtype={"version": str})
    S0_, TO0 = CL.load_r0(); S0_ = S0_[S0_.version == "22.04"].reset_index(drop=True); TO0 = TO0[TO0.version == "22.04"].reset_index(drop=True)
    tg = TO.tag.tolist()
    out["tolerance_max_abs_diff"] = float(np.abs(TO.set_index("tag").tol_T[tg].values - TO0.set_index("tag").tol_T[tg].values).max())
    out["deviation_rows"] = [len(S), len(S0_)]
    if len(S) == len(S0_):
        out["deviation_max_abs_diff"] = float(np.nanmax(np.abs(S[tg].values.astype(float) - S0_[tg].values.astype(float))))
        out["pseudo_positions_equal"] = bool(np.array_equal(S.s.values, S0_.s.values))
    # so cổng với lượt r1 (điểm cũ) cùng hướng
    p1 = RH / "r1_2204_ref2103" / "gates.json"
    if p1.exists():
        g1 = J(p1); m, m1 = res["H2"]["cells"]["main"], g1["H2"]["cells"]["main"]
        out["vs_r1_existing"] = dict(H1_rho=[res["H1"]["cells"]["main"]["rho"], g1["H1"]["cells"]["main"]["rho"]], H2_b1=[m["b1"], m1["b1"]],
                                     H2_ci1=[m["ci1"], m1["ci1"]], H2_label=[res["H2"]["label"], g1["H2"]["label"]],
                                     H4=[res["H4"]["far_ratio_median"], g1["H4"]["far_ratio_median"]], H5=[res["H5"]["median_drop_pts"], g1["H5"]["median_drop_pts"]],
                                     H6=[[res["H6"]["ratio_val"], res["H6"]["ratio_E2"]], [g1["H6"]["ratio_val"], g1["H6"]["ratio_E2"]]],
                                     pseudo_pos=[m["pseudo_pos"], m1["pseudo_pos"]], G0=[res["G0"]["verdict"], g1["G0"]["verdict"]])
    out["H3"] = res["H3"]; out["G0"] = res["G0"]; out["outcome"] = res["outcome"]
    return out, res


def r2():
    out, _ = raw_run("r2"); dump("r2_raw2204.json", out)


def r3():
    work = L1DATA / "hai2204r"; keep = L1DATA / "hai2204r_run1"
    if work.exists():
        if keep.exists(): raise SystemExit("đã có hai2204r_run1")
        work.rename(keep)
    out, res = raw_run("r3")
    g2 = J(RH / "r2_raw2204_ref2103" / "gates.json")
    def flat(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("timing_s", "prereg"): continue
                yield from flat(v, f"{p}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o): yield from flat(v, f"{p}[{i}]")
        else: yield p, o
    a, b = dict(flat(json.loads(json.dumps(res, default=float)))), dict(flat(g2)); diff = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        same = (x == y) or (isinstance(x, float) and isinstance(y, float) and (np.isnan(x) and np.isnan(y) or abs(x - y) <= 1e-12 * max(1, abs(y))))
        if not same: diff.append(dict(key=k, run3=x, run2=y))
    sc = []
    for det in DETECTORS:
        pa, pb = work / "scores" / f"hai2204r_{det}.parquet", keep / "scores" / f"hai2204r_{det}.parquet"
        if pa.exists() and pb.exists():
            x, y = pd.read_parquet(pa).score.values, pd.read_parquet(pb).score.values
            sc.append(dict(detector=det, identical=bool(np.array_equal(x, y, equal_nan=True)), max_abs_diff=float(np.nanmax(np.abs(x - y)))))
    out.update(n_gate_values=len(a), n_gate_values_differ=len(diff), gate_diffs=diff[:60], scores_run3_vs_run2=sc)
    dump("r3_second_run.json", out)


def lay():
    """Bố cục kiểu 23.05 dựng từ 22.04: hai-train1..6.csv, hai-test1..4.csv (không cột Attack), label-test1..4.csv; thêm một bản dùng ';'."""
    src = N10REPO / "hai-22.04"; tmp = L1DATA / "layout_test_2204"; out = {}
    for variant in ("comma_sep_labels", "semicolon_one_labelfile"):
        d = tmp / variant / "raw"; shutil.rmtree(tmp / variant, ignore_errors=True); d.mkdir(parents=True)
        sep = ";" if variant.startswith("semi") else ","; labs = []
        for p in sorted(src.glob("*.csv")):
            x = pd.read_csv(p); x.columns = [c.strip() for c in x.columns]
            if p.stem.startswith("test"):
                l = x[["timestamp", "Attack"]].rename(columns={"Attack": "label"}); x = x.drop(columns=["Attack"])
                if sep == ",": l.to_csv(d / f"label-{p.stem}.csv", index=False)
                else: labs.append(l)
            else: x = x.drop(columns=["Attack"])
            x.to_csv(d / f"hai-{p.stem}.csv", index=False, sep=sep)
        if labs: pd.concat(labs).to_csv(d / "hai-test-label.csv", index=False, sep=sep)
        rel = Rel("2204", "raw", raw_dir=d); rel.ver = "hai2204L"; rel.work = tmp / variant / "work"; rel.pq_dir = rel.work / "parquet"; rel.pointers = None
        rel.work.mkdir(parents=True)
        exp = pd.read_csv(L1 / "tag_map_2305.csv").expected_tag_2305.dropna().tolist()
        man = load_raw(rel, [t.replace("P2_AutoGO", "P2_AutoGo") for t in exp] if variant.startswith("semi") else exp)   # thử cả luật sửa hoa/thường
        eq = []
        for n in man["train"] + man["test"]:
            a = pd.read_parquet(rel.pq_dir / f"hai2204L_{n}.parquet"); b = pd.read_parquet(PQ / f"hai2204_{n}.parquet")
            b = b.rename(columns={"P2_AutoGO": "P2_AutoGo"}) if variant.startswith("semi") else b
            tags = [c for c in a.columns if c not in ("timestamp", "Attack")]
            eq.append(bool(len(a) == len(b) and np.array_equal(a[tags].values, b[tags].values.astype(float)) and np.array_equal(a.Attack.values, b.Attack.values)))
        out[variant] = dict(files=[(f["file"], f["sep"], f["label_source"], f["n_label"], f["renamed"]) for f in man["files"]], all_equal_to_n10_parquet=all(eq),
                            missing=man.get("tags_missing_vs_tagmap"), extra=man.get("tags_extra_vs_tagmap"))
        shutil.rmtree(tmp / variant, ignore_errors=True)
    # khớp bảng tấn công -> đoạn nhãn: thử logic trên bảng giả dựng từ chính đoạn nhãn 22.04 (thứ tự + giờ)
    tm = pd.read_parquet(DATA / "hai2204_test_meta.parquet"); segs = runs(tm.lab.values.astype(bool))
    ts = pd.to_datetime(tm.t.values[[s for s, _ in segs]], unit="s")
    tab = pd.DataFrame(dict(id=[f"T{i + 1:02d}" for i in range(len(segs))], file=[tm.file.values[s] for s, _ in segs], date=ts.strftime("%Y-%m-%d"),
                            start_hhmm=ts.strftime("%H:%M"), duration_s=[str(e - s + 1) for s, e in segs], codes=["P1-PC-SP1"] * len(segs)))
    tagset = set(pd.read_csv(L1 / "tag_map_2305.csv").tag_2204_data.dropna())
    meta, G = meta_from_table(tab, tm, "22.04", tagset)
    out["match_order"] = G.match.value_counts().to_dict()
    meta2, G2 = meta_from_table(tab.drop(index=[3]).reset_index(drop=True), tm, "22.04", tagset)       # thiếu một hàng -> luật dự phòng theo giờ
    out["match_time_fallback_one_row_missing"] = G2.match.value_counts().to_dict()
    out["example_meta"] = {str(k): {kk: vv for kk, vv in v.items()} for k, v in list(meta.items())[:1]}
    dump("layout_and_match_test.json", out)


if __name__ == "__main__":
    {"r1": r1, "r2": r2, "r3": r3, "lay": lay}[sys.argv[1]]()
