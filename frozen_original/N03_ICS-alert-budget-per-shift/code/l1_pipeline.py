"""L1 (N03) — pipeline khoá: từ CSV thô tới bảng kết cục, một lệnh, không bước tay.
    python code\\l1_pipeline.py --release 2305 --ref 2204
Tham số là tên bản. Bản tham chiếu luôn dùng điểm / meta / điểm lệch đã có (N10, S0, CC). Bản mới mặc định đi từ CSV thô
(--source raw); --source existing chỉ dành cho tổng duyệt trên 21.03 / 22.04.
Với --release 2305, pipeline TỪ CHỐI chạy nếu thiếu một trong: l1/PREREG_HASH.txt khớp băm PREREG; l1/CODE_HASHES.txt khớp mã hiện có;
l1/GO_OPEN_2305.txt (anh Đạt GO trên phiếu CP0); thư mục con trỏ LFS; hoặc nếu run_2305/gates.json đã tồn tại (luật một lượt)."""
import argparse, io
from l1_tests import *

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def guard_2305(out):
    pre, hf, ch, go = L1 / "PREREG_L1_N03.md", L1 / "PREREG_HASH.txt", L1 / "CODE_HASHES.txt", L1 / "GO_OPEN_2305.txt"
    for p in (pre, hf, ch):
        if not p.exists(): raise SystemExit(f"Thiếu {p.name}: chưa được mở 23.05")
    rec = hf.read_text(encoding="utf-8").split()
    if rec[0] != sha256_file(pre): raise SystemExit("Băm PREREG không khớp PREREG_HASH.txt -> dừng")
    cur = code_hashes(); bad = []
    for line in ch.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})\s{2}(\S.*)$", line)
        if m and m.group(2) in cur and cur[m.group(2)] != m.group(1): bad.append(m.group(2))
    if bad: raise SystemExit(f"Mã đã đổi sau khi băm: {bad} -> dừng (chỉ bộ nạp được sửa theo luật lệch định dạng, kèm băm lại và ghi lệch)")
    if not go.exists(): raise SystemExit("Chưa có l1/GO_OPEN_2305.txt (GO của anh Đạt trên phiếu CP0) -> dừng")
    if (out / "gates.json").exists(): raise SystemExit("run_2305/gates.json đã có: luật một lượt, không chạy lại")
    return dict(prereg_sha256=rec[0], prereg_hash_record=" ".join(rec), go=go.read_text(encoding="utf-8").strip()[:200])


def build(rel, tm, log, expected_tags=None):
    """Dựng Ctx của một bản (mọi bước trước các phép thử)."""
    rel.run_dir.mkdir(parents=True, exist_ok=True)
    if rel.source == "raw":
        t = time.time(); man = load_raw(rel, expected_tags, log); tm[f"{rel.key}_load"] = time.time() - t
        rel.register()
        t = time.time(); dj = run_detectors(rel, log); tm[f"{rel.key}_detectors"] = time.time() - t
        json.dump(dj, open(rel.run_dir / "detectors.json", "w", encoding="utf-8"), indent=1)
        json.dump(man, open(rel.run_dir / "load_manifest.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    t = time.time(); B, T, V = prep(rel, log); tm[f"{rel.key}_prep"] = time.time() - t
    t = time.time(); S, TO = deviation(rel, log); tm[f"{rel.key}_deviation"] = time.time() - t
    meta, G = attack_meta(rel, S, log)
    if G is not None: G.to_csv(rel.run_dir / "attack_match.csv", index=False)
    return Ctx(rel, B, T, V, S, TO, meta, G)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, choices=["2305", "2204", "2103"])
    ap.add_argument("--ref", required=True, choices=["2204", "2103"])
    ap.add_argument("--source", default="raw", choices=["raw", "existing"])
    ap.add_argument("--raw-dir", default=None); ap.add_argument("--pointers", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip", default="", help="tổng duyệt: bỏ bước, vd 'h3' (không dùng cho 2305)")
    a = ap.parse_args(argv)
    if a.release == a.ref: raise SystemExit("bản mới và bản tham chiếu phải khác nhau")
    out = Path(a.out) if a.out else L1 / f"run_{a.release}"
    skip = set(x for x in a.skip.split(",") if x)
    g = None
    if a.release == "2305":
        if a.source != "raw" or skip: raise SystemExit("23.05: chỉ --source raw, không --skip")
        g = guard_2305(out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a", encoding="utf-8")
    def log(*x):
        s = " ".join(str(i) for i in x); print(s, flush=True); logf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n"); logf.flush()
    T0 = time.time(); tm = {}
    log(f"=== L1 pipeline: release {a.release} ({a.source}) ref {a.ref}; out {out}")
    ch = code_hashes(); json.dump(dict(code=ch, libs=lib_versions(), argv=sys.argv[1:] if argv is None else argv, guard=g),
                                  open(out / "run_env.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    exp = None
    if a.release == "2305":
        tmap = pd.read_csv(L1 / "tag_map_2305.csv"); exp = [t for t in tmap.expected_tag_2305.dropna() if isinstance(t, str) and t]
    new = Rel(a.release, a.source, a.raw_dir, out, a.pointers)
    ref = Rel(a.ref, "existing", run_dir=out / f"ref_{a.ref}")
    cn = build(new, tm, log, exp); cr = build(ref, tm, log)
    log(f"detector: mới {len(cn.dets)}/14 {cn.dets}; tham chiếu {len(cr.dets)}/14")
    res = dict(release=cn.VN, ref=cr.VN, source=a.source, seed=SEED_L1, n_detectors_new=len(cn.dets), detectors_new=cn.dets,
               detectors_dropped=[d for d in DETECTORS if d not in cn.dets], prereg=g)
    t = time.time(); H1 = h1(cn, out); tm["H1"] = time.time() - t
    log("H1", json.dumps({k: H1[k] for k in ("label", "artefact_cells")}, ensure_ascii=False), {c: round(v["rho"], 4) for c, v in H1["cells"].items()})
    t = time.time(); H2 = h2(cr, cn, out); tm["H2"] = time.time() - t
    log("H2", H2["label"], {c: (round(v["b1"], 4), [round(x, 3) for x in v["ci1"]], v["label"]) for c, v in H2["cells"].items()})
    H3 = None
    if "h3" not in skip:
        t = time.time(); H3 = h3(new, out, np.random.default_rng(SEED_L1), log); tm["H3"] = time.time() - t
        log("H3", json.dumps(H3, ensure_ascii=False, default=float))
    t = time.time(); H4 = h4(cn, out); H5 = h5(cn, out); H6 = h6(cn, out); tm["H4-H6"] = time.time() - t
    log("H4", H4); log("H5", H5); log("H6", H6)
    G0 = g0(H1, H2, cn)
    if G0["h2_gate"] != "ĐẠT":
        log("Khoá H2 (thước chung) không đạt -> H2 = N/A; nhãn tính được:", H2["label"]); H2["label_computed"] = H2["label"]; H2["label"] = "N/A"
    oc = outcome(G0, H1, H2, H3)
    res.update(G0=G0, H1=H1, H2=H2, H3=H3, H4=H4, H5=H5, H6=H6, outcome=oc, selfcheck_own=h2_selfcheck_own(cr, cn))
    tm["total"] = time.time() - T0; res["timing_s"] = {k: round(v, 1) for k, v in tm.items()}
    json.dump(res, open(out / "gates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    json.dump(res["timing_s"], open(out / "timing.json", "w", encoding="utf-8"), indent=1)
    m = H2["cells"]["main"]
    md = [f"# Kết cục L1 — bản {cn.VN} (tham chiếu {cr.VN}; nguồn {a.source})", "",
          "| Cổng | Nhãn | Số |", "|---|---|---|",
          f"| G0 | {G0['verdict']} (khoá H2: {G0['h2_gate']}) | liều hữu hạn {G0['n_finite_dose_own']} (thước riêng), {G0['n_finite_dose_common']} (thước chung); nhãn giả dương {G0['pseudo_pos_common_new']:.3f}; "
          f"phát hiện trên nhãn giả {G0['pseudo_detect_rate_T_orc']:.3f}; tag chung {G0['common_tags']}; detector {G0['n_detectors']}; khối sạch 1 h {G0['n_clean_blocks_1h']} |",
          f"| H1 | {H1['label']} | rho = {H1['cells']['main']['rho']:.4f}, p = {H1['cells']['main']['p']:.4g}, n = {H1['cells']['main']['n']}; ô: " +
          ", ".join(f"{c} {v['rho']:.3f}" for c, v in H1["cells"].items() if c != "main") + " |",
          f"| H2 | {H2['label']} | b = {m['b1']:.4f} [CI 90 %: {m['ci1'][0]:.3f}; {m['ci1'][1]:.3f}] (mô hình không liều: {m['b0']:.4f}); ô: " +
          ", ".join(f"{c} {v['b1']:.3f} {v['label']}" for c, v in H2["cells"].items() if c != "main") +
          f"; |ΔLoD50| ≤ 1,75 ở {H2['lod50']['n_abs_delta_le_1p75']}/{H2['lod50']['n_both']} detector |",
          (f"| H3 | {H3['label']} | R_out trung vị {H3['R_out_median']:.2f}×, R_in {H3['R_in_median']:.2f}×, chia theo thời gian {H3['R_out_temporal_median']:.2f}× ({H3['n_folds']} lượt) |"
           if H3 else "| H3 | (bỏ qua) | |"),
          f"| H4 | {H4['label']} | FAR thực/danh định trung vị {H4['far_ratio_median']:.2f}×; episode ≥ 30 phút: E2 {H4['n_long30_E2']}/{H4['n_detectors']}, E1 {H4['n_long30_E1']}/{H4['n_detectors']} |",
          f"| H5 | {H5['label']} | mức giảm trung vị {H5['median_drop_pts']:.1f} điểm; phần mẫu E2 sau 24 h đầu {H5['frac_E2_after_first_24h_of_stream']:.2f} |",
          f"| H6 | {H6['label']} | k = 3: val {H6['ratio_val']:.2f}, E2 {H6['ratio_E2']:.2f} |", "",
          f"**Kết cục (hàng {oc['row']} của bảng mục 5):** {oc['text']}", ""]
    (out / "OUTCOME.md").write_text("\n".join(md), encoding="utf-8")
    log("\n".join(md)); log("timing", res["timing_s"]); logf.close()
    return res


if __name__ == "__main__":
    main()
