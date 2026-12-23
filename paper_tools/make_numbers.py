"""Build manuscript number macros from released result files and write the trace table.

Usage: python numbers.py            -> writes manuscript/numbers.tex
       python numbers.py --trace    -> also writes NUMBERS_TRACE.csv (sentences taken from manuscript/main.tex)
All values are read from result files (JSON/CSV); nothing is typed by hand.
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
HAI = ROOT / "l1" / "run_2305"
TEP = ROOT / "l1t" / "run_tep"
L1X = ROOT / "l1x"

# the original gates.json files and the A1 summary are withheld from the repository; their released English versions are
# identical in every numeric field and label (GATES_EN_CHECK.csv, A1_SUMMARY_EN_CHECK.csv), and only numeric fields are read here
RESULTS = P3 / "repo_staging" / "results"  # in the repository: Path("results")
gh = json.load(open(RESULTS / "hai_2305" / "gates_en.json", encoding="utf-8"))
gt = json.load(open(RESULTS / "tep_mode1" / "gates_en.json", encoding="utf-8"))
a1 = json.load(open(RESULTS / "exploratory_hai" / "a1_summary_exploratory.json", encoding="utf-8"))
cells = pd.read_csv(TEP / "cells_main.csv")
stopped = pd.read_csv(TEP / "stopped_by_cell.csv")
dets = pd.read_csv(TEP / "detectors_main.csv")

N = []  # (macro, value_str, source, key)


def add(macro, val, fmt, src, key):
    if isinstance(fmt, str):
        s = fmt.format(val)
    else:
        s = fmt(val)
    N.append((macro, s, src, key))


def f(d):
    return "{:.%df}" % d


def neg(d):  # LaTeX minus
    return lambda v: ("\\ensuremath{-}" + f(d).format(-v)) if v < 0 else f(d).format(v)


def pct(d):
    return lambda v: (f(d).format(100 * v)) + "\\%"


H = "results/hai_2305/gates_en.json"; T = "results/tep_mode1/gates_en.json"; A = "results/exploratory_hai/a1_summary_exploratory.json"
m = gh["H1"]["cells"]["main"]
add("hOneRho", m["rho"], f(3), H, "H1.cells.main.rho")
add("hOneRhoFour", m["rho"], f(4), H, "H1.cells.main.rho")
add("hOneP", m["p"], lambda v: "1.0\\times10^{-4}" if abs(v - 9.999e-5) < 1e-7 else f"{v:.2g}", H, "H1.cells.main.p")
add("hOneN", m["n"], "{}", H, "H1.cells.main.n")
add("hOneNperm", m["n_perm"], "{:,}", H, "H1.cells.main.n_perm")
add("hOneC", m["c"], f(3), H, "H1.cells.main.c")
add("hOnePseudoPosOwn", m["pseudo_pos_own"], f(3), H, "H1.cells.main.pseudo_pos_own")
add("hOneFcPoint", gh["H1"]["forecast"]["point"], f(2), H, "H1.forecast.point")
add("hOneFcLo", gh["H1"]["forecast"]["interval"][0], f(2), H, "H1.forecast.interval[0]")
add("hOneFcHi", gh["H1"]["forecast"]["interval"][1], f(2), H, "H1.forecast.interval[1]")
for k, mac in (("T_pt", "Tpt"), ("tagset_A", "TagA"), ("tagset_D", "TagD")):
    c = gh["H1"]["cells"][k]
    add(f"hOne{mac}Rho", c["rho"], f(3), H, f"H1.cells.{k}.rho")
    add(f"hOne{mac}N", c["n"], "{}", H, f"H1.cells.{k}.n")
    add(f"hOne{mac}P", c["p"], f(4), H, f"H1.cells.{k}.p")
add("hOneTagANoDose", gh["H1"]["cells"]["tagset_A"]["n_no_dose"], "{}", H, "H1.cells.tagset_A.n_no_dose")
bl = gh["H1"]["below_LoD50_own"]
add("hOneBelowAll", bl["frac_below_all"], pct(1), H, "H1.below_LoD50_own.frac_below_all")
add("hOneUndetAll", bl["frac_undetected_by_all"], pct(1), H, "H1.below_LoD50_own.frac_undetected_by_all")
g0 = gh["G0"]
add("gZeroPseudoPos", g0["pseudo_pos_common_new"], f(3), H, "G0.pseudo_pos_common_new")
add("gZeroPseudoDet", g0["pseudo_detect_rate_T_orc"], f(3), H, "G0.pseudo_detect_rate_T_orc")
add("gZeroCommonTags", g0["common_tags"], "{}", H, "G0.common_tags")
add("gZeroDet", g0["n_detectors"], "{}", H, "G0.n_detectors")
add("gZeroBlkV", g0["n_clean_blocks_1h"]["V-cal"], "{}", H, "G0.n_clean_blocks_1h.V-cal")
add("gZeroBlkEone", g0["n_clean_blocks_1h"]["E1"], "{}", H, "G0.n_clean_blocks_1h.E1")
add("gZeroBlkEtwo", g0["n_clean_blocks_1h"]["E2"], "{}", H, "G0.n_clean_blocks_1h.E2")
h2 = gh["H2"]; hm = h2["cells"]["main"]
add("hTwoB", hm["b1"], neg(3), H, "H2.cells.main.b1")
add("hTwoLo", hm["ci1"][0], neg(3), H, "H2.cells.main.ci1[0]")
add("hTwoHi", hm["ci1"][1], neg(3), H, "H2.cells.main.ci1[1]")
add("hTwoDelta", h2["delta"], f(2), H, "H2.delta")
add("hTwoNboot", hm["n_boot"], "{:,}", H, "H2.cells.main.n_boot")
add("hTwoNref", hm["n"]["22.04"], "{}", H, "H2.cells.main.n.22.04")
add("hTwoNnew", hm["n"]["23.05"], "{}", H, "H2.cells.main.n.23.05")
# odds ratios: exp of the logistic coefficient and of its interval / of the equivalence margin (arithmetic only)
import math
add("hTwoOR", math.exp(hm["b1"]), f(2), H, "exp(H2.cells.main.b1)")
add("hTwoORLo", math.exp(hm["ci1"][0]), f(2), H, "exp(H2.cells.main.ci1[0])")
add("hTwoORHi", math.exp(hm["ci1"][1]), f(2), H, "exp(H2.cells.main.ci1[1])")
add("hTwoMarginORLo", math.exp(-h2["delta"]), f(2), H, "exp(-H2.delta)")
add("hTwoMarginORHi", math.exp(h2["delta"]), f(2), H, "exp(H2.delta)")
thr = pd.read_csv(HAI / "thresholds.csv")
lam6 = thr.loc[(thr.B == 6) & (thr.L_h == 1), "lam_star"].unique(); assert len(lam6) == 1
add("hLamSix", float(lam6[0]), f(2), "l1/run_2305/thresholds.csv", "lam_star | B=6, L_h=1")
for k, mac in (("s1_min", "SOne"), ("s2_pooled", "STwo"), ("s3_tagsetA", "SThree"), ("s4_T_pt", "SFour")):
    c = h2["cells"][k]
    add(f"hTwo{mac}B", c["b1"], neg(3), H, f"H2.cells.{k}.b1")
    add(f"hTwo{mac}Lo", c["ci1"][0], neg(3), H, f"H2.cells.{k}.ci1[0]")
    add(f"hTwo{mac}Hi", c["ci1"][1], neg(3), H, f"H2.cells.{k}.ci1[1]")
lz = h2["lod50"]
add("hTwoLodMatch", lz["n_abs_delta_le_1p75"], "{}", H, "H2.lod50.n_abs_delta_le_1p75")
add("hTwoLodBoth", lz["n_both"], "{}", H, "H2.lod50.n_both")
add("hTwoLodMed", lz["median_delta"], f(2), H, "H2.lod50.median_delta")
add("hTwoLodMin", lz["min_delta"], neg(2), H, "H2.lod50.min_delta")
add("hTwoLodMax", lz["max_delta"], f(2), H, "H2.lod50.max_delta")
dl = h2["desc_log2D"]["23.05"]
add("hTwoFracDltOne", dl["frac_D_lt1"], pct(1), H, "H2.desc_log2D.23.05.frac_D_lt1")
h3 = gh["H3"]
add("hThreeRout", h3["R_out_median"], f(2), H, "H3.R_out_median")
add("hThreeRin", h3["R_in_median"], f(2), H, "H3.R_in_median")
add("hThreeTemp", h3["R_out_temporal_median"], f(2), H, "H3.R_out_temporal_median")
add("hThreeFolds", h3["n_folds"], "{}", H, "H3.n_folds")
h4 = gh["H4"]
add("hFourFar", h4["far_ratio_median"], f(2), H, "H4.far_ratio_median")
add("hFourEtwo", h4["n_long30_E2"], "{}", H, "H4.n_long30_E2")
add("hFourEone", h4["n_long30_E1"], "{}", H, "H4.n_long30_E1")
h5 = gh["H5"]
add("hFiveDrop", h5["median_drop_pts"], f(1), H, "H5.median_drop_pts")
add("hFiveFrac", h5["frac_E2_after_first_24h_of_stream"], f(2), H, "H5.frac_E2_after_first_24h_of_stream")
h6 = gh["H6"]
add("hSixVal", h6["ratio_val"], f(2), H, "H6.ratio_val")
add("hSixEtwo", h6["ratio_E2"], f(2), H, "H6.ratio_E2")
add("hTwoTotalS", gh["timing_s"]["total"], "{:,.0f}", H, "timing_s.total")
# A1 (exploratory)
add("aOneNzero", a1["N0"], "{}", A, "N0")
add("aOneNboth", a1["n_detectors_both_finite"], "{}", A, "n_detectors_both_finite")
add("aOneIntCoef", a1["interaction"]["coef"], neg(3), A, "interaction.coef")
add("aOneIntLo", a1["interaction"]["ci90"][0], neg(3), A, "interaction.ci90[0]")
add("aOneIntHi", a1["interaction"]["ci90"][1], neg(3), A, "interaction.ci90[1]")
add("aOneSeed", a1["seed"], "{}", A, "seed")
for v, mac in (("22.04", "Ref"), ("23.05", "New")):
    for b, bm in (("<0", "Neg"), ("[0,2)", "Low"), ("[2,5)", "Mid"), (">=5", "High")):
        add(f"aOne{mac}{bm}", a1["bands"][v][b], "{}", A, f"bands.{v}.{b}")
# TEP
g = gt["G0_T"]
add("tCells", g["n_cells"], "{}", T, "G0_T.n_cells")
add("tFourLev", g["n_faults_4levels"], "{}", T, "G0_T.n_faults_4levels")
add("tPseudoPos", g["pseudo_pos"], f(3), T, "G0_T.pseudo_pos")
add("tPseudoDet", g["pseudo_det"], f(3), T, "G0_T.pseudo_det")
add("tDet", g["n_detectors"], "{}", T, "G0_T.n_detectors")
add("tCtrlMed", g["ctrl_med"], f(3), T, "G0_T.ctrl_med")
add("tHealthy", g["n_healthy"], "{}", T, "G0_T.n_healthy")
add("tTrainSeg", g["N_h"], "{}", T, "G0_T.N_h")
add("tHealthyMin", g["healthy_min_len"], "{}", T, "G0_T.healthy_min_len")
add("tRunsInCells", int(cells.n_runs.sum()), "{:,}", "l1t/run_tep/cells_main.csv", "sum(n_runs)")
add("tC", gt["c_main"], f(3), T, "c_main")
r1, r2 = gt["R1"], gt["R2"]
add("tROneRho", r1["rho"], f(3), T, "R1.rho")
add("tROneP", r1["p"], lambda v: "1.0\\times10^{-4}" if abs(v - 9.999e-5) < 1e-7 else f"{v:.1g}", T, "R1.p")
add("tROnePos", r1["n_pos"], "{}", T, "R1.n_pos")
add("tROneNonsat", r1["n_nonsat"], "{}", T, "R1.n_nonsat")
add("tROneSat", r1["n_saturated"], "{}", T, "R1.n_saturated")
add("tROneNf", r1["n_faults"], "{}", T, "R1.n_faults")
add("tRTwoRho", r2["rho"], f(3), T, "R2.rho")
add("tRTwoP", r2["p"], lambda v: "2.0\\times10^{-4}" if abs(v - 1.9998e-4) < 1e-7 else f"{v:.1g}", T, "R2.p")
add("tRThree", gt["R3"]["rho"], f(3), T, "R3.rho")
add("tROneS", gt["R1s"]["rho"], f(3), T, "R1s.rho")
add("tRTwoB", gt["R2b"]["rho"], f(3), T, "R2b.rho")
add("tRTwoBn", gt["R2b"]["n_faults"], "{}", T, "R2b.n_faults")
r4 = gt["R4"]
add("tRFourOk", r4["n_ok"], "{}", T, "R4.n_ok")
add("tRFourNeed", r4["need"], "{}", T, "R4.need")
w = {d: v["width"] for d, v in r4["per_detector"].items()}
add("tRFourMaxW", max(w.values()), f(2), T, "max(R4.per_detector.*.width)")
add("tRFourMaxWdet", max(w, key=w.get), "{}", T, "argmax(R4.per_detector.*.width)")
add("tRFourMinW", min(w.values()), f(2), T, "min(R4.per_detector.*.width)")
add("tSecs", gt["seconds_total"], "{:.0f}", T, "seconds_total")
pf1 = np.array([v for v in r1["per_fault"].values() if v is not None and np.isfinite(v)])
pf2 = np.array([v for v in r2["per_fault"].values() if v is not None and np.isfinite(v)])
add("tPfOneMed", float(np.median(pf1)), f(2), T, "median(R1.per_fault) [post hoc]")
add("tPfTwoMed", float(np.median(pf2)), f(2), T, "median(R2.per_fault) [post hoc]")
add("tPfTwoPos", int((pf2 > 0).sum()), "{}", T, "count(R2.per_fault>0) [post hoc]")
add("tPfTwoN", len(pf2), "{}", T, "len(R2.per_fault) [post hoc]")
med = cells.groupby("mag")[["det_rate", "log2D_med"]].median()
for mg, mm in ((25, "A"), (50, "B"), (75, "C"), (100, "D")):
    add(f"tDetMed{mm}", med.loc[mg, "det_rate"], f(3), "l1t/run_tep/cells_main.csv", f"median(det_rate | mag={mg})")
    add(f"tDoseMed{mm}", med.loc[mg, "log2D_med"], neg(3), "l1t/run_tep/cells_main.csv", f"median(log2D_med | mag={mg})")
add("tStopped", int(stopped.n_stopped.sum()), "{}", "l1t/run_tep/stopped_by_cell.csv", "sum(n_stopped)")
runs = pd.read_csv(TEP / "runs_main.csv"); runs = runs[np.isfinite(runs.log2D)]
bands = pd.cut(runs.log2D, [-np.inf, 0, 2, 5, np.inf], right=False, labels=["Neg", "Low", "Mid", "High"]).value_counts()
for b in ("Neg", "Low", "Mid", "High"):
    add(f"tBand{b}", int(bands[b]), "{:,}", "l1t/run_tep/runs_main.csv", f"count(log2D in band {b}) [post hoc descriptive]")
add("tBandMidPct", bands["Mid"] / len(runs), pct(1), "l1t/run_tep/runs_main.csv", "share(log2D in [2,5)) [post hoc descriptive]")
add("tNruns", len(runs), "{:,}", "l1t/run_tep/runs_main.csv", "count(finite log2D)")
lo = {d: v["lod50"] for d, v in r4["per_detector"].items()}
add("tLodMin", min(lo.values()), neg(2), T, "min(R4.per_detector.*.lod50)")
add("tLodMax", max(lo.values()), f(2), T, "max(R4.per_detector.*.lod50)")
sens = gt["sensitivity"]
for k, mac in (("s1_W100", "SOne"), ("s2_whole", "STwo"), ("s4_hour", "SFour"), ("s5_faults_ge3_levels", "SFive")):
    add(f"t{mac}ROne", sens[k]["R1"]["rho"], f(3), T, f"sensitivity.{k}.R1.rho")
    add(f"t{mac}RTwo", sens[k]["R2"]["rho"], f(3), T, f"sensitivity.{k}.R2.rho")
    add(f"t{mac}Ctrl", sens[k]["ctrl_med"], f(3), T, f"sensitivity.{k}.ctrl_med")
s6 = gt["s6_external_control"]
add("tSSixDet", s6["all"]["det_median"], f(3), T, "s6_external_control.all.det_median")
add("tSSixPos", s6["all"]["dose_pos"], f(3), T, "s6_external_control.all.dose_pos")
grp = next(v for k, v in gt["groups"].items() if "IDV8-12" in k)  # random-variation group
add("tRandOne", grp["R1_rho"], f(3), T, "groups.random_variation(IDV8-12).R1_rho")
add("tRandTwo", grp["R2_rho"], f(3), T, "groups.random_variation(IDV8-12).R2_rho")
add("tRandN", grp["n"], "{}", T, "groups.random_variation(IDV8-12).n")

# POST HOC bootstrap CIs (P3/posthoc/posthoc_ci.json, written by tools/posthoc_ci.py)
PH = "P3/posthoc/posthoc_ci.json"
ph = json.load(open(P3 / "posthoc" / "posthoc_ci.json", encoding="utf-8"))
add("phHOneLo", ph["H1"]["ci95_lo"], f(3), PH, "H1.ci95_lo")
add("phHOneHi", ph["H1"]["ci95_hi"], f(3), PH, "H1.ci95_hi")
add("phRThreeLo", ph["R3"]["ci95_lo"], f(3), PH, "R3.ci95_lo")
add("phRThreeHi", ph["R3"]["ci95_hi"], f(3), PH, "R3.ci95_hi")
add("phNboot", ph["H1"]["n_boot"], "{:,}", PH, "H1.n_boot")
add("phSeed", ph["H1"]["seed"], "{}", PH, "H1.seed")
add("phRThreeN", ph["R3"]["n"], "{}", PH, "R3.n")

# H3 per-fold medians (descriptive, released h3_session.csv; shuffled scheme)
h3s = pd.read_csv(ROOT / "l1" / "run_2305" / "h3_session.csv")
h3s = h3s[h3s.scheme == "i_shuffled"].groupby("heldout").ratio_heldout.median()
for i, (fo, mac) in enumerate(zip(["train1", "train2", "train3", "train4"], "ABCD")):
    add(f"hThreeFold{mac}", float(h3s[fo]), lambda v: f"{v:.3g}" if v < 10 else f"{v:.1f}", "l1/run_2305/h3_session.csv", f"median(ratio_heldout | scheme=i_shuffled, heldout={fo})")
bf2 = pd.read_csv(P3 / "posthoc2" / "a2_by_fault.csv")
add("pzMinDoseRho", float(bf2.rho_dose.min()), neg(1), "P3/posthoc2/a2_by_fault.csv", "min(rho_dose)")

# POST HOC round 2 (P3/posthoc2/posthoc2.json and CSVs, written by tools/posthoc2.py under NOTE_POSTHOC2.md)
P2 = "P3/posthoc2/posthoc2.json"
p2 = json.load(open(P3 / "posthoc2" / "posthoc2.json", encoding="utf-8"))
a = p2["A1a"]
add("pzLenRho", a["rho_length"], neg(2), P2, "A1a.rho_length")
add("pzLenLo", a["rho_length_ci95"][0], neg(2), P2, "A1a.rho_length_ci95[0]")
add("pzLenHi", a["rho_length_ci95"][1], neg(2), P2, "A1a.rho_length_ci95[1]")
add("pzDelta", a["delta_dose_minus_length"], f(2), P2, "A1a.delta_dose_minus_length")
add("pzDeltaLo", a["delta_ci95"][0], f(2), P2, "A1a.delta_ci95[0]")
add("pzDeltaHi", a["delta_ci95"][1], f(2), P2, "A1a.delta_ci95[1]")
add("pzPartial", p2["A1b"]["partial_rho_dose_given_length"], f(2), P2, "A1b.partial_rho_dose_given_length")
add("pzPartialLo", p2["A1b"]["ci95"][0], f(2), P2, "A1b.ci95[0]")
add("pzPartialHi", p2["A1b"]["ci95"][1], f(2), P2, "A1b.ci95[1]")
for k, mac in (("learned_sequential_10", "Learn"), ("simple_4", "Simple")):
    s = p2["A1c"][k]
    add(f"pz{mac}Rho", s["rho"], f(2), P2, f"A1c.{k}.rho")
    add(f"pz{mac}Lo", s["ci95"][0], f(2), P2, f"A1c.{k}.ci95[0]")
    add(f"pz{mac}Hi", s["ci95"][1], f(2), P2, f"A1c.{k}.ci95[1]")
    add(f"pz{mac}N", len(s["detectors"]), "{}", P2, f"A1c.{k}.len(detectors)")
add("pzSubP", max(p2["A1c"]["learned_sequential_10"]["p_one_sided"], p2["A1c"]["simple_4"]["p_one_sided"]),
    lambda v: "1.0\\times10^{-4}" if abs(v - 1 / 10001) < 1e-9 else f"{v:.2g}", P2, "max(A1c.*.p_one_sided)")
st = p2["A2a"]
for k, mac in (("cell:det_rate", "StratDet"), ("cell:log2D_med", "StratDose"), ("run:det_rate", "RunDet"), ("run:log2D", "RunDose")):
    add(f"pz{mac}", st[k]["rho_strat"], f(2), P2, f"A2a.{k}.rho_strat")
    add(f"pz{mac}Lo", st[k]["ci95"][0], f(2), P2, f"A2a.{k}.ci95[0]")
    add(f"pz{mac}Hi", st[k]["ci95"][1], f(2), P2, f"A2a.{k}.ci95[1]")
add("pzNf", st["cell:det_rate"]["n_faults"], "{}", P2, "A2a.cell:det_rate.n_faults")
b2 = p2["A2b"]
add("pzDetMono", b2["n_det_monotone"], "{}", P2, "A2b.n_det_monotone")
add("pzDoseMono", b2["n_dose_monotone"], "{}", P2, "A2b.n_dose_monotone")
add("pzDoseFlat", b2["n_dose_flat"], "{}", P2, "A2b.n_dose_flat")
grp2 = {g["group"]: g for g in b2["groups"]}
for gname, mac in (("unknown type (IDV16-20)", "Unk"), ("Bathelt (IDV21-28)", "Bat"), ("random variation (IDV8-12)", "Rand"), ("step (IDV1-7)", "Step")):
    add(f"pzFlat{mac}", grp2[gname]["n_dose_flat"], "{}", P2, f"A2b.groups[{gname}].n_dose_flat")
    add(f"pzN{mac}", grp2[gname]["n_faults"], "{}", P2, f"A2b.groups[{gname}].n_faults")
wt = {(r["window"], r["mag"]): r["share_D_below_1"] for r in p2["A2c"]["table"]}
for w, mac in (("R_main", "Main"), ("R_s1_W100", "SOne"), ("R_s2_whole", "STwo")):
    add(f"pzBelow{mac}A", wt[(w, 25)], pct(0), P2, f"A2c.share_D_below_1[{w}, 25]")
    add(f"pzBelow{mac}D", wt[(w, 100)], pct(0), P2, f"A2c.share_D_below_1[{w}, 100]")
a3 = p2["A3a"]
add("pzHaiCommonOk", a3["common_ruler_A1_n_ok"], "{}", P2, "A3a.common_ruler_A1_n_ok")
add("pzHaiOwnOk", a3["own_ruler_R4_n_ok"], "{}", P2, "A3a.own_ruler_R4_n_ok")
b3 = p2["A3b"]
add("pzSubMed", b3["median_n_ok"], "{:.0f}", P2, "A3b.median_n_ok")
add("pzSubLo", b3["p05_p95_n_ok"][0], "{:.0f}", P2, "A3b.p05_p95_n_ok[0]")
add("pzSubHi", b3["p05_p95_n_ok"][1], "{:.0f}", P2, "A3b.p05_p95_n_ok[1]")
add("pzSubShare", b3["share_draws_n_ok_ge_8"], pct(0), P2, "A3b.share_draws_n_ok_ge_8")
add("pzSubBoot", b3["bootstrap_resamples_per_draw"], "{}", P2, "A3b.bootstrap_resamples_per_draw")
# A3d robustness of A3b (post hoc, addendum 2 of NOTE_POSTHOC2.md)
P2D = "P3/posthoc2/a3d.json"
d3 = json.load(open(P3 / "posthoc2" / "a3d.json", encoding="utf-8"))
for tag, mac in (("V2_unpenalised", "Un"), ("V3a_profile_C10", "Prof"), ("V3b_profile_unpenalised", "ProfUn")):
    add(f"pzD{mac}Med", d3[tag]["median_n_ok"], "{:.0f}", P2D, f"{tag}.median_n_ok")
    add(f"pzD{mac}Lo", d3[tag]["p05_p95_n_ok"][0], "{:.0f}", P2D, f"{tag}.p05_p95_n_ok[0]")
    add(f"pzD{mac}Hi", d3[tag]["p05_p95_n_ok"][1], "{:.0f}", P2D, f"{tag}.p05_p95_n_ok[1]")
hp = d3["hai_profile_own_ruler"]
for band, mac in (("<0", "Neg"), ("[0,2)", "Low"), ("[2,5)", "Mid"), (">=5", "High")):
    add(f"pzDHai{mac}", hp[band], "{}", P2D, f"hai_profile_own_ruler[{band}]")
c3 = p2["A3c"]["detectors_by_band"]
add("pzTepLodLow", c3.get("[0,2)", 0), "{}", P2, "A3c.detectors_by_band[0,2)")
add("pzSeedTwo", 20261220, "{}", "P3/posthoc2/NOTE_POSTHOC2.md", "seed")

# A1e max|z| baseline (post hoc, addendum 1 of NOTE_POSTHOC2.md)
PZ = "P3/posthoc2/a1e_maxz.json"
ze = json.load(open(P3 / "posthoc2" / "a1e_maxz.json", encoding="utf-8"))
add("pzZRho", ze["rho_maxz"], neg(2), PZ, "rho_maxz")
add("pzZLo", ze["rho_maxz_ci95"][0], neg(2), PZ, "rho_maxz_ci95[0]")
add("pzZHi", ze["rho_maxz_ci95"][1], neg(2), PZ, "rho_maxz_ci95[1]")
add("pzZDelta", ze["delta_dose_minus_maxz"], neg(2), PZ, "delta_dose_minus_maxz")
add("pzZDeltaLo", ze["delta_ci95"][0], neg(2), PZ, "delta_ci95[0]")
add("pzZDeltaHi", ze["delta_ci95"][1], neg(2), PZ, "delta_ci95[1]")
add("pzZPartial", ze["partial_rho_dose_given_maxz"], neg(2), PZ, "partial_rho_dose_given_maxz")
add("pzZPartialLo", ze["partial_ci95"][0], neg(2), PZ, "partial_ci95[0]")
add("pzZPartialHi", ze["partial_ci95"][1], neg(2), PZ, "partial_ci95[1]")
add("pzZDoseZ", ze["rho_dose_maxz"], neg(2), PZ, "rho_dose_maxz")
add("pzSeedThree", ze["seed"], "{}", PZ, "seed")

# Design constants: thresholds, forecasts and seeds as written in the hashed plans (value, source, section).
PRE = "l1/PREREG_L1_N03.md"; APX = "l1t/PREREG_APPENDIX_TEP.md"
CONST = [
    ("cPassHOne", "0.50", PRE, "sec. 4, H1 rule"),
    ("cLodTol", "1.75", PRE, "sec. 4, H2 secondary rule"),
    ("cSeedDet", "20261203", PRE, "sec. 16, seeds"),
    ("cSeedPseudo", "20261204", PRE, "sec. 16, seeds"),
    ("cSeedTest", "20261206", PRE, "sec. 16, seeds"),
    ("cPassROne", "0.50", APX, "T6, R1 rule"),
    ("cPassRTwo", "0.60", APX, "T6, R2 rule"),
    ("cFailRho", "0.30", APX, "T6, R1/R2 fail rule (also PREREG sec. 4 artefact cell)"),
    ("cRFourWidth", "3.5", APX, "T6, R4 rule"),
    ("cCtrlMax", "0.30", APX, "T6, G0-T control condition"),
    ("cROneFc", "0.6", APX, "T6, R1 forecast"),
    ("cROneLo", "0.3", APX, "T6, R1 forecast interval"),
    ("cROneHi", "0.85", APX, "T6, R1 forecast interval"),
    ("cRTwoFc", "0.7", APX, "T6, R2 forecast"),
    ("cRTwoLo", "0.4", APX, "T6, R2 forecast interval"),
    ("cRTwoHi", "0.9", APX, "T6, R2 forecast interval"),
    ("cRThreeFc", "0.7", APX, "T6, R3 forecast"),
    ("cWinTep", "20", APX, "T2, event window"),
    ("cNomSix", "0.00108", APX, "T4, NOM6 = 0.0010818796680211625"),
    ("cPilotA", "0.74", PRE, "sec. 4, H1 row: pilot rho on HAI 20.07"),
    ("cPilotB", "0.77", PRE, "sec. 4, H1 row: pilot rho on HAI 21.03"),
    ("cPilotC", "0.77", PRE, "sec. 4, H1 row: pilot rho on HAI 22.04"),
    ("cBudgetB", "6", PRE, "sec. 10, H4/H6 budget B = 6 (main threshold T_orc_E2 at lambda*(6))"),
    ("cProntoSeg", "19", "l1p/PA_REPORT_N03.md", "sec. 3, main rule"),
    ("cProntoTests", "3", "l1p/PA_REPORT_N03.md", "sec. 3, main rule"),
]
with open(P3 / "manuscript" / "constants.tex", "w", encoding="utf-8", newline="\n") as fh:
    fh.write("% Auto-generated by tools/make_numbers.py: design constants as written in the hashed plans. Do not edit.\n")
    for mac, s, _, _ in CONST:
        fh.write(f"\\newcommand{{\\{mac}}}{{{s}}}\n")
N += [(m_, s_, src_, key_) for m_, s_, src_, key_ in CONST]

out = P3 / "manuscript" / "numbers.tex"
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("% Auto-generated by tools/make_numbers.py from released result files. Do not edit.\n")
    cnames = {c[0] for c in CONST}
    for mac, s, _, _ in N:
        if mac not in cnames:
            fh.write(f"\\newcommand{{\\{mac}}}{{{s}}}\n")
print(f"{len(N)} macros -> {out.relative_to(P3)}")

if "--trace" in sys.argv:
    tex = (P3 / "manuscript" / "main.tex").read_text(encoding="utf-8")
    body = re.sub(r"(?m)^%.*$", "", tex)
    sents = re.split(r"(?<=[.;:])\s+|\n\s*\n|\\\\", body)
    rows, unused = [], []
    for mac, s, src, key in N:
        pat = re.compile(r"\\" + mac + r"(?![A-Za-z])")
        hits = [re.sub(r"\s+", " ", x).strip() for x in sents if pat.search(x)]
        if not hits:
            unused.append(mac); continue
        for h in hits:
            rows.append(dict(number=s, macro="\\" + mac, sentence=h[:400], source_file=src, key=key))
    for fig, src, key in (("fig_main.pdf", "l1/run_2305/h1_attacks_main.csv; l1t/run_tep/cells_main.csv", "log2D,p; log2D_med,det_rate"),
                          ("fig_tep_levels.pdf", "l1t/run_tep/cells_main.csv", "idv,mag,det_rate"),
                          ("fig_dose_bands.pdf", "l1/run_2305/h2_attacks_main.csv; l1t/run_tep/runs_main.csv", "version,log2D; log2D")):
        rows.append(dict(number="(figure)", macro="", sentence=fig, source_file=src, key=key))
    with open(P3 / "NUMBERS_TRACE.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["number", "macro", "sentence", "source_file", "key"])
        wr.writeheader(); wr.writerows(rows)
    lit = re.findall(r"(?<![\\{\w.])\d+\.\d+", body)
    print(f"trace rows {len(rows)}; macros unused {len(unused)}: {unused}")
    print("decimal literals typed in main.tex (check):", sorted(set(lit))[:60])
