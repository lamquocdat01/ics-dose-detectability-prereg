"""OPENING N10 - Pilot 1 (option i), version 2: label-boundary audit (start + end of attack segments) on HAI 21.03 and 22.04.
EXPLORATORY (both releases have already been seen). 20.07/23.05 not opened.
Version 1 (moloi/v1_order_mapping/) took tags from the 'points' column of the PDF table by row order; the 22.04 table has rows whose points column
does not match the scenario code (A304 P3-LC-CO2PV1 lists P1_LCV01D/P1_LIT01; A305 P1-LC-CO1-ST lists P3_LCV01D; A306 P1-PC-CO1 lists P1_LCV01D)
-> version 2 infers tags from the SCENARIO CODE (controller + variable) via the fixed CTRL dictionary below; segment<->row mapping for 22.04 from
s0b/attack_match_2204.csv (time match); 21.03 by order (50/50 match subsystem labels, s0b/attack_targets.csv).
Tag groups: manip = manipulated points (SP/CO + PV if spoofed); resp = PV of the attacked loop when the PV is NOT spoofed.
Two deviation criteria (run together):
 T: |x_t - median(x[s-900:s-300))| > q99.5 of the same quantity on train (floor = quantisation step)          [conservative; PRIMARY from 04-12 after pilot]
 E: x_t outside the envelope [min, max] of x[s-900:s-300) by more than margin m = max(step, 2% of pooled two-release train range)  [sensitive; SECONDARY: positive on pseudo-labels 17-38 %]
 deviation = exceedance for >= 5 consecutive samples.
 (a) onset_off = first deviation in [s-300, e] - s   (negative: deviation before label; positive: deviation after label start)
 (b) end_off  = return time (no deviation for 60 s continuously) after the last deviation within the label - (e+1)  (positive: tail after label; negative: label over-covers)
 post_redev = deviation recurs within 0-5 minutes after the label.
Pseudo control: 500 pseudo-labels/release in background regions (>= 30 minutes after a label ends, >= 5 minutes before the next label), tag + length drawn from real attacks.
Usage: python moloi_boundary.py [q_T] [margin_E]   (default 0.995 0.02)"""
import sys, re, json
import numpy as np, pandas as pd
from common import *

Q = float(sys.argv[1]) if len(sys.argv) > 1 else 0.995
MARG = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
OUT = PROJ / "moloi"; OUT.mkdir(exist_ok=True)
SUF = "" if (Q == 0.995 and MARG == 0.02) else f"_q{str(Q).replace('0.', '')}_m{str(MARG).replace('0.', '')}"
# controller -> variable -> tag, per version (22.04 names; 21.03 P2 names differ). PV2: not mapped (no unique tag) -> noted.
CTRL = {
    "P1-PC": dict(SP1="P1_B2016", CO1="P1_PCV01D", PV1="P1_PIT01", resp="P1_PIT01"),
    "P1-FC": dict(SP1="P1_B3005", CO1="P1_FCV03D", PV1="P1_FT03", resp="P1_FT03"),
    "P1-LC": dict(SP1="P1_B3004", CO1="P1_LCV01D", PV1="P1_LIT01", resp="P1_LIT01"),
    "P1-TC": dict(SP1="P1_B4002", CO1="P1_FCV01D", PV1="P1_TIT01", resp="P1_TIT01"),
    "P1-CC": dict(SP1="P1_PP04SP", CO1="P1_PP04", PV1="P1_TIT03", resp="P1_TIT03"),
    "P2-SC": dict(SP1="P2_AutoSD", SP2="P2_ManualSD", CO1="P2_SCO", PV1="P2_SIT01", resp="P2_SIT01"),
    "P2-TC": dict(SP1="P2_VTR01", SP2="P2_VTR02", SP3="P2_RTR", resp_SP1="P2_VIBTR01", resp_SP2="P2_VIBTR02", resp_SP3="P2_SIT01"),
    "P3-LC": dict(CO1="P3_LCP01D", CO2="P3_LCV01D", PV1="P3_LIT01", resp="P3_LIT01"),
}
REN2103 = {"P2_AutoSD": "P2_ASD", "P2_ManualSD": "P2_MSD", "P2_SCO": "P2_CO_rpm"}  # 21.03 names; VIBTRn absent in 21.03
tech = (DATA / "hai_tech.txt").read_text(encoding="utf-8", errors="replace").splitlines()

def section(lo_line, hi_line):
    lo = next(i for i, l in enumerate(tech) if l.startswith(lo_line))
    hi = next(i for i, l in enumerate(tech) if i > lo and l.startswith(hi_line))
    return tech[lo:hi]

SC_RE = re.compile(r"\b(AP\d+)\s+(P\d-[A-Z]{2})-\s?([A-Z0-9]+(?:-[A-Z]{2}\d*)?)")
def parse_rows(lines):
    rows = []
    for l in lines:
        m = re.match(r"^\s*(\d+)\s+(A\d{3})\b", l) or re.match(r"^\s*()(A\d{3})\s+AP\d+", l)
        if m:
            rows.append(dict(id=m.group(2), sc=[]))
        for ap, ctl, code in SC_RE.findall(l):
            if rows: rows[-1]["sc"].append((ctl, code))
    for i, r in enumerate(rows):  # layout fix (same fixed rule as s0b_a0_targets.py)
        if len(r["sc"]) > 2 and i + 1 < len(rows) and len(rows[i + 1]["sc"]) == 0:
            rows[i + 1]["sc"] = r["sc"][2:]; r["sc"] = r["sc"][:2]
    return {r["id"]: r for r in rows}, [r["id"] for r in rows]

def code_tags(ctl, code, ver):
    """-> (manip, resp, var_set, pv_spoof, st, lt, note)"""
    base, *suf = code.split("-")
    toks = re.findall(r"(SP|CO|CV|PV)(\d)", base)
    D = CTRL.get(ctl, {}); manip, resp, var, note = [], [], set(), ""
    pv = any(t == "PV" for t, _ in toks)
    for t, n in toks:
        t = "CO" if t == "CV" else t; key = f"{t}{n}"
        if t in ("SP", "CO"):
            var.add(t)
            if key in D: manip.append(D[key])
            else: note += f" no-map:{ctl}-{key}"
            if ctl == "P2-TC" and f"resp_{key}" in D: resp.append(D[f"resp_{key}"])
        else:
            if key in D: manip.append(D[key])
            else: note += f" no-map:{ctl}-{key}"
    if not pv and "resp" in D: resp.append(D["resp"])
    if ver == "hai2103":
        manip = [REN2103.get(x, x) for x in manip]; resp = [REN2103.get(x, x) for x in resp]
    return manip, resp, var, pv, any(s.startswith("ST") for s in suf), any(s.startswith("LT") for s in suf), note.strip()

def step_of(x):
    u = np.unique(x[np.isfinite(x)]); d = np.diff(u); d = d[d > 0]
    return float(d.min()) if len(d) else 1.0

def runfilter(b, k=5):
    out = np.zeros_like(b)
    for s_, e_ in runs(b):
        if e_ - s_ + 1 >= k: out[s_:e_ + 1] = True
    return out

def first_quiet(devG, start, W=60):
    if start >= len(devG): return None
    q = ~devG[start:]
    if len(q) < W: return None
    c = np.cumsum(np.r_[0, q.astype(int)]); s = c[W:] - c[:-W]
    h = np.where(s == W)[0]
    return int(start + h[0]) if len(h) else None

# ---------------- load both versions ----------------
DATA_V = {}
for ver in ("hai2103", "hai2204"):
    V = VERSIONS[ver]
    te_list = [load(ver, n) for n in V["test"]]; tr_list = [load(ver, n) for n in V["train"]]
    DATA_V[ver] = (te_list, tr_list)
def train_vals(ver, t):
    return np.concatenate([d[t].values for d in DATA_V[ver][1]]).astype(np.float64)
pooled_range = {}
for ver in DATA_V:
    for t in tag_cols(DATA_V[ver][0][0]):
        pooled_range.setdefault(t, []).append(train_vals(ver, t))
pooled_range = {t: float(np.ptp(np.concatenate(v))) for t, v in pooled_range.items()}

RES, PSE, TOLS, META = [], [], [], {}
M22 = pd.read_csv(PROJ / "s0b" / "attack_match_2204.csv", dtype=str)
for ver, lo_l, hi_l in (("hai2103", "HAI 21.03 includes", "HAI 20.07 includes"), ("hai2204", "HAI 22.04 includes", "HAI 21.03 includes")):
    V = VERSIONS[ver]; VN = {"hai2103": "21.03", "hai2204": "22.04"}[ver]
    rows, order = parse_rows(section(lo_l, hi_l))
    te_list, tr_list = DATA_V[ver]
    TAGS = tag_cols(te_list[0]); tagset = set(TAGS)
    te = pd.concat(te_list, ignore_index=True); X = te[TAGS].values.astype(np.float64)
    fid = np.concatenate([np.full(len(d), i) for i, d in enumerate(te_list)]); N = len(te)
    f_start = np.r_[0, np.cumsum([len(d) for d in te_list])[:-1]]; f_end = np.cumsum([len(d) for d in te_list])
    L0 = te[V["label"]].values.astype(np.int8)
    segs = runs(L0 == 1)
    att = []
    for k, (s, e) in enumerate(segs):
        if ver == "hai2103":
            rid = order[k]; mstat = "order(subsystems 50/50)"
        else:
            rid = M22.table_id[k] if isinstance(M22.table_id[k], str) else ""; mstat = M22.match_status[k]
        r = rows.get(rid); manip, resp, var, codes, pv, st, lt, notes = [], [], set(), [], False, False, False, []
        for ctl, code in (r["sc"] if r else []):
            m_, r_, v_, p_, s_, l_, n_ = code_tags(ctl, code, ver)
            manip += m_; resp += r_; var |= v_; pv |= p_; st |= s_; lt |= l_; codes.append(f"{ctl}-{code}")
            if n_: notes.append(n_)
        miss = [t for t in manip + resp if t not in tagset]
        manip = [t for t in dict.fromkeys(manip) if t in tagset]; resp = [t for t in dict.fromkeys(resp) if t in tagset and t not in manip]
        if miss: notes.append("absent:" + ",".join(dict.fromkeys(miss)))
        att.append(dict(k=k, s=s, e=e, f=fid[s], row_id=rid, match=mstat, codes=";".join(codes), var=";".join(sorted(var)), pv_spoof=pv,
                        st=st, lt=lt, manip=manip, resp=resp, note=" ".join(notes)))
    for i, a in enumerate(att):
        a["stop"] = att[i + 1]["s"] if i + 1 < len(att) and att[i + 1]["f"] == a["f"] else f_end[a["f"]]
        a["prev_e"] = att[i - 1]["e"] if i > 0 and att[i - 1]["f"] == a["f"] else None
    need = sorted({t for a in att for t in a["manip"] + a["resp"]})
    tolT, margE = {}, {}
    for t in need:
        st_ = []
        for d in tr_list:
            x = pd.Series(d[t].values.astype(np.float64))
            med = x.rolling(600, min_periods=600).median().shift(300)
            st_.append((x - med).abs().dropna().values)
        st_ = np.concatenate(st_); stp = step_of(train_vals(ver, t))
        tolT[t] = max(float(np.quantile(st_, Q)), stp); margE[t] = max(stp, MARG * pooled_range[t])
        TOLS.append(dict(version=VN, tag=t, tol_T=tolT[t], marg_E=margE[t], step=stp, train_range=float(np.ptp(train_vals(ver, t))),
                         pooled_range=pooled_range[t], tolT_over_range=tolT[t] / max(pooled_range[t], 1e-12)))
    ci = {t: TAGS.index(t) for t in need}

    def measure(s, e, stop, f, tags, crit):
        if not tags: return None
        r0, r1 = s - 900, s - 300
        if r0 < f_start[f]: return "noref"
        cap = min(stop, e + 1 + 3600)
        J = [ci[t] for t in tags]; ref = X[r0:r1][:, J]; seg = X[r1:cap][:, J]
        if crit == "T":
            dev = np.abs(seg - np.median(ref, 0)) > np.array([tolT[t] for t in tags])
        else:
            m = np.array([margE[t] for t in tags])
            dev = (seg < ref.min(0) - m) | (seg > ref.max(0) + m)
        dev = np.stack([runfilter(dev[:, j]) for j in range(dev.shape[1])], 1)
        devG = dev.any(1)
        o0, o1 = 300, e - s + 300
        lab = devG[o0:o1 + 1]; impact = bool(lab.any())
        hit = np.where(devG[:o1 + 1])[0]
        res = dict(pre_dev=bool(devG[:300].any()), impact=impact, onset_off=int(hit[0]) - 300 if len(hit) else np.nan,
                   end_off=np.nan, end_cens=0, onset_tag=tags[int(np.argmax(dev[int(hit[0])]))] if len(hit) else "")
        if impact:
            Lr = o0 + int(np.where(lab)[0][-1]); q = first_quiet(devG, Lr + 1)
            if q is None: res["end_off"] = (cap - r1) - (o1 + 1); res["end_cens"] = 1
            else: res["end_off"] = q - (o1 + 1)
        pe0 = o1 + 1; pe1 = min(pe0 + 300, len(devG))
        res["post_redev_5min"] = bool(devG[pe0:pe1].any()) if pe1 > pe0 else np.nan
        return res

    for a in att:
        for crit in ("E", "T"):
            for grp in ("manip", "resp"):
                m = measure(a["s"], a["e"], a["stop"], a["f"], a[grp], crit)
                row = dict(version=VN, crit=crit, seg=a["k"] + 1, row_id=a["row_id"], match=a["match"], codes=a["codes"], var=a["var"],
                           pv_spoof=a["pv_spoof"], st=a["st"], lt=a["lt"], group=grp, tags=";".join(a[grp]), label_len=a["e"] - a["s"] + 1,
                           gap_prev_s=(a["s"] - a["prev_e"] - 1) if a["prev_e"] is not None else np.nan,
                           post_avail_s=int(a["stop"] - a["e"] - 1), start_time=str(te.iloc[a["s"], 0]), note=a["note"])
                if m is None: row.update(status="no_tags")
                elif m == "noref": row.update(status="no_reference")
                else: row.update(status="ok", **m)
                RES.append(row)
    dist_prev = np.full(N, np.inf); dist_next = np.full(N, np.inf)
    for a in att:
        r_ = np.arange(a["e"] + 1, a["stop"]); dist_prev[r_] = np.minimum(dist_prev[r_], r_ - a["e"])
        lo_ = a["prev_e"] + 1 if a["prev_e"] is not None else f_start[a["f"]]
        r2 = np.arange(lo_, a["s"]); dist_next[r2] = np.minimum(dist_next[r2], a["s"] - r2)
    base = (L0 == 0) & (dist_prev >= 1800) & (dist_next >= 300)
    bruns = runs(base); g = np.random.default_rng(SEED); n_ok = 0; tries = 0
    while n_ok < 500 and tries < 100000:
        tries += 1
        j = int(g.integers(0, len(att))); a = att[j]; L = a["e"] - a["s"] + 1
        if not (a["manip"] or a["resp"]): continue
        cand = [(s_, e_) for s_, e_ in bruns if e_ - s_ + 1 >= 900 + L + 600]
        if not cand: continue
        s_, e_ = cand[int(g.integers(0, len(cand)))]
        p = int(g.integers(s_ + 900, e_ - L - 600 + 2)); ee = p + L - 1; f = fid[p]
        for crit in ("E", "T"):
            for grp in ("manip", "resp"):
                m = measure(p, ee, min(ee + 1 + 600, f_end[f]), f, a[grp], crit)
                if isinstance(m, dict):
                    PSE.append(dict(version=VN, crit=crit, pseudo=n_ok, template_seg=j + 1, group=grp, label_len=L, var=a["var"], **m))
        n_ok += 1
    META[VN] = dict(n_rows_parsed=len(rows), n_segments=len(segs), n_pseudo=n_ok, tags_measured=need,
                    n_time_ok=int(sum(1 for a in att if a["match"] in ("time_ok", "order(subsystems 50/50)"))))

R = pd.DataFrame(RES); P = pd.DataFrame(PSE); T = pd.DataFrame(TOLS)
R.to_csv(OUT / f"boundary_attacks{SUF}.csv", index=False); P.to_csv(OUT / f"boundary_pseudo{SUF}.csv", index=False)
T.to_csv(OUT / f"boundary_tolerances{SUF}.csv", index=False)

# ---------------- summary + bootstrap ----------------
rng = np.random.default_rng(SEED); NB = 2000
def bs(x, fn):
    x = np.asarray(x, float)
    if len(x) == 0: return (np.nan, np.nan)
    b = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(NB)]
    return tuple(np.round(np.nanquantile(b, [.025, .975]), 2))
def pct(x): x = np.asarray(x, float); return 100 * np.mean(x) if len(x) else np.nan
OKM = ("time_ok", "order(subsystems 50/50)")
S, CON = [], []
for crit in ("E", "T"):
    for subset in ("time_ok", "all"):
        for VN in ("21.03", "22.04"):
            for grp in ("manip", "resp"):
                r = R[(R.crit == crit) & (R.version == VN) & (R.group == grp) & (R.status == "ok")]
                if subset == "time_ok": r = r[r.match.isin(OKM)]
                p = P[(P.crit == crit) & (P.version == VN) & (P.group == grp)]
                im = r[r.impact == True]
                S.append(dict(crit=crit, subset=subset, version=VN, group=grp, n_attacks=len(r), n_impact=len(im),
                              pct_impact=pct(r.impact.astype(bool)), pct_impact_ci=bs(r.impact.astype(float), lambda v: 100 * v.mean()),
                              pct_impact_pseudo=pct(p.impact.astype(bool)),
                              pct_pre_dev=pct(r.pre_dev.astype(bool)), pct_pre_dev_pseudo=pct(p.pre_dev.astype(bool)),
                              onset_median=im.onset_off.median(), onset_ci=bs(im.onset_off, np.median),
                              onset_p25=im.onset_off.quantile(.25), onset_p75=im.onset_off.quantile(.75),
                              pct_onset_before_label=pct(im.onset_off < 0), pct_onset_gt30s=pct(im.onset_off > 30),
                              end_median=im.end_off.median(), end_ci=bs(im.end_off, np.median),
                              end_p25=im.end_off.quantile(.25), end_p75=im.end_off.quantile(.75),
                              pct_tail_gt0=pct(im.end_off > 0), pct_tail_gt0_ci=bs((im.end_off > 0).astype(float), lambda v: 100 * v.mean()),
                              pct_tail_gt60=pct(im.end_off > 60), pct_overhang_le_m60=pct(im.end_off <= -60),
                              pct_overhang_ci=bs((im.end_off <= -60).astype(float), lambda v: 100 * v.mean()), pct_end_cens=pct(im.end_cens == 1),
                              pct_post_redev5=pct(r.post_redev_5min.dropna().astype(bool)), pct_post_redev5_pseudo=pct(p.post_redev_5min.dropna().astype(bool))))
            sub = R[(R.crit == crit) & (R.status == "ok") & (R.group == grp)]
        for grp in ("manip", "resp"):
            base = R[(R.crit == crit) & (R.group == grp) & (R.status == "ok")]
            if subset == "time_ok": base = base[base.match.isin(OKM)]
            A_ = base[base.version == "21.03"]; B_ = base[base.version == "22.04"]
            for name, col, fn, only_imp in (("pct_impact", "impact", lambda v: 100 * np.mean(v), False),
                                            ("median_onset_off", "onset_off", np.median, True),
                                            ("pct_tail_gt0", "end_off", lambda v: 100 * np.mean(v > 0), True),
                                            ("median_end_off", "end_off", np.median, True),
                                            ("pct_overhang_le_m60", "end_off", lambda v: 100 * np.mean(v <= -60), True),
                                            ("pct_post_redev5", "post_redev_5min", lambda v: 100 * np.mean(v), False)):
                a_ = A_[A_.impact == True] if only_imp else A_; b_ = B_[B_.impact == True] if only_imp else B_
                xa = a_[col].dropna().astype(float).values; xb = b_[col].dropna().astype(float).values
                if len(xa) == 0 or len(xb) == 0: continue
                bd = [fn(xb[rng.integers(0, len(xb), len(xb))]) - fn(xa[rng.integers(0, len(xa), len(xa))]) for _ in range(NB)]
                CON.append(dict(crit=crit, subset=subset, group=grp, stat=name, v2103=fn(xa), v2204=fn(xb), diff_2204_minus_2103=fn(xb) - fn(xa),
                                ci_lo=np.quantile(bd, .025), ci_hi=np.quantile(bd, .975), n2103=len(xa), n2204=len(xb)))
SUM = pd.DataFrame(S); SUM.to_csv(OUT / f"boundary_summary{SUF}.csv", index=False)
CONd = pd.DataFrame(CON); CONd.to_csv(OUT / f"boundary_version_contrast{SUF}.csv", index=False)
BY = []
for (crit, VN, grp, var), g_ in R[(R.status == "ok") & (R.impact == True) & R.match.isin(OKM)].groupby(["crit", "version", "group", "var"]):
    BY.append(dict(crit=crit, version=VN, group=grp, var=var, n=len(g_), end_median=g_.end_off.median(), pct_tail_gt0=100 * (g_.end_off > 0).mean(),
                   pct_overhang_le_m60=100 * (g_.end_off <= -60).mean(), onset_median=g_.onset_off.median()))
pd.DataFrame(BY).to_csv(OUT / f"boundary_by_type{SUF}.csv", index=False)
json.dump(META, open(OUT / f"boundary_meta{SUF}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
cols = ["crit", "subset", "version", "group", "n_attacks", "n_impact", "pct_impact", "pct_impact_pseudo", "pct_pre_dev", "pct_pre_dev_pseudo", "onset_median",
        "onset_ci", "pct_onset_before_label", "end_median", "end_ci", "pct_tail_gt0", "pct_overhang_le_m60", "pct_post_redev5", "pct_post_redev5_pseudo"]
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "tags_measured"} for k, v in META.items()}))
print(SUM[cols].round(1).to_string()); print(CONd.round(1).to_string())
