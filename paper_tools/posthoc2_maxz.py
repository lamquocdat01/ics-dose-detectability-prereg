"""A1e (post hoc, exploratory): max|z| baseline on HAI 23.05, exactly as in Addendum 1 of P3/posthoc2/NOTE_POSTHOC2.md.

Usage: python posthoc2_maxz.py <raw_2305 directory>
Checks SHA-256 of the raw files against l1/run_2305/load_manifest.json before reading them, checks that the label runs
reproduce s and e of every attack in h1_attacks_main.csv, then computes max|z| and the statistics. Changes no gate label.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
OUT = P3 / "posthoc2"
RAW = Path(sys.argv[1])
NB, SEED = 2000, 20261222

# the note with addendum 1 must be unchanged since it was hashed
lines = (OUT / "NOTE_POSTHOC2_HASH.txt").read_text(encoding="ascii").splitlines()
rec = [l for l in lines if "addendum 1" in l][0].split()[0]
assert hashlib.sha256((OUT / "NOTE_POSTHOC2.md").read_bytes()).hexdigest() == rec, "NOTE_POSTHOC2.md (with addendum 1) changed after hashing"

man = json.load(open(ROOT / "l1" / "run_2305" / "load_manifest.json", encoding="utf-8"))
# 1) hashes before reading any content
for r in man["raw_sha256"]:
    h = hashlib.sha256()
    with open(RAW / r["file"], "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    assert h.hexdigest() == r["sha256"], f"SHA-256 mismatch: {r['file']} -> stop"
print("sha256: all", len(man["raw_sha256"]), "files match the manifest")

TAGS = man["tags"]
low = {t.lower(): t for t in TAGS}


def read_data(name):
    d = pd.read_csv(RAW / name, sep=",", skipinitialspace=True)
    d.columns = [str(c).strip() for c in d.columns]
    t = pd.to_datetime(d[d.columns[0]].astype(str).str.strip(), format="%Y-%m-%d %H:%M:%S")
    d = d.rename(columns={c: low[c.lower()] for c in d.columns[1:] if c not in TAGS and c.lower() in low})
    X = d[TAGS].apply(pd.to_numeric, errors="coerce").ffill().bfill().astype(np.float64)
    return t.values, X


def read_label(name):
    d = pd.read_csv(RAW / name, sep=",", skipinitialspace=True)
    d.columns = [str(c).strip() for c in d.columns]
    s = d[d.columns[0]].astype(str).str.strip()
    try:
        t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S").values; res = "second"
    except Exception:
        t = pd.to_datetime(s, format="%Y-%m-%d %H:%M").values; res = "minute"
    col = [c for c in d.columns[1:] if c.lower() in ("attack", "label")]
    col = col[0] if col else d.columns[1]
    return t, d[col].astype(int).values.astype(np.int8), res


# 2) train mean and sd (pooled, ddof = 0)
n = 0; s1 = np.zeros(len(TAGS)); s2 = np.zeros(len(TAGS))
for f in man["files"]:
    if f["name"].startswith("train"):
        _, X = read_data(f["file"]); assert len(X) == f["n_rows"], f["file"]
        v = X.values; n += len(v); s1 += v.sum(0)
mean = s1 / n
for f in man["files"]:
    if f["name"].startswith("train"):
        _, X = read_data(f["file"]); s2 += ((X.values - mean) ** 2).sum(0)
sd = np.sqrt(s2 / n)
ok_tag = sd > 0
print("train rows", n, "; tags with sd = 0:", int((~ok_tag).sum()), [t for t, o in zip(TAGS, ok_tag) if not o])

# 3) test stream (test1 then test2) with labels joined by row position, checked as in load_raw
Xs, Ls = [], []
for f in man["files"]:
    if f["name"].startswith("test"):
        t, X = read_data(f["file"]); assert len(X) == f["n_rows"], f["file"]
        lf = "label-" + f["name"] + ".csv"
        lt, lv, res = read_label(lf)
        assert len(lt) == len(t), lf
        if res == "minute":
            assert (lt.astype("datetime64[m]") == t.astype("datetime64[m]")).all(), lf
        else:
            assert (lt == t).all(), lf
        Xs.append(X.values); Ls.append(lv)
X = np.vstack(Xs); L = np.concatenate(Ls)
b = np.diff(np.r_[0, (L == 1).astype(int), 0])
segs = list(zip(np.where(b == 1)[0], np.where(b == -1)[0] - 1))

H = pd.read_csv(ROOT / "l1" / "run_2305" / "h1_attacks_main.csv")
H = H[np.isfinite(H.log2D)].reset_index(drop=True)
for r in H.itertuples():
    assert (segs[r.id - 1][0], segs[r.id - 1][1]) == (r.s, r.e), f"alignment failed for attack id {r.id}"
print("alignment: s and e reproduced for all", len(H), "attacks;", len(segs), "label runs in the test stream")

# 4) max|z| on tag set C, label window
Z = np.abs(X - mean) / np.where(ok_tag, sd, np.nan)
rows = []
for r in H.itertuples():
    subs = {c.split("-")[0] for c in str(r.codes).split(";") if c}
    idx = [j for j, t in enumerate(TAGS) if t.split("_")[0] in subs and ok_tag[j]]
    mz = float(np.nanmax(Z[r.s:r.e + 1, idx])) if idx else np.nan
    rows.append(dict(id=r.id, s=r.s, e=r.e, row_id=r.row_id, codes=r.codes, n_tags=len(idx), maxz=mz, log2D=r.log2D, p=r.p))
A = pd.DataFrame(rows)
A.to_csv(OUT / "a1e_maxz_attacks.csv", index=False)
assert A.maxz.notna().all()


def rho(x, y):
    return float(spearmanr(x, y).correlation)


def partial_rank(x, y, z):  # identical to posthoc2.partial_rank
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    M = np.c_[np.ones_like(rz), rz]
    ex = rx - M @ np.linalg.lstsq(M, rx, rcond=None)[0]
    ey = ry - M @ np.linalg.lstsq(M, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(v) for v in np.percentile(a, (2.5, 97.5))]


g4 = np.random.default_rng(SEED)
m = len(A); bz, bdel, bpart = [], [], []
for _ in range(NB):
    i = g4.integers(0, m, m); a = A.iloc[i]
    rz, rd = rho(a.maxz, a.p), rho(a.log2D, a.p)
    bz.append(rz); bdel.append(rd - rz); bpart.append(partial_rank(a.log2D, a.p, a.maxz))
r_dose, r_z = rho(A.log2D, A.p), rho(A.maxz, A.p)
res = dict(status="post hoc, exploratory (addendum 1 of NOTE_POSTHOC2.md); changes no gate label",
           n=m, n_train_rows=int(n), n_tags_sd0=int((~ok_tag).sum()), rho_dose=r_dose, rho_maxz=r_z, rho_maxz_ci95=ci(bz),
           delta_dose_minus_maxz=r_dose - r_z, delta_ci95=ci(bdel),
           partial_rho_dose_given_maxz=partial_rank(A.log2D, A.p, A.maxz), partial_ci95=ci(bpart),
           rho_dose_maxz=rho(A.log2D, A.maxz), maxz_median=float(A.maxz.median()),
           maxz_range=[float(A.maxz.min()), float(A.maxz.max())], seed=SEED, n_boot=NB)
d = res["delta_ci95"]; pr = res["partial_rho_dose_given_maxz"]
res["reading_delta"] = ("dose ranks detection better than max|z|" if d[0] > 0 else
                        "max|z| ranks detection better than the dose" if d[1] < 0 else "dose and max|z| comparable on this sample")
res["reading_partial"] = "substantial" if pr >= 0.5 else "some" if pr >= 0.3 else "little"
json.dump(res, open(OUT / "a1e_maxz.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1))
