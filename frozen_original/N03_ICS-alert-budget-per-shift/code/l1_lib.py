"""L1 (N03) — thư viện của pipeline khoá: nạp CSV thô, detector, meta/khối/ngưỡng, điểm lệch thô, meta tấn công.
Gọi lại hàm cũ ở mọi chỗ gọi được (n03_common, b3_compute, cc_lib, s0b_lib, s0b_s3, cc_2_burst, N10/p2007_detectors).
Chỗ nào file cũ là script tự chạy (cc_r0_rebuild, cc4_dose, cc_3_session, moloi_boundary): hàm thuần được nạp nguyên văn bằng AST
(load_defs: không chép thân hàm), phần thân vòng lặp được viết lại có tham số và ghi ở l1/DEVIATIONS_P0_N03.md.
Không có đường dẫn nào tới dữ liệu HAI 23.05 ngoài thư mục raw do pipeline nhận sau khi PREREG đã băm và có GO."""
import sys, os, re, ast, json, time, gzip, hashlib, subprocess
from pathlib import Path
import numpy as np, pandas as pd

CODE = Path(__file__).resolve().parent
N10CODE = Path(r"D:\NEW60\02 Working\N10_ICS-attack-label-audit\code")
for p in (str(CODE),):
    if p not in sys.path: sys.path.insert(0, p)
import n03_common as NC
from n03_common import ROOT, PROJ, DATA, PQ, S0, SCORES_P, DETECTORS, segments, make_blocks, sha256_file
import b3_compute as B3
from b3_compute import episodes, mask_of, qtl
import cc_lib as CL
from lam import lam_star

L1 = PROJ / "l1"
L1DATA = DATA / "l1"
N10W = ROOT / "02 Working" / "N10_ICS-attack-label-audit"
N10REPO = ROOT / "_data" / "N10" / "hai_repo"
SEED_L1 = 20261206          # hoán vị, bootstrap, H3 (PREREG mục 2)
SEED_PSEUDO = 20261204      # nhãn giả: như cc_r0_rebuild.py (đóng băng)
DET_TIME_LIMIT_S = 2400     # luật detector: > 40 phút -> loại
NOM6 = lam_star(6) / 3600
LABEL_OUT, TIME_OUT = "Attack", "timestamp"
PYEXE = sys.executable

# file mã mà pipeline dùng tới (băm vào CODE_HASHES.txt); đường dẫn tương đối so với D:\NEW60\02 Working
CODE_FILES = [
    "N03_ICS-alert-budget-per-shift/code/l1_lib.py", "N03_ICS-alert-budget-per-shift/code/l1_tests.py",
    "N03_ICS-alert-budget-per-shift/code/l1_pipeline.py", "N03_ICS-alert-budget-per-shift/code/l1_detworker.py",
    "N03_ICS-alert-budget-per-shift/code/l1_tagmap.py",
    "N03_ICS-alert-budget-per-shift/code/n03_common.py", "N03_ICS-alert-budget-per-shift/code/lam.py",
    "N03_ICS-alert-budget-per-shift/code/b3_compute.py", "N03_ICS-alert-budget-per-shift/code/cc_lib.py",
    "N03_ICS-alert-budget-per-shift/code/cc_r0_rebuild.py", "N03_ICS-alert-budget-per-shift/code/cc_1_dose.py",
    "N03_ICS-alert-budget-per-shift/code/cc4_dose.py", "N03_ICS-alert-budget-per-shift/code/cc4_tol_pooled.py",
    "N03_ICS-alert-budget-per-shift/code/cc_3_session.py", "N03_ICS-alert-budget-per-shift/code/cc_2_burst.py",
    "N03_ICS-alert-budget-per-shift/code/s0b_lib.py", "N03_ICS-alert-budget-per-shift/code/s0b_s3.py",
    "N10_ICS-attack-label-audit/code/b2_detectors.py", "N10_ICS-attack-label-audit/code/p2007_detectors.py",
    "N10_ICS-attack-label-audit/code/p2007_common.py", "N10_ICS-attack-label-audit/code/moloi_boundary.py",
    "N03_ICS-alert-budget-per-shift/l1/tag_map_2305.csv", "N03_ICS-alert-budget-per-shift/l1/attack_table_2305.csv",
]
REHEARSAL_ONLY = ["N03_ICS-alert-budget-per-shift/code/l1_rehearsal.py", "N03_ICS-alert-budget-per-shift/code/l1_selfcheck.py"]


def code_hashes():
    W = ROOT / "02 Working"
    return {f: sha256_file(W / f) for f in CODE_FILES + REHEARSAL_ONLY if (W / f).exists()}


def lib_versions():
    import sklearn, scipy, pyarrow, torch
    return dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, torch=torch.__version__, pyarrow=pyarrow.__version__)


def load_defs(path, names, ns, assigns=()):
    """Nạp NGUYÊN VĂN các hàm (và phép gán) cấp cao nhất có tên trong `names` / `assigns` từ một file script, không chạy phần còn lại."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names) or
            (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assigns for t in n.targets))]
    got = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    if got != set(names):
        raise RuntimeError(f"load_defs: thiếu hàm {set(names) - got} trong {path}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


# hàm thuần của cc_r0_rebuild.py (runs, step_of, run5min) và moloi_boundary.py (CTRL, code_tags)
_R0 = load_defs(CODE / "cc_r0_rebuild.py", ["runs", "step_of", "run5min"], {"np": np})
runs, step_of, run5min = _R0["runs"], _R0["step_of"], _R0["run5min"]
_MB = load_defs(N10CODE / "moloi_boundary.py", ["code_tags"], {"re": re}, assigns=["CTRL", "REN2103"])
CTRL, code_tags = _MB["CTRL"], _MB["code_tags"]


# ----------------------------------------------------------------------------------------------------------------- bản (release)
class Rel:
    """Một bản HAI trong pipeline. source = 'existing' (điểm, meta, điểm lệch đã có của N10/N03) hoặc 'raw' (đi từ CSV thô)."""
    def __init__(self, key, source, raw_dir=None, run_dir=None, pointers=None):
        self.key, self.source = key, source
        self.VN = {"2103": "21.03", "2204": "22.04", "2305": "23.05"}[key]
        if source == "existing":
            if key == "2305": raise SystemExit("23.05 không có nguồn 'existing'")
            self.ver = {"2103": "hai2103", "2204": "hai2204"}[key]
            self.pq_dir = PQ
        else:
            self.ver = {"2103": "hai2103r", "2204": "hai2204r", "2305": "hai2305"}[key]
            self.layout = "2305" if key == "2305" else "legacy"
            self.raw_dir = Path(raw_dir) if raw_dir else {"2204": N10REPO / "hai-22.04", "2103": N10REPO / "hai-21.03",
                                                           "2305": L1DATA / "raw_2305"}[key]
            self.pointers = Path(pointers) if pointers else {"2204": N10REPO / "hai-22.04" / "_lfs_pointers", "2103": None,
                                                              "2305": L1DATA / "lfs_pointers_2305"}[key]
            self.work = L1DATA / self.ver
            self.pq_dir = self.work / "parquet"; self.scores_dir = self.work / "scores"
        self.run_dir = Path(run_dir) if run_dir else None
        self.label_col = None

    # ---- điểm detector
    def scores(self, ver, det):
        if self.source == "existing":
            return NC.load_scores(ver, det)
        d = pd.read_parquet(self.scores_dir / f"{self.ver}_{det}.parquet")
        return d.loc[d.part == "val", "score"].values, d.loc[d.part == "test", "score"].values

    def names(self):
        if self.source == "existing":
            V = NC.VERSIONS[self.ver]; return V["train"], V["test"]
        m = json.load(open(self.work / "load_manifest.json", encoding="utf-8"))
        return m["train"], m["test"]

    def register(self):
        """Đưa bản đi từ CSV thô vào VERSIONS (dict dùng chung của n03_common) để hàm cũ gọi được theo `ver`."""
        if self.source == "raw":
            tr, te = self.names()
            NC.VERSIONS[self.ver] = dict(VN=self.VN, train=tr, test=te, label=LABEL_OUT)

    def read(self, name, columns=None):
        return pd.read_parquet(self.pq_dir / f"{self.ver}_{name}.parquet", columns=columns)


# ----------------------------------------------------------------------------------------------------------------- 1. nạp CSV thô
class FormatError(SystemExit):
    pass


def _open(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="strict") if str(p).endswith(".gz") else open(p, "rt", encoding="utf-8", errors="strict")


def sniff(p):
    """Dòng tiêu đề + dấu phân cách (',' hoặc ';'): cái nào cho nhiều cột hơn; < 10 cột ở file dữ liệu -> lỗi định dạng."""
    with _open(p) as fh:
        head = fh.readline().rstrip("\r\n")
    nc, ns = head.count(","), head.count(";")
    sep = ";" if ns > nc else ","
    return sep, [c.strip().strip('"') for c in head.split(sep)]


def _stem(p):
    n = Path(p).name
    for ext in (".csv.gz", ".csv"):
        if n.lower().endswith(ext): return n[: -len(ext)]
    return None


def discover(raw_dir, layout):
    """Tìm file train / test / label trong thư mục raw. Trả dict(train={i: path}, test={i: path}, label=[path], other=[tên])."""
    out = dict(train={}, test={}, label=[], other=[])
    for p in sorted(Path(raw_dir).iterdir()):
        if p.is_dir(): continue
        st = _stem(p)
        if st is None:
            out["other"].append(p.name); continue
        low = st.lower()
        if low.startswith("end-") or low.startswith("end_") or "haiend" in low:
            raise FormatError(f"Thấy file HAIEnd ({p.name}) trong thư mục raw: không dùng, không đọc. Dừng.")
        m = re.fullmatch(r"(?:hai[-_])?(train|test)(\d+)", low)
        if m: out[m.group(1)][int(m.group(2))] = p
        elif "label" in low: out["label"].append(p)
        else: out["other"].append(p.name)
    if not out["train"] or not out["test"]:
        raise FormatError(f"Không thấy file train/test theo mẫu tên trong {raw_dir}")
    return out


def _read_csv(p, expect_tags=None, what="data"):
    sep, cols = sniff(p)
    if what == "data" and len(cols) < 10:
        raise FormatError(f"{Path(p).name}: chỉ {len(cols)} cột với dấu '{sep}' -> lệch định dạng")
    d = pd.read_csv(p, sep=sep, skipinitialspace=True)
    d.columns = [str(c).strip() for c in d.columns]
    tc = d.columns[0]
    if tc.lower() not in ("timestamp", "time"):
        raise FormatError(f"{Path(p).name}: cột đầu '{tc}' không phải timestamp/time -> lệch định dạng")
    res = "second"
    try:
        t = pd.to_datetime(d[tc].astype(str).str.strip(), format="%Y-%m-%d %H:%M:%S")
    except Exception as e:
        # Lệch định dạng mục 11 (P1, 12-12-2026, DEVIATIONS_L1_N03 L1): file NHÃN có thời gian chỉ tới phút ('yyyy-MM-dd H:mm').
        # Chỉ nhận cho file nhãn; ghép với test theo vị trí dòng ở load_raw, có kiểm từng dòng.
        if what != "label":
            raise FormatError(f"{Path(p).name}: cột thời gian không theo 'yyyy-MM-dd hh:mm:ss' ({e!r}) -> lệch định dạng")
        try:
            t = pd.to_datetime(d[tc].astype(str).str.strip(), format="%Y-%m-%d %H:%M"); res = "minute"
        except Exception as e2:
            raise FormatError(f"{Path(p).name}: cột thời gian không theo 'yyyy-MM-dd hh:mm:ss' ({e!r}) cũng không theo 'yyyy-MM-dd H:mm' ({e2!r}) -> lệch định dạng")
    d = d.drop(columns=[tc]); d.insert(0, TIME_OUT, t.values); d.attrs["time_res"] = res
    return d, sep, tc


LABEL_NAMES = ("attack", "label")
SUBLABELS = ("attack_p1", "attack_p2", "attack_p3")


def load_raw(rel, expected_tags=None, log=print):
    """CSV thô -> parquet chuẩn (timestamp, tag..., Attack). Kiểm dấu phân cách, tên cột, cột thời gian, cột nhãn.
    Băm SHA-256 từng file TRƯỚC khi phân tích nội dung; đối chiếu oid LFS nếu có thư mục con trỏ."""
    rel.pq_dir.mkdir(parents=True, exist_ok=True)
    man_p = rel.work / "load_manifest.json"
    if man_p.exists():
        log("[load] đã có manifest, dùng lại"); return json.load(open(man_p, encoding="utf-8"))
    F = discover(rel.raw_dir, rel.layout)
    files = [("train", i, p) for i, p in sorted(F["train"].items())] + [("test", i, p) for i, p in sorted(F["test"].items())]
    # 1) băm trước
    hs = []
    for role, i, p in files + [("label", k, p) for k, p in enumerate(F["label"])]:
        h = sha256_file(p); oid = None
        if rel.pointers is not None:
            pp = Path(rel.pointers) / (p.name[:-3] if p.name.endswith(".gz") else p.name)
            if pp.exists():
                m = re.search(r"oid sha256:([0-9a-f]{64})", pp.read_text())
                oid = m.group(1) if m else None
        hs.append(dict(role=role, file=p.name, size=p.stat().st_size, sha256=h, lfs_oid=oid, oid_match=(None if oid is None else oid == h)))
    H = pd.DataFrame(hs)
    if rel.run_dir: H.to_csv(rel.run_dir / "raw_files_sha256.csv", index=False)
    bad = H[H.oid_match == False]
    if len(bad):
        raise FormatError(f"SHA-256 không khớp oid LFS: {bad.file.tolist()} -> dừng, không đọc")
    if rel.key == "2305" and H.lfs_oid.isna().any():
        raise FormatError(f"23.05: thiếu con trỏ LFS cho {H[H.lfs_oid.isna()].file.tolist()} (PREREG: phải đối chiếu oid trước khi đọc)")
    # 2) nhãn rời (bố cục 23.05)
    lab_tables = []
    for p in F["label"]:
        d, sep, tc = _read_csv(p, what="label")
        cand = [c for c in d.columns[1:] if c.lower() in LABEL_NAMES]
        if not cand and len(d.columns) == 2: cand = [d.columns[1]]
        if len(cand) != 1:
            raise FormatError(f"{p.name}: không xác định được một cột nhãn duy nhất (cột: {list(d.columns)[:8]}) -> lệch định dạng")
        v = pd.to_numeric(d[cand[0]], errors="coerce")
        if v.isna().any() or not set(np.unique(v)).issubset({0, 1}):
            raise FormatError(f"{p.name}: cột nhãn '{cand[0]}' không phải 0/1 -> lệch định dạng")
        lab_tables.append(dict(file=p.name, col=cand[0], t=d[TIME_OUT].values, v=v.values.astype(np.int8), res=d.attrs.get("time_res", "second")))
    # 3) file dữ liệu
    out_names = dict(train=[], test=[]); info = []; tagref = None
    for role, i, p in files:
        d, sep, tc = _read_csv(p)
        lab_in = [c for c in d.columns[1:] if c.lower() in LABEL_NAMES]
        sub = [c for c in d.columns[1:] if c.lower() in SUBLABELS]
        tags = [c for c in d.columns[1:] if c not in lab_in and c not in sub]
        ren = {}
        if expected_tags is not None:                       # chỉ sửa khác biệt hoa/thường về tên của bảng tag (PREREG U1)
            low = {t.lower(): t for t in expected_tags}
            ren = {c: low[c.lower()] for c in tags if c not in expected_tags and c.lower() in low}
            d = d.rename(columns=ren); tags = [ren.get(c, c) for c in tags]
        if tagref is None: tagref = tags
        elif tags != tagref:
            raise FormatError(f"{p.name}: danh sách/thứ tự cột tag khác file đầu ({set(tags) ^ set(tagref)}) -> lệch định dạng")
        X = d[tags].apply(pd.to_numeric, errors="coerce")
        n_bad = int(X.isna().sum().sum())
        if n_bad:                                           # PREREG U7: điền trước-sau trong file, đếm và báo
            X = X.ffill().bfill()
            if X.isna().any().any(): raise FormatError(f"{p.name}: có cột tag toàn giá trị không phải số -> lệch định dạng")
        src = "in_file"
        if len(lab_in) == 1:
            lab = (pd.to_numeric(d[lab_in[0]], errors="coerce").fillna(0).values > 0).astype(np.int8)
        elif len(lab_in) > 1:
            raise FormatError(f"{p.name}: nhiều cột nhãn {lab_in} -> lệch định dạng")
        elif role == "test":
            t = d[TIME_OUT].values; hit = None
            for L in lab_tables:
                if L["res"] == "minute":                     # mục 11: cùng số dòng VÀ mọi dòng: phút của test == phút của nhãn -> ghép theo vị trí
                    if len(L["t"]) == len(t) and (L["t"].astype("datetime64[m]") == t.astype("datetime64[m]")).all():
                        hit = L; lab = L["v"]; src = f"label_file_minute_rowaligned:{L['file']}:{L['col']}"; break
                elif len(L["t"]) == len(t) and (L["t"] == t).all(): hit = L; lab = L["v"]; src = f"label_file:{L['file']}:{L['col']}"; break
            if hit is None:                                  # một file nhãn chung cho nhiều file test: nối theo timestamp (chỉ nhãn có giây)
                secL = [pd.Series(L["v"], index=pd.DatetimeIndex(L["t"])) for L in lab_tables if L["res"] == "second"]
                allL = pd.concat(secL) if secL else pd.Series(dtype=np.int8, index=pd.DatetimeIndex([]))
                if allL.index.has_duplicates:
                    raise FormatError(f"{p.name}: timestamp trùng trong file nhãn -> lệch định dạng")
                j = allL.reindex(pd.DatetimeIndex(t))
                if j.isna().any():
                    raise FormatError(f"{p.name}: {int(j.isna().sum())} mẫu test không có nhãn trong file nhãn -> lệch định dạng")
                lab = j.values.astype(np.int8); src = "label_files:join_on_timestamp"
        else:
            lab = np.zeros(len(d), np.int8); src = "none(train=0)"
        o = pd.concat([d[[TIME_OUT]], X.astype(np.float64)], axis=1); o[LABEL_OUT] = lab
        nm = f"{role}{i}"; o.to_parquet(rel.pq_dir / f"{rel.ver}_{nm}.parquet", index=False)
        out_names[role].append(nm)
        dt = np.diff(o[TIME_OUT].values.astype("datetime64[s]").astype(np.int64))
        info.append(dict(name=nm, file=p.name, sep=sep, time_col=tc, n_rows=len(o), n_tags=len(tags), label_source=src,
                         n_label=int(lab.sum()), n_nonnumeric_filled=n_bad, n_time_steps_not_1s=int((dt != 1).sum()),
                         t_first=str(o[TIME_OUT].iloc[0]), t_last=str(o[TIME_OUT].iloc[-1]), renamed=ren,
                         sublabel_cols_dropped=sub))
        log(f"[load] {p.name}: {len(o)} dòng, {len(tags)} tag, nhãn {int(lab.sum())} ({src})")
    man = dict(release=rel.key, ver=rel.ver, layout=rel.layout, raw_dir=str(rel.raw_dir), train=out_names["train"], test=out_names["test"],
               raw_sha256=hs, tags=tagref, files=info, other_files_ignored=F["other"], label_files=[L["file"] for L in lab_tables], label_time_res={L["file"]: L["res"] for L in lab_tables})
    if expected_tags is not None:
        man["tags_missing_vs_tagmap"] = sorted(set(expected_tags) - set(tagref)); man["tags_extra_vs_tagmap"] = sorted(set(tagref) - set(expected_tags))
    json.dump(man, open(man_p, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    return man


# ----------------------------------------------------------------------------------------------------------------- 2. detector
def run_detectors(rel, log=print):
    """14 detector của N10 (p2007_detectors.worker = b2_detectors.py dạng gọi được), mỗi cái một tiến trình con, giới hạn 2400 s."""
    rel.scores_dir.mkdir(parents=True, exist_ok=True); res = {}
    tr, te = rel.names()
    for det in DETECTORS:
        pj = rel.scores_dir / f"{rel.ver}_{det}.json"; pp = rel.scores_dir / f"{rel.ver}_{det}.parquet"
        if pj.exists():
            m = json.load(open(pj, encoding="utf-8"))
            if m.get("status") != "ok" or pp.exists():
                res[det] = m; log(f"[det] {det}: đã có ({m.get('status')})"); continue
        t0 = time.time()
        cmd = [PYEXE, str(CODE / "l1_detworker.py"), rel.ver, det, str(rel.pq_dir), str(rel.scores_dir), ",".join(tr), ",".join(te), rel.VN]
        try:
            r = subprocess.run(cmd, cwd=str(CODE), timeout=DET_TIME_LIMIT_S, capture_output=True, text=True, encoding="utf-8", errors="replace")
            wall = time.time() - t0
            if r.returncode == 0 and pp.exists():
                m = json.load(open(pj, encoding="utf-8")); m["wall_seconds"] = round(wall, 1)
            else:
                m = dict(detector=det, status="fail", wall_seconds=round(wall, 1), error=(r.stderr or "")[-800:])
        except subprocess.TimeoutExpired:
            m = dict(detector=det, status="dropped_over_2400s", wall_seconds=DET_TIME_LIMIT_S)
            if pp.exists(): pp.unlink()
        json.dump(m, open(pj, "w", encoding="utf-8"), indent=1)
        res[det] = m; log(f"[det] {det}: {m['status']} {m.get('wall_seconds')} s")
    return res


def available_detectors(rel):
    if rel.source == "existing": return list(DETECTORS)
    out = []
    for det in DETECTORS:
        pj = rel.scores_dir / f"{rel.ver}_{det}.json"
        if pj.exists() and json.load(open(pj, encoding="utf-8")).get("status") == "ok" and (rel.scores_dir / f"{rel.ver}_{det}.parquet").exists():
            out.append(det)
    return out


# ----------------------------------------------------------------------------------------------------------------- 3. meta, khối, ngưỡng
def prep(rel, log=print):
    """meta val/test + khối sạch (như b0_inventory.py) + ngưỡng và FAR theo khối (b3_compute.run_one). Ghi vào run_dir."""
    rd = rel.run_dir
    if rel.source == "existing":
        Ball = pd.read_parquet(DATA / "blocks.parquet"); B = Ball[Ball.ver == rel.ver].copy()
        T = pd.read_csv(S0 / "thresholds.csv", dtype={"version": str}); T = T[T.version == rel.VN]
        V = pd.read_csv(S0 / "violations.csv", dtype={"version": str}); V = V[V.version == rel.VN]
        B.to_parquet(rd / "blocks.parquet"); T.to_csv(rd / "thresholds.csv", index=False); V.to_csv(rd / "violations.csv", index=False)
        return B, T, V
    rel.register(); ver = rel.ver
    old = NC.PQ; NC.PQ = rel.pq_dir
    try: M = NC.meta(ver)
    finally: NC.PQ = old
    M["train"][["t", "file", "lab"]].to_parquet(DATA / f"{ver}_train_meta.parquet")
    for part in ("val", "test"): M[part].to_parquet(DATA / f"{ver}_{part}_meta.parquet")
    np.save(DATA / f"{ver}_attack_times.npy", M["attack_times"])
    blocks = [make_blocks(M[part], M["attack_times"], L, part, ver) for L in (3600, 7200) for part in ("val", "test")]
    B = pd.concat(blocks, ignore_index=True)
    B["set"] = np.where(B.part == "test", "E2", "")                      # V-cal / E1 / E2: như b0_inventory.py
    for (v, L), g in B[(B.part == "val") & B.clean].groupby(["ver", "L_h"]):
        g = g.sort_values("t0"); n = len(g); k = int(np.ceil(n / 2))
        B.loc[g.index[:k], "set"] = "V-cal"; B.loc[g.index[k:], "set"] = "E1"
    B.loc[(B.part == "val") & ~B.clean, "set"] = "val_unclean"
    B.to_parquet(rd / "blocks.parquet")
    thr, vio, bN, dr = [], [], [], []
    for det in available_detectors(rel):
        sva, ste = rel.scores(ver, det)
        B3.run_one(ver, det, sva, ste, B, thr, vio, bN, dr, gap60=None)
    T = pd.DataFrame(thr); V = pd.DataFrame(vio)
    T.to_csv(rd / "thresholds.csv", index=False); V.to_csv(rd / "violations.csv", index=False)
    pd.DataFrame(dr).to_csv(rd / "detect_rate_s0style.csv", index=False)
    cnt = B.groupby(["part", "set", "L_h"]).agg(n_blocks=("clean", "size"), n_clean=("clean", "sum")).reset_index()
    cnt.to_csv(rd / "block_counts.csv", index=False)
    log(f"[prep] val {len(M['val'])} test {len(M['test'])} mẫu; khối sạch 1 h: " +
        ", ".join(f"{r['set']} {int(r.n_clean)}" for _, r in cnt[cnt.L_h == 1].iterrows()))
    return B, T, V


def thr_dicts(T, B=6):
    t = T[(T.B == B) & (T.g == 60) & (T.L_h == 1)].set_index("detector")
    return t.T_orc_E2.to_dict(), t.T_pt.to_dict()


# ----------------------------------------------------------------------------------------------------------------- 4. điểm lệch thô
Q1, Q2 = 0.995, 0.9995


def deviation(rel, log=print):
    """Điểm lệch thô theo tấn công / nhãn giả × tag × cửa sổ + dung sai tol_T (thân vòng lặp của cc_r0_rebuild.py, có tham số).
    Trả (S, TO) cùng dạng cc_lib.load_r0()."""
    if rel.source == "existing":
        S, TO = CL.load_r0()
        return S[S.version == rel.VN].copy(), TO[TO.version == rel.VN].copy()
    ps, pt = rel.work / "r0_scores_raw.parquet", rel.work / "r0_tolerances_alltags.csv"
    if ps.exists() and pt.exists():
        return pd.read_parquet(ps), pd.read_csv(pt, dtype={"version": str})
    trn, ten = rel.names(); VN = rel.VN
    tr = [rel.read(n) for n in trn]; te_l = [rel.read(n) for n in ten]
    TAGS = [c for c in te_l[0].columns if c not in (LABEL_OUT, TIME_OUT)]
    TOL, SC = [], []
    for t in TAGS:
        dv = []
        for d in tr:
            x = pd.Series(d[t].values.astype(np.float64))
            med = x.rolling(600, min_periods=600).median().shift(300)
            dv.append((x - med).abs().dropna().values)
        dv = np.concatenate(dv); allx = np.concatenate([d[t].values.astype(np.float64) for d in tr]); stp = step_of(allx)
        TOL.append(dict(version=VN, tag=t, q995=float(np.quantile(dv, Q1)), q9995=float(np.quantile(dv, Q2)), step=stp,
                        tol_T=max(float(np.quantile(dv, Q1)), stp), train_range=float(np.ptp(allx))))
    te = pd.concat(te_l, ignore_index=True); X = te[TAGS].values.astype(np.float64); N = len(te)
    fid = np.concatenate([np.full(len(d), i) for i, d in enumerate(te_l)])
    f_start = np.r_[0, np.cumsum([len(d) for d in te_l])[:-1]]; f_end = np.cumsum([len(d) for d in te_l])
    L0 = te[LABEL_OUT].values.astype(np.int8); segs = runs(L0 == 1)
    att = [dict(s=s, e=e, f=int(fid[s])) for s, e in segs]
    for i, a in enumerate(att):
        a["stop"] = att[i + 1]["s"] if i + 1 < len(att) and att[i + 1]["f"] == a["f"] else int(f_end[a["f"]])
        a["prev_e"] = att[i - 1]["e"] if i > 0 and att[i - 1]["f"] == a["f"] else None

    def score(s, e, stop, f):
        r0, r1 = s - 900, s - 300
        if r0 < f_start[f]: return None
        cap = min(stop, e + 1 + 3600)
        med = np.median(X[r0:r1], 0)
        A = np.abs(X[r1:cap] - med); M = run5min(A)
        def win(lo, hi):
            lo_r, hi_r = max(lo - r1, 0), min(hi - r1, M.shape[0] - 1)
            return M[lo_r:hi_r + 1].max(0) if hi_r >= lo_r else np.full(len(TAGS), np.nan)
        return dict(lab=win(s - 4, e), pre=win(s - 300, s - 1), post5=win(e + 1 - 4, e + 300), post30=win(e + 301 - 4, e + 1800))

    for k, a in enumerate(att):
        r = score(a["s"], a["e"], a["stop"], a["f"])
        if r is None: continue
        for w, v in r.items():
            SC.append(dict(version=VN, kind="attack", id=k + 1, s=a["s"], e=a["e"], label_len=a["e"] - a["s"] + 1, window=w, **dict(zip(TAGS, v))))
    dist_prev = np.full(N, np.inf); dist_next = np.full(N, np.inf)
    for a in att:
        r_ = np.arange(a["e"] + 1, a["stop"]); dist_prev[r_] = np.minimum(dist_prev[r_], r_ - a["e"])
        lo_ = a["prev_e"] + 1 if a["prev_e"] is not None else f_start[a["f"]]
        r2 = np.arange(lo_, a["s"]); dist_next[r2] = np.minimum(dist_next[r2], a["s"] - r2)
    base = (L0 == 0) & (dist_prev >= 1800) & (dist_next >= 300)
    bruns = runs(base); g = np.random.default_rng(SEED_PSEUDO); n_ok = 0; tries = 0
    while n_ok < 500 and tries < 100000 and len(att):
        tries += 1
        j = int(g.integers(0, len(att))); L = att[j]["e"] - att[j]["s"] + 1
        cand = [(s_, e_) for s_, e_ in bruns if e_ - s_ + 1 >= 900 + L + 600]
        if not cand: continue
        s_, e_ = cand[int(g.integers(0, len(cand)))]
        p = int(g.integers(s_ + 900, e_ - L - 600 + 2)); ee = p + L - 1; f = int(fid[p])
        r = score(p, ee, min(ee + 1 + 1800, int(f_end[f])), f)
        if r is None: continue
        for w, v in r.items():
            SC.append(dict(version=VN, kind="pseudo", id=n_ok, template=j + 1, s=p, e=ee, label_len=L, window=w, **dict(zip(TAGS, v))))
        n_ok += 1
    S = pd.DataFrame(SC); TO = pd.DataFrame(TOL)
    S.to_parquet(ps, index=False); TO.to_csv(pt, index=False)
    log(f"[dev] {VN}: {len(segs)} đoạn nhãn, {n_ok} nhãn giả, {len(TAGS)} tag")
    return S, TO


def pooled_tolerance(ref, new, COM):
    """Ô s2: dung sai trên train GỘP hai bản, tag chung (công thức cc4_tol_pooled.py, có tham số). Trả Series tol_pooled theo tag."""
    dfs = []
    for r in (ref, new):
        trn, _ = r.names()
        dfs += [r.read(n, columns=COM) for n in trn]
    steps = {}
    for r in (ref, new):
        _, TO = deviation(r); steps[r.key] = TO.set_index("tag").step
    rows = {}
    for t in COM:
        dv = []
        for d in dfs:
            x = pd.Series(d[t].values.astype(np.float64))
            med = x.rolling(600, min_periods=600).median().shift(300)
            dv.append((x - med).abs().dropna().values)
        q = float(np.quantile(np.concatenate(dv), 0.995)); st = max(steps[ref.key][t], steps[new.key][t])
        rows[t] = max(q, st)
    return pd.Series(rows, name="tol_pooled")


# ----------------------------------------------------------------------------------------------------------------- 5. meta tấn công
def attack_meta(rel, S, log=print):
    """(vn, seg) -> dict(resp, manip, codes, subs, match). existing / rehearsal 22.04: như cc_lib.r0_meta().
    23.05: từ l1/attack_table_2305.csv (tài liệu) + đoạn nhãn trong luồng test, theo luật ghi ở PREREG (thứ tự trong file; đối chiếu giờ)."""
    if rel.key != "2305":
        m = CL.r0_meta()
        return {k: v for k, v in m.items() if k[0] == rel.VN}, None
    tab = pd.read_csv(L1 / "attack_table_2305.csv", dtype=str)
    tm = pd.read_parquet(DATA / f"{rel.ver}_test_meta.parquet")
    return meta_from_table(tab, tm, rel.VN, set(json.load(open(rel.work / "load_manifest.json", encoding="utf-8"))["tags"]), log)


def meta_from_table(tab, tm, VN, tagset, log=print):
    lab = tm.lab.values.astype(bool); t = tm.t.values; fl = tm.file.values
    segs = runs(lab)
    rows = []
    for k, (s, e) in enumerate(segs):
        rows.append(dict(seg=k + 1, file=fl[s], s=s, e=e, t_start=int(t[s]), len_s=int(e - s + 1)))
    G = pd.DataFrame(rows, columns=["seg", "file", "s", "e", "t_start", "len_s"])
    G["row"] = -1; G["match"] = "no_table_row"
    tab = tab.reset_index(drop=True)
    tab["t_tab"] = pd.to_datetime(tab.date + " " + tab.start_hhmm.str.zfill(5) + ":00").values.astype("datetime64[s]").astype(np.int64)
    for f in pd.unique(G.file) if len(G) else []:
        gi = G.index[G.file == f]; ti = tab.index[tab.file == f]
        if len(gi) == len(ti):                                     # luật chính: thứ tự trong file khi số đoạn = số hàng
            for a, b in zip(gi, ti):
                dt = G.t_start[a] - tab.t_tab[b]
                G.loc[a, "row"] = b; G.loc[a, "match"] = "order+time_ok" if -60 <= dt <= 119 else "order(time_off)"
        else:                                                       # luật dự phòng: khớp giờ [HH:MM:00 - 60 s, HH:MM:59 + 60 s], một-một
            used = set()
            for a in gi:
                ok = [b for b in ti if -60 <= G.t_start[a] - tab.t_tab[b] <= 119 and b not in used]
                if len(ok) == 1:
                    G.loc[a, "row"] = ok[0]; G.loc[a, "match"] = "time_ok"; used.add(ok[0])
    meta = {}
    for _, g in G.iterrows():
        if g.row < 0: continue
        r = tab.loc[g.row]; manip, resp = [], []
        for c in str(r.codes).split(";"):
            ctl, code = c[:5], c[6:]
            m_, r_, v_, pv, st, lt, note = code_tags(ctl, code, "hai2305")
            if c.split("-")[2].startswith("PV_"):                   # PREREG U6: kịch bản điểm nội bộ sửa đường PV -> coi như PV bị giả mạo
                r_ = []
            manip += m_; resp += r_
        manip = [x for x in dict.fromkeys(manip) if x in tagset]; resp = [x for x in dict.fromkeys(resp) if x in tagset and x not in manip]
        subs = sorted({c.split("-")[0] for c in str(r.codes).split(";") if c})
        meta[(VN, int(g.seg))] = dict(resp=resp, manip=manip, codes=r.codes, subs=subs, match=g.match, time_ok=g.match.endswith("time_ok"),
                                      row_id=r.id)
    G["row_id"] = [tab.id[b] if b >= 0 else "" for b in G.row]
    G["dt_start_s"] = [int(G.t_start[a] - tab.t_tab[b]) if b >= 0 else np.nan for a, b in zip(G.index, G.row)]
    G["dlen_s"] = [int(G.len_s[a] - int(tab.duration_s[b])) if b >= 0 else np.nan for a, b in zip(G.index, G.row)]
    G["codes"] = [tab.codes[b] if b >= 0 else "" for b in G.row]
    G["resp_A"] = [";".join(meta[(VN, int(s))]["resp"]) if (VN, int(s)) in meta else "" for s in G.seg]
    G["subs"] = [";".join(meta[(VN, int(s))]["subs"]) if (VN, int(s)) in meta else "" for s in G.seg]
    log(f"[meta] {VN}: {len(G)} đoạn nhãn, {int((G.row >= 0).sum())} khớp hàng bảng; " + str(G.match.value_counts().to_dict()))
    return meta, G
