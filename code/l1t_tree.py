"""N03 P2t A2 - list the HDF5 group tree (group names, dataset name + shape + dtype, attributes) and read idv_init of the first 3 runs
of IDV1 level 100. Does NOT read any values of processdata / additional_meas / measurement datasets (hard rule 3 of the P2t prompt).
python l1t_tree.py <file.h5> <out_dir>"""
import sys, re, json, gzip
from pathlib import Path
from collections import Counter, defaultdict
import h5py
import numpy as np


def attrs_of(o):
    out = {}
    for k, v in o.attrs.items():
        try:
            v = v.tolist() if hasattr(v, "tolist") else v
            v = v.decode() if isinstance(v, bytes) else v
        except Exception:
            v = repr(v)
        out[k] = v
    return out


def main(fp, outd):
    outd = Path(outd); outd.mkdir(parents=True, exist_ok=True)
    collapse = lambda p: re.sub(r"Run\d+", "Run*", p)
    full = gzip.open(outd / "H5_TREE_full.tsv.gz", "wt", encoding="utf-8")
    full.write("type\tpath\tshape\tdtype\tattrs\n")
    pat = Counter(); pat_shape = defaultdict(Counter); pat_attrs = {}
    cells = Counter()
    with h5py.File(fp, "r") as h:
        def visit(name, o):
            p = "/" + name
            if isinstance(o, h5py.Dataset):
                t, sh, dt = "D", str(o.shape), str(o.dtype)
            else:
                t, sh, dt = "G", "", ""
            a = attrs_of(o)
            full.write(f"{t}\t{p}\t{sh}\t{dt}\t{json.dumps(a, ensure_ascii=False, default=str)[:2000]}\n")
            cp = collapse(p)
            pat[(t, cp)] += 1
            if t == "D": pat_shape[cp][(sh, dt)] += 1
            if a and cp not in pat_attrs: pat_attrs[cp] = a
            m = re.search(r"/(SimulationCompleted|SimulationStopped)/(.*)/Run\d+$", p)
            if t == "G" and m: cells[(m.group(1), m.group(2))] += 1
        h.visititems(visit)
        root_ds = {k: (str(h[k].shape), str(h[k].dtype)) for k in h.keys() if isinstance(h[k], h5py.Dataset)}
        # idv_init of the first 3 runs of IDV1 level 100 (allowed)
        idv = []
        for p in sorted({cp for (t, cp) in pat if cp.endswith("/IDVInfo_1_100/Run*") or "_IDVInfo_1_100/Run*" in cp and cp.endswith("Run*")}):
            base = p[: -len("Run*")]
            for n in (1, 2, 3):
                g = base + f"Run{n}"
                if g in h and "idv_init" in h[g]:
                    d = h[g]["idv_init"]
                    v = d[()]
                    idv.append(dict(path=g + "/idv_init", shape=str(d.shape), dtype=str(d.dtype), attrs=attrs_of(d),
                                    value=np.asarray(v).tolist() if np.asarray(v).size <= 2000 else f"size {np.asarray(v).size}"))
    full.close()
    with open(outd / "H5_TREE.txt", "w", encoding="utf-8") as f:
        f.write(f"# Cây nhóm {fp} (Run<n> gộp thành Run*; đếm số đối tượng)\n# dataset gốc: {json.dumps(root_ds)}\n\n")
        for (t, cp), n in sorted(pat.items(), key=lambda x: x[0][1]):
            sh = "; ".join(f"{s} {d} ×{k}" for (s, d), k in pat_shape[cp].most_common(4)) if t == "D" else ""
            f.write(f"{t} ×{n:6d}  {cp}  {sh}\n")
        f.write("\n# thuộc tính (ví dụ đầu tiên mỗi mẫu đường dẫn)\n")
        for cp, a in pat_attrs.items():
            f.write(f"{cp}: {json.dumps(a, ensure_ascii=False, default=str)[:600]}\n")
        f.write("\n# số lần chạy theo nhánh (trạng thái, nhóm)\n")
        for (s, g), n in sorted(cells.items()):
            f.write(f"{s}\t{g}\t{n}\n")
    json.dump(idv, open(outd / "IDV_INIT_IDV1_100_run1-3.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print("ok", len(pat), "mẫu đường dẫn;", sum(cells.values()), "lần chạy;", len(idv), "idv_init đọc")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
