"""Compare an English result file (gates_en.json, a1_summary_exploratory.json) with its original, field by field.

Every numeric field (int, float, bool, null) must be equal at the same path; every gate label must be the English label of
the fixed glossary (README). Other text fields, and keys added in the English file, are listed with their status.
Usage: python check_gates_en.py <original gates.json> <gates_en.json> <out csv>
"""
import csv, json, math, sys

LABELS = {"\u0110\u1ea0T": "PASS", "TR\u01af\u1ee2T": "FAIL", "KH\u00d4NG R\u00d5": "INCONCLUSIVE", "KH\u00d4NG \u0110\u1ea0T": "NOT MET", "\u1ed4N \u0110\u1ecaNH": "STABLE",
          "KHE L\u1edaN": "LARGE GAP", "KHE C\u00d2N": "GAP REMAINS", "T\u1ea0O T\u00c1C": "ARTEFACT", "\u01af\u1edaC L\u01af\u1ee2NG \u0110\u01af\u1ee2C": "ESTIMABLE",
          "KH\u00d4NG \u01af\u1edaC L\u01af\u1ee2NG \u0110\u01af\u1ee2C": "NOT ESTIMABLE", "KH\u00c1M PH\u00c1": "EXPLORATORY", "KH\u00c1M PH\u00c1 (m\u00f4 t\u1ea3)": "EXPLORATORY (descriptive)"}
GROUPS = {"b\u01b0\u1edbc (IDV1-7)": "step (IDV1-7)", "bi\u1ebfn thi\u00ean ng\u1eabu nhi\u00ean (IDV8-12)": "random variation (IDV8-12)",
          "tr\u00f4i ch\u1eadm (IDV13)": "slow drift (IDV13)", "k\u1eb9t van (IDV14-15)": "sticking valve (IDV14-15)",
          "ch\u01b0a r\u00f5 (IDV16-20)": "unknown type (IDV16-20)", "Bathelt (IDV21-28, lo\u1ea1i UNVERIFIED)": "Bathelt (IDV21-28, type UNVERIFIED)"}
MISSING = object()
orig = json.load(open(sys.argv[1], encoding="utf-8")); en = json.load(open(sys.argv[2], encoding="utf-8"))
rows = []


def num(x):
    return x is None or isinstance(x, (bool, int, float))


def eq(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b): return True
    return type(a) == type(b) and a == b


def walk(o, e, path):
    if isinstance(o, dict):
        for k, v in o.items():
            k2 = GROUPS.get(k, k)
            ev = e.get(k2, MISSING) if isinstance(e, dict) else MISSING
            walk(v, ev, f"{path}/{k}")
        if isinstance(e, dict):  # keys present only in the English file
            mapped = {GROUPS.get(k, k) for k in o}
            for k2, v2 in e.items():
                if k2 not in mapped:
                    rows.append(dict(path=f"{path}/{k2}", kind="added", original="(absent)", english=v2, status="added in English file"))
        return
    if isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, e[i] if isinstance(e, list) and i < len(e) else MISSING, f"{path}[{i}]")
        return
    if num(o):
        rows.append(dict(path=path, kind="numeric", original=o, english="(absent)" if e is MISSING else e,
                         status="identical" if e is not MISSING and eq(o, e) else "DIFFERENT"))
    elif o in LABELS:
        rows.append(dict(path=path, kind="label", original=o, english="(absent)" if e is MISSING else e,
                         status="identical (glossary)" if e == LABELS[o] else "DIFFERENT"))
    else:
        st = "dropped (free text)" if e is MISSING else ("identical" if e == o else "replaced (free text)")
        # the original text of a field that was not carried over is not repeated here (it is the withheld content)
        rows.append(dict(path=path, kind="text", original=o if st == "identical" else f"(original text not shown, {len(o)} characters)",
                         english="(absent)" if e is MISSING else e, status=st))


walk(orig, en, "")
with open(sys.argv[3], "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["path", "kind", "status", "original", "english"]); w.writeheader(); w.writerows(rows)
for k in ("numeric", "label", "text"):
    r = [x for x in rows if x["kind"] == k]
    ok = sum(x["status"].startswith("identical") for x in r)
    print(f"{k}: {ok}/{len(r)} identical", "" if k != "text" else "| not identical: " + "; ".join(f"{x['path']} ({x['status']})" for x in r if not x["status"].startswith("identical")))
print("added in English file:", "; ".join(f"{x['path']} = {x['english']!r}" for x in rows if x["kind"] == "added") or "none")
bad = [x for x in rows if x["kind"] in ("numeric", "label") and not x["status"].startswith("identical")]
sys.exit(1 if bad else 0)
