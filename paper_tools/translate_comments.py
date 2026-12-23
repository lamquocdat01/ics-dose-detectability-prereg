"""Translate only comments (#) and docstrings of the frozen code; verify that nothing else changed.

  python translate_comments.py extract   -> P3/tools/xl/<file>.json: every comment / docstring with non-ASCII text, field "en" empty
  python translate_comments.py apply     -> repo_staging/code/<file>: comments and docstrings replaced by the "en" text
  python translate_comments.py check     -> repo_staging/code/AST_CHECK.csv: AST of each file (docstrings removed) vs the original

String literals, names and logic are never touched: replacements are made only at the exact token spans of COMMENT tokens
and of docstring STRING tokens. The check compares ast.dump() of both files after docstrings are removed.
"""
import ast, csv, hashlib, io, json, re, sys, tokenize
from pathlib import Path

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
WORK = ROOT.parent
XL = P3 / "tools" / "xl"
OUT = P3 / "repo_staging" / "code"
NONASCII = re.compile(r"[^\x00-\x7f]")
WITHHELD = {"l1_selfcheck.py"}  # contains machine-specific private paths; hash kept in the hash list


def frozen_py():
    seen, out = set(), []
    for hf in (ROOT / "l1" / "CODE_HASHES.txt", ROOT / "l1t" / "CODE_HASHES.txt"):
        for line in hf.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([0-9a-f]{64})\s+(.+\.py)\s*$", line)
            if m and m.group(2) not in seen:
                seen.add(m.group(2)); out.append((m.group(2), m.group(1)))
    return out


def docstring_nodes(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = getattr(node, "body", None)
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                yield b[0].value


def items_of(src):
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    tree = ast.parse(src)
    ds_start = {(n.lineno, n.end_lineno): n for n in docstring_nodes(tree)}
    items = []
    for t in toks:
        if t.type == tokenize.COMMENT and NONASCII.search(t.string):
            items.append(dict(kind="comment", start=list(t.start), end=list(t.end), vi=t.string, en=""))
        elif t.type == tokenize.STRING and (t.start[0], t.end[0]) in ds_start and NONASCII.search(t.string):
            n = ds_start[(t.start[0], t.end[0])]
            m = re.match(r"^([rRuUbBfF]*)('''|\"\"\"|'|\")", t.string)
            items.append(dict(kind="docstring", start=list(t.start), end=list(t.end), prefix=m.group(1), quote=m.group(2),
                              vi=t.string[len(m.group(0)):-len(m.group(2))], en=""))
    return items


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def cmd_extract():
    XL.mkdir(parents=True, exist_ok=True)
    tot = 0
    for rel, h in frozen_py():
        p = WORK / rel
        src = p.read_text(encoding="utf-8")
        its = items_of(src)
        out = XL / (Path(rel).name + ".json")
        if out.exists():  # keep translations already made
            old = {(tuple(i["start"]), i["vi"]): i["en"] for i in json.load(open(out, encoding="utf-8"))["items"]}
            for i in its:
                i["en"] = old.get((tuple(i["start"]), i["vi"]), "")
        json.dump(dict(file=rel, sha256=h, items=its), open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        tot += len(its)
        print(f"{Path(rel).name:28} {len(its):4} items")
    print("total", tot)


def translated(rel, h):
    """Return (text, n_untranslated) of one frozen file with comments/docstrings replaced."""
    p = WORK / rel
    src = p.read_text(encoding="utf-8")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h, rel
    data = json.load(open(XL / (Path(rel).name + ".json"), encoding="utf-8"))
    lines = src.splitlines(keepends=True)
    offs = [0]
    for L in lines: offs.append(offs[-1] + len(L))
    pos = lambda rc: offs[rc[0] - 1] + rc[1]
    new, missing = src, 0
    for it in sorted(data["items"], key=lambda i: tuple(i["start"]), reverse=True):
        en = it["en"]
        if not en or NONASCII.search(en):
            missing += 1; print("UNTRANSLATED", Path(rel).name, it["start"]); continue
        if it["kind"] == "comment":
            rep = en if en.startswith("#") else "# " + en
            rep = rep.replace("\n", " ")
        else:
            q = it["quote"]
            assert q not in en and not en.endswith("\\"), (rel, it["start"])
            rep = it["prefix"] + q + en + q
        a, b = pos(it["start"]), pos(it["end"])
        new = new[:a] + rep + new[b:]
    return new, missing


def cmd_apply():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = 0
    for rel, h in frozen_py():
        new, m = translated(rel, h); missing += m
        if Path(rel).name in WITHHELD:  # not distributed (machine-specific private paths)
            (OUT / Path(rel).name).unlink(missing_ok=True); continue
        (OUT / Path(rel).name).write_text(new, encoding="utf-8", newline="")
    print("untranslated items:", missing)


def cmd_check():
    rows = []
    for rel, h in frozen_py():
        o = (WORK / rel).read_text(encoding="utf-8")
        tp = OUT / Path(rel).name
        held = Path(rel).name in WITHHELD
        if held:  # checked in memory only; the file is not distributed
            assert not tp.exists(), tp
            t = translated(rel, h)[0]
        else:
            t = tp.read_text(encoding="utf-8")
        same = strip_docstrings(ast.parse(o)) == strip_docstrings(ast.parse(t))
        left = [i for i in items_of(t)]
        str_vi = sum(1 for tok in tokenize.generate_tokens(io.StringIO(t).readline) if tok.type == tokenize.STRING and NONASCII.search(tok.string))
        rows.append(dict(file=Path(rel).name, distributed="no (withheld)" if held else "yes", sha256_original=h,
                         sha256_translated="" if held else hashlib.sha256(tp.read_bytes()).hexdigest(),
                         ast_identical_without_docstrings=same, non_english_comments_or_docstrings_left=len(left),
                         string_literals_with_non_ascii_kept=str_vi))
    with open(OUT / "AST_CHECK.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_ok = sum(r["ast_identical_without_docstrings"] for r in rows)
    n_dist = [r for r in rows if r["distributed"] == "yes"]
    print(f"AST identical: {n_ok}/{len(rows)} (distributed {sum(r['ast_identical_without_docstrings'] for r in n_dist)}/{len(n_dist)}, "
          f"withheld checked in memory {len(rows) - len(n_dist)}); comments/docstrings left: {sum(r['non_english_comments_or_docstrings_left'] for r in rows)}; "
          f"string literals with non-ASCII kept: {sum(r['string_literals_with_non_ascii_kept'] for r in rows)}")
    return n_ok == len(rows)


if __name__ == "__main__":
    {"extract": cmd_extract, "apply": cmd_apply, "check": cmd_check}[sys.argv[1]]()
