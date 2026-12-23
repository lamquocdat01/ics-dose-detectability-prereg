"""Static checks for main.tex when no TeX engine is available: macros, braces, citations, word counts, banned words."""
import re, sys
from pathlib import Path

P3 = Path(__file__).resolve().parents[1]
M = P3 / "manuscript"
tex = (M / sys.argv[1] if len(sys.argv) > 1 else M / "main.tex").read_text(encoding="utf-8")
defs = {}
for fn in ("numbers.tex", "constants.tex"):
    for mac, val in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (M / fn).read_text(encoding="utf-8")):
        defs[mac] = val
defs.update({k: "" for k in re.findall(r"\\newcommand\{\\(\w+)\}", tex)})
known = set("""documentclass usepackage linenumbers input newcommand journal begin end title author ead cortext affiliation
abstract sep section label citep citet cite paragraph ref emph caption centering small toprule midrule bottomrule multicolumn
includegraphics footnotesize linewidth item textbf bibliographystyle bibliography rho ge le lceil rceil log max text times pm infty cdot
in Delta ding yes no nr subsection corref hline frac mathrm quad sum Fig noindent footnote url href approx leq geq""".split())
used = set(re.findall(r"\\([A-Za-z]+)", re.sub(r"(?m)%.*$", "", tex)))
undefined = sorted(u for u in used if u not in defs and u not in known)
print("undefined/unknown macros:", undefined)
body = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
print("brace balance:", body.count("{") - body.count("}"), "| $ count even:", body.count("$") % 2 == 0)
bib = (M / "refs.bib").read_text(encoding="utf-8")
keys = set(re.findall(r"@\w+\{(\w+),", bib))
cites = set(sum([k.split(",") for k in re.findall(r"\\cite[pt]?\{([^}]*)\}", tex)], []))
print("citations missing in bib:", sorted(c for c in cites if c not in keys), "| bib unused:", sorted(keys - cites))
print("n references cited:", len(cites))


def expand(s):
    s = re.sub(r"\\(\w+)", lambda m: defs.get(m.group(1), " "), s)
    s = re.sub(r"[{}$\\~]", " ", s)
    return s


ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
abw = expand(ab).split()
print("abstract words:", len(abw))
mb = re.search(r"\\section\{Introduction\}(.*?)\\section\*\{Declaration of generative", tex, re.S).group(1)
mb = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", " ", mb, flags=re.S)
print("body words (excl. floats):", len(expand(mb).split()))
print("floats: figures", tex.count("\\begin{figure}"), "tables", tex.count("\\begin{table}"))
for w in ("sealed", "Cowork", " CC ", "DESKTOP", "prompt"):
    if w.lower() in tex.lower():
        print("BANNED word present:", w)
if re.search(r"(?<![A-Za-z])[A-Z]:[\\/]", tex):
    print("BANNED: drive-letter path present")
if re.search(r"[^\x00-\x7f]", tex):
    print("non-ASCII chars:", sorted(set(re.findall(r"[^\x00-\x7f]", tex))))
concl = re.search(r"\\section\{Conclusions\}(.*?)\\section\*", tex, re.S).group(1)
print("float in conclusions:", "\\begin{figure}" in concl or "\\begin{table}" in concl)
