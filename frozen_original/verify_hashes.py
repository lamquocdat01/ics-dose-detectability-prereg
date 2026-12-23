"""Verify the byte-identical frozen files against the hash lists recorded before each run.

Usage: python verify_hashes.py   (run inside frozen_original/)
Files named in WITHHELD.txt are listed in the hash lists but deliberately not distributed; they are reported as
WITHHELD, not as errors. Third-party documents listed in the hash files are not redistributed and are reported as missing.
Exit code 1 only if a distributed file does not match its hash, or a file is absent without being accounted for.
"""
import hashlib, re, sys
from pathlib import Path

here = Path(__file__).resolve().parent
held = {}
for line in (here / "WITHHELD.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(.+)$", line)
    if m:
        held[m.group(2).strip()] = m.group(1)
n = dict(ok=0, bad=0, withheld=0, third_party=0, unexplained=0)
seen = set()
for hf in ("CODE_HASHES_hai.txt", "CODE_HASHES_tep.txt"):
    for line in (here / hf).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+(.+)$", line)
        if not m:
            continue
        rel = m.group(2).strip(); p = here / rel
        if rel in seen:  # a file named in both hash lists is counted once (both lines are still checked)
            if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != m.group(1):
                n["bad"] += 1; print("MISMATCH", rel)
            continue
        seen.add(rel)
        if rel in held:
            assert held[rel] == m.group(1), rel
            n["withheld"] += 1; print("WITHHELD", rel, "(hash listed; see WITHHELD.txt)"); continue
        if not p.exists():
            third = rel.endswith(".pdf") or "/docs/" in rel
            n["third_party" if third else "unexplained"] += 1
            print("missing (third-party, not redistributed):" if third else "MISSING", rel); continue
        ok = hashlib.sha256(p.read_bytes()).hexdigest() == m.group(1)
        n["ok" if ok else "bad"] += 1
        print("OK      " if ok else "MISMATCH", rel)
print("distinct files - present and matching: {ok}; mismatching: {bad}; withheld: {withheld}; third-party not redistributed: {third_party}; "
      "missing without reason: {unexplained}".format(**n))
sys.exit(1 if n["bad"] or n["unexplained"] else 0)
