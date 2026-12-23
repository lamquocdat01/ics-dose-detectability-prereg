# Frozen original code (byte-identical)

These are the analysis code and input tables exactly as they were frozen and hashed before each preregistered run:
the HAI 23.05 run (hash list `CODE_HASHES_hai.txt`) and the Tennessee Eastman run (hash list `CODE_HASHES_tep.txt`).
The two hash lists are the original files; the preregistration documents record their SHA-256 values.

The comments, docstrings and some printed messages in these files are written in Vietnamese, the working language of the
author. They have not been edited, so that every SHA-256 value can be checked:

    python verify_hashes.py

An English version, in which only comments and docstrings were translated, is in `../code/`. Its abstract syntax trees
(with docstrings removed) were compared with these originals file by file; the result is in `../code/AST_CHECK.csv`.

One frozen file is withheld (see `WITHHELD.txt`): l1_selfcheck.py (local environment self-check) is withheld because it
contains machine-specific private paths; it is not required to reproduce any result. Its SHA-256 is listed so the frozen
set remains auditable. `verify_hashes.py` reports it as WITHHELD, not as an error.

Some string literals contain absolute paths of the machine on which the runs were made (data and working folders).
They are configuration constants: adjust them to your own folders before running the code.
The two documents of the HAI dataset listed in `CODE_HASHES_hai.txt` are not redistributed; obtain them from the HAI repository.
