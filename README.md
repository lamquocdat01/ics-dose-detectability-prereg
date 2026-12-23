# Attack dose and detectability of ICS anomaly detectors: preregistered tests on HAI and Tennessee Eastman

Companion material for the manuscript *Does Event Dose Explain What ICS Anomaly Detectors Miss? Preregistered Tests on HAI and Tennessee Eastman* (Dat Lam Quoc, FPT University).

## Contents

| Folder | What it holds |
|---|---|
| `frozen_original/` | The analysis code and input tables **byte-identical** to the files hashed before each preregistered run, in the folder layout named by the two original hash lists (`CODE_HASHES_hai.txt`, `CODE_HASHES_tep.txt`). Comments and docstrings are in Vietnamese. Run `python verify_hashes.py` there to check every SHA-256: 37 files present and matching, 1 withheld, 2 third-party documents not redistributed. l1_selfcheck.py (local environment self-check) is withheld because it contains machine-specific private paths; it is not required to reproduce any result. Its SHA-256 is listed (`WITHHELD.txt`, and unchanged in the original hash list) so the frozen set remains auditable. `WITHHELD.txt` also lists the SHA-256 of three withheld original result files (see `results/` below). |
| `code/` | The same code with **only comments and docstrings translated into English**. String literals, names and logic are unchanged. `code/AST_CHECK.csv` compares, file by file, the abstract syntax tree (docstrings removed) with the original: identical for 33 of 33 Python files (32 distributed; the withheld l1_selfcheck.py was translated and checked in memory only and is not included). Some string literals (printed messages, labels) are still in Vietnamese, because strings were not edited. |
| `inputs/` | Frozen input tables. In `tag_map_2305.csv` only the free-text `note` column was translated; every other cell is identical to the original (checked; see `MANIFEST.csv`). |
| `results/hai_2305/` | Result tables of the single preregistered run on HAI 23.05. The original `gates.json` is withheld because one free-text field contains a non-English internal note; `gates_en.json` is identical in every numeric field and label (English labels by the glossary below). The field-by-field comparison is in `GATES_EN_CHECK.csv` (205/205 numeric fields and 18/18 labels identical; three free-text fields not carried over: the decision note, the hash record, which is also in `preregistration/`, and the outcome text, which the manuscript gives). The SHA-256 of the original is listed in `frozen_original/WITHHELD.txt`. |
| `results/tep_mode1/` | Result tables of the single preregistered run on the Tennessee Eastman dataset of Reinartz et al. (2021), Mode 1. The original `gates.json` is withheld because one free-text field contains a non-English internal note; `gates_en.json` is identical in every numeric field and label. The field-by-field comparison is in `GATES_EN_CHECK.csv` (519/519 numeric fields and 12/12 labels identical; the six fault-group keys are translated by the glossary). The outcome-table row is kept as `outcome_row` ("3: R1 FAIL or both N/A", the English row label of outcome table T7 in the Supplementary Material) and as the number `outcome_row_number` = 3; only the internal note after the row label is dropped. The SHA-256 of the original is listed in `frozen_original/WITHHELD.txt`. |
| `results/exploratory_hai/` | Exploratory analyses A1–A3 on HAI. They never change a gate label. The original A1 summary (`a1_summary_KHAMPHA.json`) is withheld because two free-text fields are not in English; `a1_summary_exploratory.json` is identical in every numeric field and label (27/27 numeric fields, 1/1 label; the two pre-recorded readings are translated), see `A1_SUMMARY_EN_CHECK.csv`. Its SHA-256 is listed in `frozen_original/WITHHELD.txt`. The A2 summary is released in both versions (its only Vietnamese text is a glossary label). |
| `posthoc/` | Post hoc bootstrap 95% confidence intervals for the H1 and R3 Spearman correlations, computed after the runs from the result tables only (2,000 resamples, seed 20261219; `paper_tools/posthoc_ci.py`). Post hoc; no gate label depends on them. |
| `preregistration/` | SHA-256 lines of the hashed plans. English translations of the plans, with the hashes of the Vietnamese originals, are in the Supplementary Material of the article. |
| `paper_tools/` | Scripts that build every number macro, the figures, the post hoc intervals and the static manuscript check from the files in `results/`; and the comment-translation tool with its AST check. They read no raw data. |
| `MANIFEST.csv` | Every file with its SHA-256 at the time of the run, its source and its staging status. |

## Glossary of Vietnamese labels in the original result files and code

| Vietnamese | English |
|---|---|
| ĐẠT | PASS |
| TRƯỢT | FAIL |
| KHÔNG RÕ | INCONCLUSIVE |
| KHÔNG ĐẠT | NOT MET |
| ỔN ĐỊNH | STABLE |
| KHE LỚN | LARGE GAP |
| KHE CÒN | GAP REMAINS (descriptive reading from an earlier pilot; not a gate) |
| TẠO TÁC | ARTEFACT |
| ƯỚC LƯỢNG ĐƯỢC | ESTIMABLE |
| KHÔNG ƯỚC LƯỢNG ĐƯỢC | NOT ESTIMABLE |
| KHÁM PHÁ | EXPLORATORY (file names carry the suffix `_KHAMPHA`) |
| KHÁM PHÁ (mô tả) | EXPLORATORY (descriptive) |
| mô tả | descriptive |
| hàng (kết cục) | row (of the outcome table) |
| lỗi | fault |
| mức | level (preset fault magnitude) |
| tấn công | attack |
| nhãn giả | pseudo-label |
| liều | dose |
| ngưỡng | threshold |

## Data (not redistributed)

- **HAI** (releases 22.04 and 23.05): download from the HAI dataset repository (`https://github.com/icsdataset/hai`), following its licence and terms. The run used the CSV files of `hai-22.04` and `hai-23.05`. Their SHA-256 values are in `results/hai_2305/raw_files_sha256.csv`. The two HAI documents listed in `CODE_HASHES_hai.txt` are not redistributed; obtain them from the same repository.
- **Tennessee Eastman** (Reinartz, Kulahci and Ravn, 2021): download from DTU Data, doi:10.11583/DTU.13385936. The run used Mode 1 files only. `results/tep_mode1/inventory.csv` lists the files read.

## Running the code

String literals in the code contain absolute folder paths of the machine on which the runs were made (data, working and environment folders). They are configuration constants: set them to your own folders. Each pipeline refuses to run if a hashed file has changed; to re-run with edited paths, run on a copy and expect that check to fail, or compare results against `results/`.

Environment used for the runs: Python 3.11, numpy, pandas, scipy, scikit-learn, PyTorch (CPU) and matplotlib. Exact versions are recorded in the header of `frozen_original/CODE_HASHES_hai.txt` and in the run environment files.

## Reproducing the numbers in the article from the released results

```
python paper_tools/make_numbers.py          # manuscript/numbers.tex and constants.tex
python paper_tools/make_numbers.py --trace  # also NUMBERS_TRACE.csv (number, sentence, source file, key)
python paper_tools/make_figures.py          # the four figures as PDF
python paper_tools/posthoc_ci.py            # post hoc bootstrap CIs for H1 and R3
```

The scripts expect the folder layout of the analysis project; adjust the path constants at the top of each script to this repository's layout. `make_numbers.py` and `posthoc_ci.py` read the released English files (`gates_en.json` of both runs and `a1_summary_exploratory.json`); set their `RESULTS` folder to `results/`. They read only numeric fields, which are identical to the withheld originals (see the three check files); rebuilding the manuscript numbers from the English files gives byte-identical `numbers.tex` and `constants.tex`.

## Seeds

Detectors 20261203; pseudo-labels 20261204; permutation and bootstrap 20261206; exploratory A1 20261214; post hoc bootstrap CIs 20261219. The Tennessee Eastman rehearsal seed was recorded before the rehearsal; see the Supplementary Material.

## Licence

Code: MIT (see `LICENSE`). Result tables: CC BY 4.0. The HAI and Tennessee Eastman datasets keep their own licences.

## Citation

Please cite the article (details to be added on publication) and the two datasets.
