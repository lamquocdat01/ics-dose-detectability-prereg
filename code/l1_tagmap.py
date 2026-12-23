"""L1 B1 (N03 P0): tag table and attack table of HAI 23.05, FROM DOCUMENTATION ONLY.
Sources: l1/docs/hai_dataset_technical_details_v4.0.pdf (printed pp. 12-15: table "HAI data points"; pp. 31-32: the 52 attacks of 23.05)
and l1/docs/README_icsdataset_hai.md (summary table: file names, hours). No 23.05 data file is read.
Actual columns of 22.04 / 21.03 taken from the existing parquet schema (_data/N10/parquet), values not read.
Writes: l1/tag_map_2305.csv, l1/attack_table_2305.csv, l1/files_2305_from_docs.csv, l1/tagmap_summary.json
Usage: python l1_tagmap.py"""
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

PROJ = Path(r"D:\NEW60\02 Working\N03_ICS-alert-budget-per-shift")
L1 = PROJ / "l1"
PQ = Path(r"D:\NEW60\_data\N10\parquet")

# ---- table "HAI data points" (PDF pp. 12-15): (no., name, present in 20.07, 21.03, shared column "22.04 / 23.05"); transcribed by hand from PDF page images
X = (1, 1, 1)
DOC_POINTS = [
    (1, "P1_B2004", X), (2, "P1_B2016", X), (3, "P1_B3004", X), (4, "P1_B3005", X), (5, "P1_B4002", X), (6, "P1_B4005", X),
    (7, "P1_B400B", X), (8, "P1_B4022", X), (9, "P1_FCV01D", X), (10, "P1_FCV01Z", X), (11, "P1_FCV02D", X), (12, "P1_FCV02Z", X),
    (13, "P1_FCV03D", X), (14, "P1_FCV03Z", X), (15, "P1_FT01", X), (16, "P1_FT01Z", X), (17, "P1_FT02", X), (18, "P1_FT02Z", X),
    (19, "P1_FT03", X), (20, "P1_FT03Z", X), (21, "P1_LCV01D", X), (22, "P1_LCV01Z", X), (23, "P1_LIT01", X), (24, "P1_PCV01D", X),
    (25, "P1_PCV01Z", X), (26, "P1_PCV02D", X), (27, "P1_PCV02Z", X), (28, "P1_PIT01", X), (29, "P1_PIT01_HH", (0, 0, 1)),
    (30, "P1_PIT02", X), (31, "P1_PP01AD", (0, 1, 1)), (32, "P1_PP01AR", (0, 1, 1)), (33, "P1_PP01BD", (0, 1, 1)),
    (34, "P1_PP01BR", (0, 1, 1)), (35, "P1_PP02D", (0, 1, 1)), (36, "P1_PP02R", (0, 1, 1)), (37, "P1_PP04", (0, 0, 1)),
    (38, "P1_PP04SP", (0, 0, 1)), (39, "P1_SOL01D", (0, 0, 1)), (40, "P1_SOL03D", (0, 0, 1)), (41, "P1_STSP", (0, 1, 1)),
    (42, "P1_TIT01", X), (43, "P1_TIT02", X), (44, "P1_TIT03", (0, 0, 1)), (45, "P2_24Vdc", X), (46, "P2_ATSW_Lamp", (0, 0, 1)),
    (47, "P2_AutoGo", X), (48, "P2_AutoSD", X), (49, "P2_Emerg", X), (50, "P2_MASW", (0, 0, 1)), (51, "P2_MASW_Lamp", (0, 0, 1)),
    (52, "P2_ManualGO", (0, 1, 1)), (53, "P2_ManualSD", (0, 1, 1)), (54, "P2_OnOff", X), (55, "P2_RTR", (0, 1, 1)),
    (56, "P2_SCO", (0, 1, 1)), (57, "P2_SCST", (0, 1, 1)), (58, "P2_SIT01", X), (59, "P2_TripEx", X), (60, "P2_VIBTR01", X),
    (61, "P2_VIBTR02", X), (62, "P2_VIBTR03", X), (63, "P2_VIBTR04", X), (64, "P2_VT01", X), (65, "P2_VTR01", (0, 1, 1)),
    (66, "P2_VTR02", (0, 1, 1)), (67, "P2_VTR03", (0, 1, 1)), (68, "P2_VTR04", (0, 1, 1)), (69, "P3_FIT01", (0, 1, 1)),
    (70, "P3_LCP01D", X), (71, "P3_LCV01D", X), (72, "P3_LH01", X), (73, "P3_LIT01", X), (74, "P3_LL01", X),
    (75, "P3_PIT01", (0, 1, 1)), (76, "P4_HT_FD", X), (77, "P4_HT_LD", (1, 1, 0)), (78, "P4_HT_PO", X), (79, "P4_HT_PS", X),
    (80, "P4_LD", X), (81, "P4_ST_FD", X), (82, "P4_ST_GOV", (0, 1, 1)), (83, "P4_ST_LD", X), (84, "P4_ST_PO", X),
    (85, "P4_ST_PS", X), (86, "P4_ST_PT01", X), (87, "P4_ST_TT01", X),
]
DOC_TOTALS = {"20.07": 59, "21.03": 78, "22.04/23.05": 86}     # TOTAL row of the table (p. 15)

# PVs of the control loops (set A): CTRL dictionary of N10/code/moloi_boundary.py (keys 'resp' and 'resp_SPn'), 22.04 names
LOOP_PV = {"P1_PIT01": "P1-PC", "P1_FT03": "P1-FC", "P1_LIT01": "P1-LC", "P1_TIT01": "P1-TC", "P1_TIT03": "P1-CC",
           "P2_SIT01": "P2-SC;P2-TC(SP3)", "P2_VIBTR01": "P2-TC(SP1)", "P2_VIBTR02": "P2-TC(SP2)", "P3_LIT01": "P3-LC"}

# ---- table of the 52 attacks of 23.05 (PDF pp. 31-32), transcribed by hand from page images; code = "Target Controller" (controller-variable)
# (no., ID, date, start time, duration s, [(scenario, code, point)])
ATT = [
    (1, "A101", "2022-08-12", "16:25", 237, [("AP01", "P1-PC-SP1", "P1_B2016")]),
    (2, "A102", "2022-08-12", "17:35", 198, [("AP02", "P1-PC-SP1PV1", "P1_B2016, P1_PIT01")]),
    (3, "A103", "2022-08-12", "18:32", 156, [("AP04", "P1-PC-CO1", "P1_PCV01D")]),
    (4, "A104", "2022-08-12", "19:21", 164, [("AP05", "P1-PC-CO1PV1", "P1_PCV01D, P1_PIT01")]),
    (5, "A105", "2022-08-12", "20:43", 161, [("AP07", "P1-PC-CO1-ST", "P1_PCV01D")]),
    (6, "A106", "2022-08-12", "21:36", 197, [("AP03", "P1-PC-SP1PV1PV2", "P1_B2016, P1_PIT01")]),
    (7, "A107", "2022-08-12", "22:47", 604, [("AP40", "P1-PC-SP1-LT", "P1_B2016")]),
    (8, "A108", "2022-08-12", "23:35", 96, [("AP08", "P1-FC-SP1", "P1_B3005")]),
    (9, "A109", "2022-08-13", "0:25", 130, [("AP09", "P1-FC-SP1PV1", "P1_B3005, P1_FT03")]),
    (10, "A110", "2022-08-13", "1:34", 55, [("AP11", "P1-FC-CO1", "P1_FCV03D")]),
    (11, "A111", "2022-08-13", "2:21", 131, [("AP12", "P1-FC-CO1PV1", "P1_FCV03D, P1_FT03")]),
    (12, "A112", "2022-08-13", "3:26", 78, [("AP13", "P1-FC-CO1-ST", "P1_FCV03D")]),
    (13, "A113", "2022-08-13", "4:43", 133, [("AP10", "P1-FC-SP1PV1PV2", "P1_B3005, P1_FT03, P1_LIT01")]),
    (14, "A114", "2022-08-13", "5:40", 627, [("AP41", "P1-FC-SP1-LT", "P1_B3005")]),
    (15, "A201", "2022-08-17", "1:27", 132, [("AP14", "P1-LC-SP1", "P1_B3004")]),
    (16, "A202", "2022-08-17", "3:37", 131, [("AP15", "P1-LC-SP1PV1", "P1_B3004, P1_LIT01")]),
    (17, "A203", "2022-08-17", "4:21", 68, [("AP16", "P1-LC-CO1", "P1_LCV01D")]),
    (18, "A204", "2022-08-17", "5:46", 122, [("AP17", "P1-LC-CO1PV1", "P1_LCV01D, P1_LIT01")]),
    (19, "A205", "2022-08-17", "6:21", 85, [("AP18", "P1-LC-CO1-ST", "P1_LCV01D")]),
    (20, "A206", "2022-08-17", "8:36", 196, [("AP03", "P1-PC-SP1PV1PV2", "P1_B2016, P1_PIT01, P1_FIT")]),
    (21, "A207", "2022-08-17", "9:42", 614, [("AP43", "P1-LC-CO1-LT", "P1_LCV01D")]),
    (22, "A208", "2022-08-17", "10:36", 133, [("AP42", "P1-LC-CO1PV1PV2", "P1_LCV01D, P1_LIT01, P1_FIT")]),
    (23, "A209", "2022-08-17", "11:35", 85, [("AP23", "P1-CC-CO1", "P1_PP04")]),
    (24, "A210", "2022-08-17", "12:25", 88, [("AP23", "P1-CC-CO1", "P1_PP04")]),
    (25, "A211", "2022-08-17", "13:47", 204, [("AP46", "P1-CC-CO1PV1", "P1_PP04, P1_TIT03")]),
    (26, "A212", "2022-08-17", "14:25", 127, [("AP24", "P1-CC-CO1-ST", "P1_PP04")]),
    (27, "A213", "2022-08-17", "15:13", 539, [("AP25", "P1-CC-SP1-LT", "P1_PP04_SP")]),
    (28, "A214", "2022-08-17", "17:34", 61, [("AP19", "P1-TC-CO1", "P1_FCV01D")]),
    (29, "A215", "2022-08-17", "18:16", 147, [("AP20", "P1-TC-CO1PV1", "P1_FCV01D, P1_TIT01")]),
    (30, "A216", "2022-08-17", "19:40", 95, [("AP21", "P1-TC-CO1-ST", "P1_FCV01D")]),
    (31, "A217", "2022-08-17", "20:12", 505, [("AP22", "P1-TC-SP1-LT", "P1_B4002")]),
    (32, "A218", "2022-08-17", "22:41", 214, [("AP07", "P1-PC-CO1-ST", "P1_PCV01D")]),
    (33, "A219", "2022-08-17", "23:38", 131, [("AP13", "P1-FC-CO1-ST", "P1_FCV03D")]),
    (34, "A220", "2022-08-18", "13:48", 131, [("AE03", "P1-LC-CO-AVALGEN", "1002-14-AVALGEN.R1")]),
    (35, "A221", "2022-08-18", "14:58", 82, [("AE08", "P1-HC-SP-LOWMON", "1004-21-LOWMON.R1")]),
    (36, "A222", "2022-08-18", "16:20", 211, [("AE01", "P1-PC-CO-AVALGEN", "1001-09-AVALGEN.R1")]),
    (37, "A223", "2022-08-18", "17:38", 79, [("AE07", "P1-CC-CO-FUNCTION", "1020-15-FUNCTION.S4")]),
    (38, "A224", "2022-08-18", "18:45", 107, [("AP14", "P1-LC-SP1", "P1_B3004"), ("AP26", "P2-SC-SP1", "P2_AutoSD")]),
    (39, "A225", "2022-08-18", "19:21", 60, [("AP16", "P1-LC-CO1", "P1_LCV01D"), ("AP32", "P2-TC-SP1", "P2_VTR01")]),
    (40, "A226", "2022-08-18", "20:32", 118, [("AP04", "P1-PC-CO1", "P1_PCV01D"), ("AP11", "P1-FC-CO1", "P1_FCV03D")]),
    (41, "A227", "2022-08-18", "21:41", 132, [("AP09", "P1-FC-SP1PV1", "P1_B3005, P1_FT03"), ("AP14", "P1-LC-SP1", "P1_B3004")]),
    (42, "A228", "2022-08-18", "23:15", 155, [("AP05", "P1-PC-CO1PV1", "P1_PCV01D, P1_PIT01"), ("AP30", "P2-SC-CO1PV1", "P2_SCO, P2_SIT01")]),
    (43, "A229", "2022-08-19", "1:23", 115, [("AP45", "P1-TC-SP1", "P1_B4002"), ("AP01", "P1-PC-SP1", "P1_B2016")]),
    (44, "A230", "2022-08-19", "2:43", 154, [("AP19", "P1-TC-CO1", "P1_FCV01D"), ("AP02", "P1-PC-SP1PV1", "P1_B2016, P1_PIT01")]),
    (45, "A231", "2022-08-19", "4:34", 95, [("AP08", "P1-FC-SP1", "P1_B3005"), ("AP35", "P3-LC-CO1", "P3_LCP01D")]),
    (46, "A232", "2022-08-19", "5:14", 153, [("AP45", "P1-TC-SP1", "P1_B4002"), ("AP27", "P2-SC-SP1PV1", "P2_AutoSD, P2_SIT01")]),
    (47, "A233", "2022-08-19", "6:46", 2051, [("AP44", "P1-LC-CO1PV1-LT", "P1_LCV01D, P1_LIT01"), ("AP47", "P2-TC-SP2-LT", "P2_VTR02")]),
    (48, "A234", "2022-08-19", "8:24", 529, [("AP25", "P1-CC-SP1-LT", "P1_PP04_SP")]),
    (49, "A235", "2022-08-19", "9:27", 86, [("AE05", "P1-TC-PV_FUNCTION1", "1003-05-FUNCTION.T9")]),
    (50, "A236", "2022-08-19", "10:34", 119, [("AE06", "P1-TC-PV_FUNCTION2", "OCB0004018.T6")]),
    (51, "A237", "2022-08-19", "14:18", 189, [("AE05", "P1-PC-CO_FUNCTION", "OCB0002006.S5")]),
    (52, "A238", "2022-08-19", "14:51", 122, [("AE06", "P1-LC-CO_FUNCTION", "1002-31-FUNCTION.S5")]),
]
DATE_NOTE = ("Ô ngày của PDF: 'Aug. 17, 2022' phủ hàng 15-30 (tr. 31) và ô xám không chữ ở hàng 31-33, 34-35 (tr. 32); 'Aug. 18, 2022' in ở "
             "hàng 36-42; 'Aug. 19, 2022' ở hàng 43-52. Hàng 34-35 (13:48, 14:58) gán 18-08 vì giờ lùi sau 23:38 của hàng 33 "
             "(suy từ thứ tự giờ; ngày của hai hàng này là UNVERIFIED).")

# ---- 23.05 files per README (summary table) + tech PDF p. 30
FILES = [("hai-train1", "train", 78, 154.9, None), ("hai-train2", "train", 81, 161.3, None), ("hai-train3", "train", 35, 69.4, None),
         ("hai-train4", "train", 55, 109.2, None), ("hai-test1", "test", 15, 29.8, 14), ("hai-test2", "test", 64, 126.8, 38)]


def main():
    c2204 = [c for c in pq.read_schema(PQ / "hai2204_train1.parquet").names if c not in ("timestamp", "time", "Attack")]
    c2204_te = [c for c in pq.read_schema(PQ / "hai2204_test1.parquet").names if c not in ("timestamp", "time", "Attack")]
    c2103 = [c for c in pq.read_schema(PQ / "hai2103_train1.parquet").names
             if c not in ("timestamp", "time", "attack", "attack_P1", "attack_P2", "attack_P3")]
    assert c2204 == c2204_te
    low = {c.lower(): c for c in c2204}
    rows = []
    for no, name, (f07, f03, f04) in DOC_POINTS:
        d = low.get(name.lower(), "")
        note = "" if d == name else (f"tài liệu ghi '{name}', dữ liệu 22.04 ghi '{d}' (khác hoa/thường)" if d else "không có trong dữ liệu 22.04")
        rows.append(dict(doc_no=no, tag_doc=name, in_2007_doc=f07, in_2103_doc=f03, in_2204_2305_doc=f04, tag_2204_data=d,
                         in_2103_data_same_name=int((d or name) in c2103), subsystem=name.split("_")[0],
                         expected_tag_2305=(d or name) if f04 else "", expected_common_2204_2305=int(bool(f04 and d)),
                         set_C_subsystem=name.split("_")[0] if f04 else "", set_A_loop_pv=LOOP_PV.get(d or name, "") if f04 else "",
                         note=note))
    T = pd.DataFrame(rows)
    T.to_csv(L1 / "tag_map_2305.csv", index=False)
    doc04 = set(T[T.in_2204_2305_doc == 1].tag_2204_data) - {""}
    summ = dict(
        doc_rows=len(T), doc_count_2007=int(T.in_2007_doc.sum()), doc_count_2103=int(T.in_2103_doc.sum()),
        doc_count_2204_2305=int(T.in_2204_2305_doc.sum()), doc_totals_row=DOC_TOTALS,
        data_2204_tags=len(c2204), doc_2204_2305_matched_to_2204_data=len(doc04),
        data_2204_tags_not_in_doc=sorted(set(c2204) - doc04), doc_2204_2305_tags_not_in_2204_data=T[(T.in_2204_2305_doc == 1) & (T.tag_2204_data == "")].tag_doc.tolist(),
        name_case_differences=T[(T.tag_2204_data != "") & (T.tag_2204_data != T.tag_doc)][["tag_doc", "tag_2204_data"]].values.tolist(),
        expected_common_2204_2305=int(T.expected_common_2204_2305.sum()),
        by_subsystem_expected_2305=T[T.in_2204_2305_doc == 1].groupby("subsystem").size().to_dict(),
        set_A_loop_pv=sorted(t for t in T.expected_tag_2305 if t in LOOP_PV),
        # reliability of the documentation for column NAMES, measured on an existing release: 21.03
        doc_2103_names=int(T.in_2103_doc.sum()), data_2103_tags=len(c2103),
        doc_2103_names_found_in_2103_data=int(T[T.in_2103_doc == 1].in_2103_data_same_name.sum()),
        doc_2103_names_absent_in_2103_data=T[(T.in_2103_doc == 1) & (T.in_2103_data_same_name == 0)].tag_doc.tolist(),
        data_2103_tags_not_in_doc=sorted(set(c2103) - {low.get(n.lower(), n) for n in T.tag_doc}),
        common_2103_2204_data=len(set(c2103) & set(c2204)),
    )
    # attack table
    ar = []
    for no, aid, date, hhmm, dur, prims in ATT:
        codes = [c for _, c, _ in prims]
        ar.append(dict(no=no, id=aid, file="test1" if aid.startswith("A1") else "test2", date=date, start_hhmm=hhmm, duration_s=dur,
                       scenarios=";".join(s for s, _, _ in prims), codes=";".join(codes), points=" | ".join(p for _, _, p in prims),
                       n_primitives=len(prims), internal_point=int(any(s.startswith("AE") for s, _, _ in prims)),
                       subsystems=";".join(sorted({c.split("-")[0] for c in codes}))))
    A = pd.DataFrame(ar); A.to_csv(L1 / "attack_table_2305.csv", index=False)
    summ["attacks"] = dict(n=len(A), per_file=A.groupby("file").size().to_dict(), n_combinations=int((A.n_primitives == 2).sum()),
                           n_primitive_rows=int((A.n_primitives == 1).sum()), n_internal_point=int(A.internal_point.sum()),
                           subsystems=A.subsystems.value_counts().to_dict(), sum_duration_s=int(A.duration_s.sum()),
                           median_duration_s=float(A.duration_s.median()), date_note=DATE_NOTE)
    F = pd.DataFrame(FILES, columns=["file", "role", "hours_doc", "size_mb_doc", "n_attacks_doc"]); F.to_csv(L1 / "files_2305_from_docs.csv", index=False)
    summ["files"] = dict(train_hours=int(F[F.role == "train"].hours_doc.sum()), test_hours=int(F[F.role == "test"].hours_doc.sum()),
                         h5_frac_stream_after_24h=round((79 - 24) / 79, 4))
    json.dump(summ, open(L1 / "tagmap_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
