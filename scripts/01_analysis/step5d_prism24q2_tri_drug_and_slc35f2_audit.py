import re
import time
import openpyxl
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
CRC_CLEAN_AXIS = BASE / "00_data" / "cleaned" / "02_Inputs" / "CRC" / "Model_Axis.csv"
GDSC2_FP = BASE / r"00_data\raw\GDSC\GDSC2_fitted_dose_response_27Oct23.xlsx"
PRISM24_DIR = BASE / r"00_data\raw\PRISM_Public_24Q2"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"
TRI_PREV_FP = OUT_DIR / "step5c_tri_drug_triangulation.csv"
OSLO_XLSX_FP = Path(r"D:\ABC\00_Public_Raw_Databases\06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx")

PROLIF_GENES = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
STEM_CORE_PURE = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]

def norm_drug(s):
    if not isinstance(s, str):
        return ""
    u = s.upper().strip()
    u = re.sub(r"\s+(HYDROCHLORIDE|MESYLATE|MALEATE|TARTRATE|SODIUM|POTASSIUM|SULFATE|TOSYLATE|BROMIDE|DIHYDROCHLORIDE|TRIFLUOROACETATE)\b", "", u)
    return re.sub(r"[^A-Z0-9]", "", u)

def norm_id(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())

def spearman_pair(a, b, min_n=15):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p), int(m.sum())

def partial_spearman_multi(y, x, cov_mat, min_n=15):
    df = pd.DataFrame({"y": y, "x": x}).join(cov_mat).apply(pd.to_numeric, errors="coerce").dropna()
    n = len(df)
    cov_cols = [c for c in cov_mat.columns if c in df.columns and df[c].nunique() > 1]
    if n < max(min_n, len(cov_cols) + 5) or df["x"].std() == 0 or df["y"].std() == 0:
        return np.nan, np.nan, n
    ry = stats.rankdata(df["y"].to_numpy(dtype=np.float64))
    rx = stats.rankdata(df["x"].to_numpy(dtype=np.float64))
    if cov_cols:
        C = np.column_stack([stats.rankdata(df[c].to_numpy(dtype=np.float64)) for c in cov_cols])
        Z = np.column_stack([np.ones(n), C])
    else:
        Z = np.ones((n, 1))
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(n - Z.shape[1] - 1, 1)
    p = float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r ** 2, 1e-15))), df=dof))
    return float(r), p, n

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok): return q
    pv = p[ok]; m = len(pv); order = np.argsort(pv)
    adj = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty_like(pv); out[order] = np.clip(adj, 0.0, 1.0); q[ok] = out
    return q

def stouffer_same_sign(vals):
    valid = [(r, p, n) for r, p, n in vals if np.isfinite(r) and np.isfinite(p) and n >= 15 and r != 0]
    if len(valid) < 2:
        return np.nan, np.nan
    signs = {np.sign(r) for r, _, _ in valid}
    if len(signs) > 1:
        return np.nan, np.nan
    s = next(iter(signs))
    zs = [s * stats.norm.isf(np.clip(p, 1e-300, 1.0 - 1e-16) / 2.0) for _, p, _ in valid]
    ws = [np.sqrt(n) for _, _, n in valid]
    zm = float(np.dot(ws, zs) / np.sqrt(np.sum(np.square(ws))))
    return zm, float(2.0 * stats.norm.sf(abs(zm)))

# === 0. Score DepMap CRC RNA lines ===
print("[0/4] Loading DepMap 26Q3 CRC RNA scores & Model lookup ...")
sigs = {}
with open(GMT_FP, "r", encoding="utf-8") as f:
    for ln in f:
        p = ln.rstrip("\r\n").split("\t")
        sigs[p[0]] = p[2:]
INV_T2 = sigs["InvFront_Tier2_Disjoint"]

model_df = pd.read_csv(DEPMAP_DIR / "Model.csv", low_memory=False)
axis_df = pd.read_csv(CRC_CLEAN_AXIS)
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_ids = set(axis_df[ach_col].dropna().astype(str).str.strip())

expr_raw = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in expr_raw.columns:
    expr_raw = expr_raw[expr_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in expr_raw.columns else expr_raw.columns[0]
e2 = expr_raw[expr_raw[id_e].isin(crc_ids)].set_index(id_e)
drop_e = [c for c in e2.columns if not pd.api.types.is_numeric_dtype(e2[c]) or c in {"Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForModel", "IsDefaultEntryForMC"}]
e2 = e2.drop(columns=drop_e, errors="ignore")
e2.columns = [c.split(" (")[0].strip() for c in e2.columns]
e2 = e2.loc[:, ~e2.columns.duplicated()]

keep_g = (e2 > 0).mean(axis=0) >= 0.20
rk = e2.loc[:, keep_g].rank(axis=1, pct=True)
zr = (rk - rk.mean(axis=0)) / rk.std(axis=0).replace(0, np.nan)
inv_s = zr[[g for g in INV_T2 if g in zr.columns]].mean(axis=1)
stem_s = zr[[g for g in STEM_CORE_PURE if g in zr.columns]].mean(axis=1)
prolif_s = zr[[g for g in PROLIF_GENES if g in zr.columns]].mean(axis=1)
sc_all = pd.DataFrame({"Axis1c": inv_s - stem_s, "Prolif": prolif_s}, index=e2.index)
crc_rna_set = set(sc_all.index)

name_to_mid = {}
for _, r in model_df[model_df["ModelID"].isin(crc_rna_set)].iterrows():
    mid = str(r["ModelID"]).strip()
    name_to_mid[norm_id(mid)] = mid
    for col in ["StrippedCellLineName", "CellLineName", "CCLEName", "SangerModelID", "COSMICID"]:
        if col in r and pd.notna(r[col]):
            v = str(r[col]).strip()
            if v.endswith(".0"): v = v[:-2]
            name_to_mid[norm_id(v)] = mid
            if "_" in v:
                name_to_mid[norm_id(v.split("_")[0])] = mid

# === 1. Parse PRISM 24Q2 Long Format Properly ===
print("\n[1/4] Parsing PRISM Public 24Q2 long-format LFC_cb ...")
trt_meta = pd.read_csv(PRISM24_DIR / "Repurposing_Public_24Q2_Treatment_Meta_Data.csv", low_memory=False)
cl_meta = pd.read_csv(PRISM24_DIR / "Repurposing_Public_24Q2_Cell_Line_Meta_Data.csv", low_memory=False)
print("  Treatment_Meta cols:", list(trt_meta.columns))
print("  Treatment_Meta head(2):\n", trt_meta.head(2).to_string(index=False))
print("  Cell_Line_Meta cols:", list(cl_meta.columns))
print("  Cell_Line_Meta head(2):\n", cl_meta.head(2).to_string(index=False))

# Determine which ID maps row_id vs profile_id
lfc_fp = PRISM24_DIR / "Repurposing_Public_24Q2_LFC.csv"
lfc_peek = pd.read_csv(lfc_fp, nrows=5)
sample_row_id = str(lfc_peek["row_id"].iloc[0])
sample_prof_id = str(lfc_peek["profile_id"].iloc[0])

# Map profile_id -> (ModelID or drug) by checking intersection with trt_meta & cl_meta
trt_id_col = None
for c in trt_meta.columns:
    vals = set(trt_meta[c].dropna().astype(str))
    if sample_prof_id in vals:
        trt_id_col = ("profile_id", c)
        break
    if sample_row_id in vals:
        trt_id_col = ("row_id", c)
        break

cl_id_col = None
for c in cl_meta.columns:
    vals = set(cl_meta[c].dropna().astype(str))
    if sample_row_id in vals:
        cl_id_col = ("row_id", c)
        break
    if sample_prof_id in vals:
        cl_id_col = ("profile_id", c)
        break

print(f"  Detected mapping: trt_id_col={trt_id_col}, cl_id_col={cl_id_col}")

# Build row_id -> ModelID map (either via cl_meta or prefix before '::')
row_to_mid = {}
if cl_id_col is not None:
    lfc_cl_key, meta_cl_key = cl_id_col
    dep_col = next((c for c in cl_meta.columns if cl_meta[c].astype(str).str.startswith("ACH-").any()), None)
    if dep_col:
        sub_cm = cl_meta[cl_meta[dep_col].astype(str).isin(crc_rna_set)]
        row_to_mid = dict(zip(sub_cm[meta_cl_key].astype(str), sub_cm[dep_col].astype(str)))
else:
    lfc_cl_key = "row_id" if sample_row_id.startswith("ACH-") else "profile_id"

# Build treatment key -> (drug_name, broad_id, dose)
lfc_trt_key = "profile_id" if lfc_cl_key == "row_id" else "row_id"
if trt_id_col is not None:
    _, meta_trt_key = trt_id_col
else:
    meta_trt_key = next((c for c in trt_meta.columns if "profile" in c.lower() or "broad" in c.lower() or "id" in c.lower()), trt_meta.columns[0])

dn_col = next((c for c in ["name", "Name", "drug_name", "compound_name", "broad_id"] if c in trt_meta.columns), trt_meta.columns[0])
dose_col = next((c for c in ["dose", "Dose", "pert_dose"] if c in trt_meta.columns), None)
trt_clean = trt_meta.drop_duplicates(meta_trt_key).set_index(meta_trt_key)
prof_to_drug = trt_clean[dn_col].astype(str).to_dict()
prof_to_dose = trt_clean[dose_col].to_dict() if dose_col else {}

# Stream-filter PRISM 24Q2 LFC for CRC lines & PASS==True
chunks_keep = []
val_col = "LFC_cb" if "LFC_cb" in lfc_peek.columns else "LFC"
for chunk in pd.read_csv(lfc_fp, chunksize=500000, low_memory=False):
    if "PASS" in chunk.columns:
        chunk = chunk[chunk["PASS"].astype(str).str.upper().eq("TRUE")]
    if row_to_mid:
        mids = chunk[lfc_cl_key].astype(str).map(row_to_mid)
    else:
        mids = chunk[lfc_cl_key].astype(str).str.split("::").str[0]
    mask = mids.isin(crc_rna_set)
    if mask.any():
        sub = chunk.loc[mask, [lfc_trt_key, val_col]].copy()
        sub["ModelID"] = mids.loc[mask].values
        chunks_keep.append(sub)

p24_res_df = pd.DataFrame()
p24_mat = pd.DataFrame()
if chunks_keep:
    p24_long = pd.concat(chunks_keep, ignore_index=True)
    p24_long[val_col] = pd.to_numeric(p24_long[val_col], errors="coerce")
    p24_long["drug_name"] = p24_long[lfc_trt_key].astype(str).map(prof_to_drug)
    p24_long["drug_key"] = p24_long["drug_name"].map(norm_drug)
    p24_long = p24_long.dropna(subset=["drug_name", val_col])
    p24_long = p24_long[p24_long["drug_key"] != ""]
    print(f"  PRISM 24Q2 filtered CRC rows: {len(p24_long)} | unique CRC lines: {p24_long['ModelID'].nunique()} | unique drugs: {p24_long['drug_key'].nunique()}")

    # Aggregate replicates/doses per (ModelID, drug_key) by mean LFC_cb (standard PRISM summary)
    dk_to_name = p24_long.drop_duplicates("drug_key").set_index("drug_key")["drug_name"].to_dict()
    p24_mat = p24_long.pivot_table(index="ModelID", columns="drug_key", values=val_col, aggfunc="mean")
    c_p24 = sorted(set(p24_mat.index) & crc_rna_set)
    print(f"  PRISM 24Q2 matrix ready: {len(c_p24)} CRC lines x {p24_mat.shape[1]} unique drugs")

    x_p24 = sc_all.loc[c_p24, "Axis1c"]
    pr_p24 = sc_all.loc[c_p24, ["Prolif"]]
    p24_rows = []
    for dk in p24_mat.columns:
        r_raw, p_raw, n_v = spearman_pair(x_p24, p24_mat.loc[c_p24, dk], min_n=18)
        if np.isfinite(r_raw):
            p24_rows.append({
                "drug_key": dk, "drug_name_p24": dk_to_name[dk],
                "n_prism24": n_v,
                "InvSens_rho_prism24": -r_raw, "p_prism24": p_raw,
            })
    p24_res_df = pd.DataFrame(p24_rows)
    p24_res_df["q_prism24"] = bh_fdr(p24_res_df["p_prism24"])
    p24_res_df.sort_values("p_prism24").to_csv(OUT_DIR / "step5d_prism24q2_drugs.csv", index=False)

# === 2. Re-extract GDSC2 names cleanly & merge ALL 3 Libraries ===
print("\n[2/4] Merging Oslo 620 + GDSC2 (with full names) + PRISM 24Q2 ...")
tri_prev = pd.read_csv(TRI_PREV_FP)

# Recover missing GDSC2 drug names directly from GDSC2 file
wb_g2 = openpyxl.load_workbook(GDSC2_FP, read_only=True, data_only=True)
ws_g2 = wb_g2.active
ws_g2.reset_dimensions()
itg = ws_g2.iter_rows(values_only=True)
ghdr = [str(x).replace("\ufeff", "").strip().upper() if x is not None else "" for x in next(itg)]
i_cl = ghdr.index("CELL_LINE_NAME")
i_sm = ghdr.index("SANGER_MODEL_ID")
i_dn = ghdr.index("DRUG_NAME")
i_ic = ghdr.index("LN_IC50")
g2_key_to_name = {}
g2_ym155_rows = []
for row in itg:
    if not row or row[i_dn] is None: continue
    dn = str(row[i_dn]).strip()
    dk = norm_drug(dn)
    if dk and dk not in g2_key_to_name:
        g2_key_to_name[dk] = dn
    if "SEPANT" in dn.upper() or "YM155" in dn.upper():
        mid = name_to_mid.get(norm_id(row[i_sm])) if row[i_sm] is not None else None
        if mid is None and row[i_cl] is not None:
            mid = name_to_mid.get(norm_id(row[i_cl]))
        if mid in crc_rna_set:
            g2_ym155_rows.append((mid, pd.to_numeric(row[i_ic], errors="coerce")))
wb_g2.close()

tri_prev["drug_name"] = tri_prev["drug_name"].fillna(tri_prev["drug_key"].map(g2_key_to_name))

if len(p24_res_df) > 0:
    tri3 = tri_prev.drop(columns=[c for c in ["n_cohorts", "n_pos_InvSens", "n_neg_StemSens", "n_p05_InvSens", "n_p05_StemSens", "z_meta_agree", "p_meta_agree"] if c in tri_prev.columns]).merge(
        p24_res_df, on="drug_key", how="outer"
    )
    tri3["drug_name"] = tri3["drug_name"].fillna(tri3["drug_name_p24"])
else:
    tri3 = tri_prev.copy()

rho_cols = [c for c in ["InvSens_rho_oslo", "InvSens_rho_gdsc2", "InvSens_rho_prism24"] if c in tri3.columns]
p_cols = [c for c in ["p_oslo", "p_gdsc2", "p_prism24"] if c in tri3.columns]
n_cols = [c for c in ["n_oslo", "n_gdsc2", "n_prism24"] if c in tri3.columns]

n_coh, n_pos, n_neg, np05_pos, np05_neg, zm_l, pm_l = [], [], [], [], [], [], []
for _, r in tri3.iterrows():
    vals = [(r[rc], r[pc], r[nc]) for rc, pc, nc in zip(rho_cols, p_cols, n_cols) if pd.notna(r[rc])]
    n_coh.append(len(vals))
    pos_v = [x for x in vals if x[0] > 0]
    neg_v = [x for x in vals if x[0] < 0]
    n_pos.append(len(pos_v)); n_neg.append(len(neg_v))
    np05_pos.append(sum(1 for x in pos_v if x[1] < 0.05))
    np05_neg.append(sum(1 for x in neg_v if x[1] < 0.05))
    zm, pm = stouffer_same_sign(vals)
    zm_l.append(zm); pm_l.append(pm)

tri3["n_cohorts"] = n_coh
tri3["n_pos_InvSens"] = n_pos
tri3["n_neg_StemSens"] = n_neg
tri3["n_p05_InvSens"] = np05_pos
tri3["n_p05_StemSens"] = np05_neg
tri3["z_meta_3lib"] = zm_l
tri3["p_meta_3lib"] = pm_l
tri3.to_csv(OUT_DIR / "step5d_3lib_drug_triangulation.csv", index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 26)
show_c = [c for c in ["drug_name", "target", "n_cohorts", "InvSens_rho_oslo", "p_oslo", "InvSens_rho_gdsc2", "p_gdsc2", "InvSens_rho_prism24", "p_prism24", "p_meta_3lib"] if c in tri3.columns]

print(f"  Total unique drugs: {len(tri3)} | >=2 libraries: {(tri3['n_cohorts']>=2).sum()} | ALL 3 libraries: {(tri3['n_cohorts']==3).sum()}")

# 3-library or >=2-library ALL-SAME-SIGN InvFront-Sensitive
inv_3 = tri3[(tri3["n_cohorts"] >= 2) & (tri3["n_pos_InvSens"] == tri3["n_cohorts"]) & (tri3["n_p05_InvSens"] >= 2)].sort_values("p_meta_3lib")
print(f"\n=== [A] ALL-COHORT CONCORDANT InvFront-Sensitive (>=2 libs p<0.05, 0 discordant): n={len(inv_3)} ===")
if len(inv_3) > 0:
    print(inv_3[show_c].head(20).to_string(index=False))

inv_any3 = tri3[(tri3["n_cohorts"] == 3) & (tri3["n_pos_InvSens"] == 3) & (tri3["n_p05_InvSens"] >= 1)].sort_values("p_meta_3lib")
print(f"\n=== [A2] ALL 3-LIBRARY CONCORDANT InvFront-Sensitive (3/3 agree >0, >=1 p<0.05): n={len(inv_any3)} ===")
if len(inv_any3) > 0:
    print(inv_any3[show_c].head(15).to_string(index=False))

# StemCore-Sensitive ALL 3-library concordant
stem_3 = tri3[(tri3["n_cohorts"] == 3) & (tri3["n_neg_StemSens"] == 3) & (tri3["n_p05_StemSens"] >= 2)].sort_values("p_meta_3lib")
print(f"\n=== [B] ALL 3-LIBRARY CONCORDANT StemCore-Sensitive (3/3 agree <0, >=2 p<0.05): n={len(stem_3)} ===")
if len(stem_3) > 0:
    print(stem_3[show_c].head(20).to_string(index=False))

# Check key benchmark drugs explicitly across all 3 libraries
print("\n=== [C] Explicit 3-Library Lookup for Key Benchmark Drugs ===")
bench_keys = [norm_drug(x) for x in ["Sepantronium bromide", "YM155", "Dasatinib", "Gedatolisib", "BMS-754807", "Linsitinib", "PTC-209", "NMS-873", "Oxaliplatin", "Palbociclib", "VE-821", "BI 2536", "Afatinib", "Osimertinib", "5-FU", "SN-38", "Irinotecan"]]
sub_b = tri3[tri3["drug_key"].isin(bench_keys) | tri3["drug_name"].astype(str).str.contains("YM155|Sepantronium|BMS-754807|PTC-209|NMS-873|Oxaliplatin|Gedatolisib", case=False, na=False)]
print(sub_b[show_c].sort_values("p_meta_3lib").to_string(index=False))

# Print Top 12 PRISM 24Q2 InvFront-Sensitive alone
if len(p24_res_df) > 0:
    print("\n=== [D] Top 12 PRISM 24Q2 InvFront-Sensitive Drugs (LFC_cb r<0 -> InvSens>0) ===")
    print(p24_res_df[p24_res_df["InvSens_rho_prism24"] > 0].sort_values("p_prism24")[["drug_name_p24", "n_prism24", "InvSens_rho_prism24", "p_prism24", "q_prism24"]].head(12).to_string(index=False))

# === 3. Crucial Mechanistic Audit: YM155 (Sepantronium bromide) vs SLC35F2 & BIRC5 ===
print("\n====================================================================")
print("[3/4] Mechanistic Audit: Sepantronium bromide (YM155) vs SLC35F2 / BIRC5")
print("====================================================================")
for g in ["SLC35F2", "BIRC5", "ABCB1", "MED14", "MED16", "MED18", "TEAD1", "STX4", "SNAP23"]:
    if g in e2.columns:
        r, p, n = spearman_pair(sc_all["Axis1c"], e2[g])
        print(f"  2D RNA Spearman(Axis1c, {g:8s}) (n={n}): rho={r:+.3f}, p={p:.5f}")

# Check SLC35F2 in 3D PDO RNA as well!
pdo_rna_fp = OUT_DIR / "cache_pdo3d_log2tpm.pkl"
ax3_fp = OUT_DIR / "step3b_axes_3d_ranknorm.csv"
if pdo_rna_fp.exists() and ax3_fp.exists():
    e3 = pd.read_pickle(pdo_rna_fp)
    ax3 = pd.read_csv(ax3_fp, index_col=0)
    c3 = sorted(set(e3.index) & set(ax3.index))
    for g in ["SLC35F2", "BIRC5", "ABCB1"]:
        if g in e3.columns:
            r, p, n = spearman_pair(ax3.loc[c3, "Axis1c_InvT2_minus_PureStem"], e3.loc[c3, g])
            print(f"  3D PDO Spearman(Axis1c, {g:8s}) (n={n}): rho={r:+.3f}, p={p:.5f}")

# Load Oslo YM155 DSS vector
wb_o = openpyxl.load_workbook(OSLO_XLSX_FP, read_only=True, data_only=True)
ws_s7 = wb_o["S7"]; it7 = ws_s7.iter_rows(values_only=True)
_ = next(it7); hdr7 = [str(x).strip() if x is not None else "" for x in next(it7)]
rows7 = [r for r in it7 if r and r[0] is not None]; wb_o.close()
odf = pd.DataFrame(rows7, columns=hdr7)
odf["ModelID"] = odf[hdr7[0]].map(lambda x: name_to_mid.get(norm_id(x)))
ym_col_o = next((c for c in hdr7 if "sepantronium" in c.lower() or "ym155" in c.lower()), None)
if ym_col_o:
    oslo_ym = odf.dropna(subset=["ModelID"]).groupby("ModelID")[ym_col_o].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
    r_slc, p_slc, n_slc = spearman_pair(oslo_ym, e2.reindex(oslo_ym.index)["SLC35F2"])
    pr_oslo_ym, pp_oslo_ym, n_pr = partial_spearman_multi(oslo_ym, sc_all["Axis1c"], pd.DataFrame({"Prolif": sc_all["Prolif"], "SLC35F2": e2["SLC35F2"], "BIRC5": e2["BIRC5"]}))
    print(f"\n  Oslo YM155 DSS vs SLC35F2 RNA: rho={r_slc:+.3f}, p={p_slc:.2e} (n={n_slc})")
    print(f"  Oslo YM155 DSS vs Axis1c | controlling Prolif + SLC35F2 + BIRC5: part_rho={pr_oslo_ym:+.3f}, p={pp_oslo_ym:.5f} (n={n_pr})")

if g2_ym155_rows:
    g2_ym = pd.DataFrame(g2_ym155_rows, columns=["ModelID", "LN_IC50"]).groupby("ModelID")["LN_IC50"].mean()
    # negate LN_IC50 so higher = more sensitive
    g2_ym_sens = -g2_ym
    r_slc2, p_slc2, n_slc2 = spearman_pair(g2_ym_sens, e2.reindex(g2_ym_sens.index)["SLC35F2"])
    pr_g2_ym, pp_g2_ym, n_pr2 = partial_spearman_multi(g2_ym_sens, sc_all["Axis1c"], pd.DataFrame({"Prolif": sc_all["Prolif"], "SLC35F2": e2["SLC35F2"], "BIRC5": e2["BIRC5"]}))
    print(f"  GDSC2 YM155 (-IC50) vs SLC35F2 RNA: rho={r_slc2:+.3f}, p={p_slc2:.2e} (n={n_slc2})")
    print(f"  GDSC2 YM155 (-IC50) vs Axis1c | controlling Prolif + SLC35F2 + BIRC5: part_rho={pr_g2_ym:+.3f}, p={pp_g2_ym:.5f} (n={n_pr2})")

# PRISM 24Q2 YM155 check if present
ym_p24_keys = [k for k in p24_mat.columns if "SEPANT" in k or "YM155" in k]
for yk in ym_p24_keys:
    p24_ym_sens = -p24_mat[yk]
    r_raw, p_raw, n_r = spearman_pair(sc_all["Axis1c"], p24_ym_sens)
    r_slc3, p_slc3, n_slc3 = spearman_pair(p24_ym_sens, e2.reindex(p24_ym_sens.index)["SLC35F2"])
    pr_p24_ym, pp_p24_ym, n_pr3 = partial_spearman_multi(p24_ym_sens, sc_all["Axis1c"], pd.DataFrame({"Prolif": sc_all["Prolif"], "SLC35F2": e2["SLC35F2"], "BIRC5": e2["BIRC5"]}))
    print(f"  PRISM 24Q2 {yk} (-LFC_cb) vs Axis1c: raw_rho={r_raw:+.3f} (p={p_raw:.5f}, n={n_r}) | vs SLC35F2={r_slc3:+.3f} | part_rho(|Prolif+SLC35F2+BIRC5)={pr_p24_ym:+.3f} (p={pp_p24_ym:.5f})")

# === 4. Print Top 10 GDSC2-only named hits (fixing earlier NaN display) ===
print("\n[4/4] Top 12 GDSC2 drugs by p_gdsc2 (names recovered):")
print(tri3.dropna(subset=["p_gdsc2"]).sort_values("p_gdsc2")[["drug_name", "target", "n_gdsc2", "InvSens_rho_gdsc2", "p_gdsc2", "q_gdsc2", "InvSens_rho_oslo", "InvSens_rho_prism24"]].head(12).to_string(index=False))

print(f"\nDone in {time.time()-t0:.1f}s.")
