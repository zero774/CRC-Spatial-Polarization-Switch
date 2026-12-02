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

DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
OSLO_XLSX_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx"

PROLIF_GENES = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
STEM_CORE_PURE = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]

def norm_drug(s):
    if not isinstance(s, str):
        return ""
    u = s.upper().strip()
    # Strip common salt / formulation suffixes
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

def partial_spearman_1cov(y, x, z_cov, min_n=15):
    y, x, z = np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64), np.asarray(z_cov, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    if m.sum() < min_n:
        return np.nan, np.nan
    ry = stats.rankdata(y[m])
    rx = stats.rankdata(x[m])
    rz = stats.rankdata(z[m])
    if np.ptp(ry) == 0 or np.ptp(rx) == 0 or np.ptp(rz) == 0:
        return np.nan, np.nan
    Z = np.column_stack([np.ones(m.sum()), rz])
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(m.sum() - 3, 1)
    t_val = r * np.sqrt(dof / max(1.0 - r ** 2, 1e-15))
    p = float(2.0 * stats.t.sf(abs(t_val), df=dof))
    return float(r), p

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok): return q
    pv = p[ok]; m = len(pv); order = np.argsort(pv)
    adj = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty_like(pv); out[order] = np.clip(adj, 0.0, 1.0); q[ok] = out
    return q

def stouffer_z_same_sign(rhos, pvals, ns):
    """Combine signed z-scores only when all finite correlations share the same sign."""
    valid = [(r, p, n) for r, p, n in zip(rhos, pvals, ns) if np.isfinite(r) and np.isfinite(p) and n >= 15 and r != 0]
    if len(valid) < 2:
        return np.nan, np.nan
    signs = {np.sign(r) for r, _, _ in valid}
    if len(signs) > 1:
        return np.nan, np.nan
    s_val = next(iter(signs))
    zs = [s_val * stats.norm.isf(np.clip(p, 1e-300, 1.0 - 1e-16) / 2.0) for _, p, _ in valid]
    ws = [np.sqrt(n) for _, _, n in valid]
    zm = float(np.dot(ws, zs) / np.sqrt(np.sum(np.square(ws))))
    pm = float(2.0 * stats.norm.sf(abs(zm)))
    return zm, pm

# === 0. Score DepMap 26Q3 CRC RNA lines ===
print("[0/4] Scoring DepMap 26Q3 CRC RNA lines on frozen Axis1c ...")
sigs = {}
with open(GMT_FP, "r", encoding="utf-8") as f:
    for ln in f:
        p = ln.rstrip("\r\n").split("\t")
        sigs[p[0]] = p[2:]
INV_T2 = sigs["InvFront_Tier2_Disjoint"]

model_df = pd.read_csv(DEPMAP_DIR / "Model.csv", low_memory=False)
axis_df = pd.read_csv(CRC_CLEAN_AXIS)
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_ids_all = set(axis_df[ach_col].dropna().astype(str).str.strip())

expr_raw = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in expr_raw.columns:
    expr_raw = expr_raw[expr_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in expr_raw.columns else expr_raw.columns[0]
e2_all = expr_raw[expr_raw[id_e].isin(crc_ids_all)].set_index(id_e)
drop_e = [c for c in e2_all.columns if not pd.api.types.is_numeric_dtype(e2_all[c]) or c in {"Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForModel", "IsDefaultEntryForMC"}]
e2_all = e2_all.drop(columns=drop_e, errors="ignore")
e2_all.columns = [c.split(" (")[0].strip() for c in e2_all.columns]
e2_all = e2_all.loc[:, ~e2_all.columns.duplicated()]

keep_g = (e2_all > 0).mean(axis=0) >= 0.20
rk = e2_all.loc[:, keep_g].rank(axis=1, pct=True)
zr = (rk - rk.mean(axis=0)) / rk.std(axis=0).replace(0, np.nan)
inv_s = zr[[g for g in INV_T2 if g in zr.columns]].mean(axis=1)
stem_s = zr[[g for g in STEM_CORE_PURE if g in zr.columns]].mean(axis=1)
prolif_s = zr[[g for g in PROLIF_GENES if g in zr.columns]].mean(axis=1)
sc_all = pd.DataFrame({"Axis1c": inv_s - stem_s, "Prolif": prolif_s}, index=e2_all.index)
print(f"  Scored {len(sc_all)} CRC RNA lines.")

# Build lookup: stripped/normalized name -> ModelID
name_to_mid = {}
for _, r in model_df[model_df["ModelID"].isin(sc_all.index)].iterrows():
    mid = str(r["ModelID"]).strip()
    name_to_mid[norm_id(mid)] = mid
    for col in ["StrippedCellLineName", "CellLineName", "CCLEName", "SangerModelID", "COSMICID"]:
        if col in r and pd.notna(r[col]):
            v = str(r[col]).strip()
            if v.endswith(".0"): v = v[:-2]
            name_to_mid[norm_id(v)] = mid
            if "_" in v:
                name_to_mid[norm_id(v.split("_")[0])] = mid

# === 1. Oslo CRC 620 (DSS -> InvSens_rho = +rho) ===
print("\n[1/4] Analyzing Oslo CRC 620 (DSS) ...")
wb_oslo = openpyxl.load_workbook(OSLO_XLSX_FP, read_only=True, data_only=True)
ws_s7 = wb_oslo["S7"]
it7 = ws_s7.iter_rows(values_only=True)
_ = next(it7)
hdr7 = [str(x).strip() if x is not None else "" for x in next(it7)]
rows7 = [r for r in it7 if r and r[0] is not None]
wb_oslo.close()
oslo_df = pd.DataFrame(rows7, columns=hdr7)
oslo_df["ModelID"] = oslo_df[hdr7[0]].map(lambda x: name_to_mid.get(norm_id(x)))
oslo_m = oslo_df.dropna(subset=["ModelID"])
dcols_oslo = [c for c in hdr7[1:] if c and not c.startswith("Unnamed")]
oslo_num = oslo_m[dcols_oslo].apply(pd.to_numeric, errors="coerce")
oslo_num["ModelID"] = oslo_m["ModelID"].values
oslo_mat = oslo_num.groupby("ModelID").mean()
c_oslo = sorted(set(oslo_mat.index) & set(sc_all.index))
print(f"  Oslo CRC 620 aligned lines: n={len(c_oslo)} | drugs={oslo_mat.shape[1]}")

oslo_rows = []
for d in oslo_mat.columns:
    r_raw, p_raw, n_v = spearman_pair(sc_all.loc[c_oslo, "Axis1c"], oslo_mat.loc[c_oslo, d], min_n=20)
    if np.isfinite(r_raw):
        r_pr, p_pr = partial_spearman_1cov(oslo_mat.loc[c_oslo, d], sc_all.loc[c_oslo, "Axis1c"], sc_all.loc[c_oslo, "Prolif"], min_n=20)
        oslo_rows.append({
            "drug_name": d, "drug_key": norm_drug(d),
            "n_oslo": n_v, "InvSens_rho_oslo": r_raw, "p_oslo": p_raw,
            "part_rho_oslo": r_pr, "p_part_oslo": p_pr,
            "mean_DSS": float(oslo_mat.loc[c_oslo, d].mean()),
        })
oslo_df_res = pd.DataFrame(oslo_rows)
oslo_df_res["q_oslo"] = bh_fdr(oslo_df_res["p_oslo"])

# === 2. GDSC2 (LN_IC50 -> InvSens_rho = -rho; reset_dimensions fix!) ===
print("\n[2/4] Analyzing GDSC2 (LN_IC50) ...")
g2_df_res = pd.DataFrame()
wb_g2 = openpyxl.load_workbook(GDSC2_FP, read_only=True, data_only=True)
ws_g2 = wb_g2.active
ws_g2.reset_dimensions()
itg = ws_g2.iter_rows(values_only=True)
ghdr = [str(x).replace("\ufeff", "").strip() if x is not None else "" for x in next(itg)]
print("  GDSC2 header:", ghdr[:12])
g_upper = [h.upper() for h in ghdr]

def find_gcol(cands):
    for cand in cands:
        for i, h in enumerate(g_upper):
            if h == cand or cand in h:
                return i
    return -1

i_cl = find_gcol(["CELL_LINE_NAME", "CELL_LINE"])
i_sm = find_gcol(["SANGER_MODEL_ID", "MODEL_ID", "COSMIC_ID"])
i_dn = find_gcol(["DRUG_NAME", "DRUG"])
i_pt = find_gcol(["PUTATIVE_TARGET", "TARGET"])
i_pw = find_gcol(["PATHWAY_NAME", "PATHWAY"])
i_ic = find_gcol(["LN_IC50", "IC50"])

g2_recs = []
for row in itg:
    if not row or i_dn < 0 or i_ic < 0: continue
    mid = None
    if i_sm >= 0 and row[i_sm] is not None:
        v = str(row[i_sm]).strip()
        if v.endswith(".0"): v = v[:-2]
        mid = name_to_mid.get(norm_id(v))
    if mid is None and i_cl >= 0 and row[i_cl] is not None:
        mid = name_to_mid.get(norm_id(row[i_cl]))
    if mid in sc_all.index:
        g2_recs.append((mid, row[i_dn], row[i_pt] if i_pt >= 0 else "", row[i_pw] if i_pw >= 0 else "", row[i_ic]))
wb_g2.close()

if len(g2_recs) > 0:
    g2_raw = pd.DataFrame(g2_recs, columns=["ModelID", "DRUG_NAME", "TARGET", "PATHWAY", "LN_IC50"])
    g2_raw["LN_IC50"] = pd.to_numeric(g2_raw["LN_IC50"], errors="coerce")
    g2_meta = g2_raw.drop_duplicates("DRUG_NAME").set_index("DRUG_NAME")[["TARGET", "PATHWAY"]]
    g2_mat = g2_raw.pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50", aggfunc="mean")
    c_g2 = sorted(set(g2_mat.index) & set(sc_all.index))
    print(f"  GDSC2 aligned lines: n={len(c_g2)} | drugs={g2_mat.shape[1]} | records={len(g2_raw)}")
    g2_rows = []
    for d in g2_mat.columns:
        r_raw, p_raw, n_v = spearman_pair(sc_all.loc[c_g2, "Axis1c"], g2_mat.loc[c_g2, d], min_n=18)
        if np.isfinite(r_raw):
            r_pr, p_pr = partial_spearman_1cov(g2_mat.loc[c_g2, d], sc_all.loc[c_g2, "Axis1c"], sc_all.loc[c_g2, "Prolif"], min_n=18)
            g2_rows.append({
                "drug_name": d, "drug_key": norm_drug(d),
                "target": str(g2_meta.loc[d, "TARGET"]), "pathway": str(g2_meta.loc[d, "PATHWAY"]),
                "n_gdsc2": n_v,
                "InvSens_rho_gdsc2": -r_raw, "p_gdsc2": p_raw,
                "part_InvSens_rho_gdsc2": -r_pr if np.isfinite(r_pr) else np.nan, "p_part_gdsc2": p_pr,
            })
    g2_df_res = pd.DataFrame(g2_rows)
    g2_df_res["q_gdsc2"] = bh_fdr(g2_df_res["p_gdsc2"])

# === 3. PRISM Repurposing Public 24Q2 (LFC -> InvSens_rho = -rho) ===
print("\n[3/4] Analyzing PRISM Public 24Q2 (LFC) ...")
p24_df_res = pd.DataFrame()
lfc_fp = PRISM24_DIR / "Repurposing_Public_24Q2_LFC.csv"
trt_fp = PRISM24_DIR / "Repurposing_Public_24Q2_Treatment_Meta_Data.csv"
meta24_fp = PRISM24_DIR / "Repurposing_Public_24Q2_Cell_Line_Meta_Data.csv"

if lfc_fp.exists():
    # Peek first 3 lines & 10 header cols of LFC
    with open(lfc_fp, "r", encoding="utf-8", errors="ignore") as f:
        lh0 = f.readline().rstrip("\r\n").split(",")
        lh1 = f.readline().rstrip("\r\n").split(",")
    print(f"  PRISM 24Q2 LFC cols={len(lh0)} | first_6_hdr={lh0[:6]} | first_6_r1={lh1[:6]}")

    # Map PRISM 24Q2 cell line meta if present
    cl24_to_mid = dict(name_to_mid)
    if meta24_fp.exists():
        m24 = pd.read_csv(meta24_fp, low_memory=False)
        for _, r in m24.iterrows():
            vals = [str(r[c]).strip() for c in m24.columns if pd.notna(r[c])]
            found_mid = None
            for v in vals:
                if v.startswith("ACH-"):
                    found_mid = v
                    break
            if found_mid and found_mid in sc_all.index:
                for v in vals:
                    cl24_to_mid[norm_id(v)] = found_mid

    # Map treatment/perturbation ID -> drug name & target
    pert_to_info = {}
    if trt_fp.exists():
        t24 = pd.read_csv(trt_fp, low_memory=False)
        id_tcol = next((c for c in ["pert_id", "ID", "Treatment_ID", "treatment_id", "broad_id", "Name"] if c in t24.columns), t24.columns[0])
        dn_tcol = next((c for c in ["name", "Name", "drug_name", "DRUG_NAME", "compound_name", "treatment"] if c in t24.columns), None)
        tg_tcol = next((c for c in ["target", "TARGET", "gene_symbol", "moa", "MOA"] if c in t24.columns), None)
        for _, r in t24.iterrows():
            pid = str(r[id_tcol]).strip()
            dnm = str(r[dn_tcol]).strip() if dn_tcol and pd.notna(r[dn_tcol]) else pid
            dtg = str(r[tg_tcol]).strip() if tg_tcol and pd.notna(r[tg_tcol]) else ""
            pert_to_info[pid] = (dnm, dtg)

    # Check if first col of LFC is ModelID (rows=models, cols=treatments) or treatment_id (rows=treatments, cols=models)
    c0_is_model = sum(norm_id(x) in cl24_to_mid for x in lh1[:1]) > 0 or lh0[0].lower() in {"modelid", "depmap_id", "row_id", "unnamed: 0"}
    lfc_full = pd.read_csv(lfc_fp, low_memory=False)
    idx_col = lfc_full.columns[0]
    lfc_full[idx_col] = lfc_full[idx_col].astype(str).str.strip()
    lfc_full = lfc_full.drop_duplicates(idx_col).set_index(idx_col)
    num_lfc = lfc_full.apply(pd.to_numeric, errors="coerce")

    if c0_is_model:
        # rows = cell lines, cols = treatments
        row_mids = {idx: cl24_to_mid.get(norm_id(idx)) for idx in num_lfc.index}
        valid_rows = [k for k, v in row_mids.items() if v in sc_all.index]
        sub_lfc = num_lfc.loc[valid_rows].copy()
        sub_lfc.index = [row_mids[k] for k in valid_rows]
        sub_lfc = sub_lfc.groupby(level=0).mean()
        c_p24 = sorted(set(sub_lfc.index) & set(sc_all.index))
        print(f"  PRISM 24Q2 (lines-as-rows) aligned lines: n={len(c_p24)} | treatments={sub_lfc.shape[1]}")
        p24_rows = []
        for col in sub_lfc.columns:
            r_raw, p_raw, n_v = spearman_pair(sc_all.loc[c_p24, "Axis1c"], sub_lfc.loc[c_p24, col], min_n=18)
            if np.isfinite(r_raw):
                r_pr, p_pr = partial_spearman_1cov(sub_lfc.loc[c_p24, col], sc_all.loc[c_p24, "Axis1c"], sc_all.loc[c_p24, "Prolif"], min_n=18)
                dnm, dtg = pert_to_info.get(str(col).strip(), (str(col).strip(), ""))
                p24_rows.append({
                    "drug_name": dnm, "drug_key": norm_drug(dnm), "target": dtg,
                    "n_prism24": n_v,
                    "InvSens_rho_prism24": -r_raw, "p_prism24": p_raw,
                    "part_InvSens_rho_prism24": -r_pr if np.isfinite(r_pr) else np.nan, "p_part_prism24": p_pr,
                })
    else:
        # rows = treatments, cols = cell lines
        col_mids = {col: cl24_to_mid.get(norm_id(col)) for col in num_lfc.columns}
        valid_cols = [k for k, v in col_mids.items() if v in sc_all.index]
        sub_t = num_lfc[valid_cols].T.copy()
        sub_t.index = [col_mids[k] for k in valid_cols]
        sub_t = sub_t.groupby(level=0).mean()
        c_p24 = sorted(set(sub_t.index) & set(sc_all.index))
        print(f"  PRISM 24Q2 (treatments-as-rows) aligned lines: n={len(c_p24)} | treatments={sub_t.shape[1]}")
        p24_rows = []
        for trt_id in sub_t.columns:
            r_raw, p_raw, n_v = spearman_pair(sc_all.loc[c_p24, "Axis1c"], sub_t.loc[c_p24, trt_id], min_n=18)
            if np.isfinite(r_raw):
                r_pr, p_pr = partial_spearman_1cov(sub_t.loc[c_p24, trt_id], sc_all.loc[c_p24, "Axis1c"], sc_all.loc[c_p24, "Prolif"], min_n=18)
                dnm, dtg = pert_to_info.get(str(trt_id).strip(), (str(trt_id).strip(), ""))
                p24_rows.append({
                    "drug_name": dnm, "drug_key": norm_drug(dnm), "target": dtg,
                    "n_prism24": n_v,
                    "InvSens_rho_prism24": -r_raw, "p_prism24": p_raw,
                    "part_InvSens_rho_prism24": -r_pr if np.isfinite(r_pr) else np.nan, "p_part_prism24": p_pr,
                })

    p24_df_res = pd.DataFrame(p24_rows)
    # Collapse duplicate drug_key by taking strongest |InvSens_rho|
    if len(p24_df_res) > 0:
        p24_df_res = p24_df_res[p24_df_res["drug_key"] != ""].copy()
        p24_df_res["abs_r"] = p24_df_res["InvSens_rho_prism24"].abs()
        p24_df_res = p24_df_res.sort_values("abs_r", ascending=False).drop_duplicates("drug_key").drop(columns=["abs_r"])
        p24_df_res["q_prism24"] = bh_fdr(p24_df_res["p_prism24"])

# === 4. Cross-Cohort Triangulation (Oslo 620 + GDSC2 + PRISM 24Q2) ===
print("\n====================================================================")
print("[4/4] Cross-Cohort Triangulation (Oslo 620 + GDSC2 + PRISM 24Q2)")
print("====================================================================")

oslo_clean = oslo_df_res[oslo_df_res["drug_key"] != ""].copy()
oslo_clean["abs_r"] = oslo_clean["InvSens_rho_oslo"].abs()
oslo_clean = oslo_clean.sort_values("abs_r", ascending=False).drop_duplicates("drug_key").drop(columns=["abs_r"])

tri = oslo_clean[["drug_key", "drug_name", "n_oslo", "InvSens_rho_oslo", "p_oslo", "q_oslo", "part_rho_oslo", "mean_DSS"]].copy()

if len(g2_df_res) > 0:
    g2_clean = g2_df_res[g2_df_res["drug_key"] != ""].copy()
    g2_clean["abs_r"] = g2_clean["InvSens_rho_gdsc2"].abs()
    g2_clean = g2_clean.sort_values("abs_r", ascending=False).drop_duplicates("drug_key").drop(columns=["abs_r"])
    tri = tri.merge(g2_clean[["drug_key", "target", "pathway", "n_gdsc2", "InvSens_rho_gdsc2", "p_gdsc2", "q_gdsc2", "part_InvSens_rho_gdsc2"]], on="drug_key", how="outer")

if len(p24_df_res) > 0:
    tri = tri.merge(p24_df_res[["drug_key", "drug_name", "target", "n_prism24", "InvSens_rho_prism24", "p_prism24", "q_prism24", "part_InvSens_rho_prism24"]], on="drug_key", how="outer", suffixes=("", "_p24"))
    tri["drug_name"] = tri["drug_name"].fillna(tri.get("drug_name_p24"))
    if "target_p24" in tri.columns:
        tri["target"] = tri["target"].fillna(tri["target_p24"]) if "target" in tri.columns else tri["target_p24"]

# Count cohorts tested & same-sign agreement (positive = InvFront-sensitive, negative = StemCore-sensitive)
rho_cols = [c for c in ["InvSens_rho_oslo", "InvSens_rho_gdsc2", "InvSens_rho_prism24"] if c in tri.columns]
p_cols = [c for c in ["p_oslo", "p_gdsc2", "p_prism24"] if c in tri.columns]
n_cols = [c for c in ["n_oslo", "n_gdsc2", "n_prism24"] if c in tri.columns]

n_tested, n_pos, n_neg, n_p05_pos, n_p05_neg, z_metas, p_metas = [], [], [], [], [], [], []
for _, r in tri.iterrows():
    vals = [(r[rc], r[pc], r[nc]) for rc, pc, nc in zip(rho_cols, p_cols, n_cols) if pd.notna(r[rc])]
    n_tested.append(len(vals))
    pos_v = [x for x in vals if x[0] > 0]
    neg_v = [x for x in vals if x[0] < 0]
    n_pos.append(len(pos_v))
    n_neg.append(len(neg_v))
    n_p05_pos.append(sum(1 for x in pos_v if x[1] < 0.05))
    n_p05_neg.append(sum(1 for x in neg_v if x[1] < 0.05))
    zm, pm = stouffer_z_same_sign([x[0] for x in vals], [x[1] for x in vals], [x[2] for x in vals])
    z_metas.append(zm)
    p_metas.append(pm)

tri["n_cohorts"] = n_tested
tri["n_pos_InvSens"] = n_pos
tri["n_neg_StemSens"] = n_neg
tri["n_p05_InvSens"] = n_p05_pos
tri["n_p05_StemSens"] = n_p05_neg
tri["z_meta_agree"] = z_metas
tri["p_meta_agree"] = p_metas
tri = tri.sort_values(["n_p05_InvSens", "n_p05_StemSens", "p_meta_agree"], ascending=[False, False, True])
tri.to_csv(OUT_DIR / "step5c_tri_drug_triangulation.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 28)

print(f"  Total unique normalized drugs across cohorts: {len(tri)} | Tested in >=2 cohorts: {(tri['n_cohorts']>=2).sum()} | All 3 cohorts: {(tri['n_cohorts']==3).sum()}")

show_c = [c for c in ["drug_name", "target", "n_cohorts", "InvSens_rho_oslo", "p_oslo", "InvSens_rho_gdsc2", "p_gdsc2", "InvSens_rho_prism24", "p_prism24", "p_meta_agree"] if c in tri.columns]

inv_multi = tri[(tri["n_cohorts"] >= 2) & (tri["n_pos_InvSens"] >= 2) & (tri["n_p05_InvSens"] >= 1)].sort_values(["n_p05_InvSens", "p_meta_agree"], ascending=[False, True])
print(f"\n=== [1] Multi-Cohort Concordant InvFront-Sensitive Drugs (all tested >=2 cohorts agree >0, >=1 p<0.05): n={len(inv_multi)} ===")
if len(inv_multi) > 0:
    print(inv_multi[show_c].head(20).to_string(index=False))

stem_multi = tri[(tri["n_cohorts"] >= 2) & (tri["n_neg_StemSens"] >= 2) & (tri["n_p05_StemSens"] >= 1)].sort_values(["n_p05_StemSens", "p_meta_agree"], ascending=[False, True])
print(f"\n=== [2] Multi-Cohort Concordant StemCore-Sensitive Drugs (all tested >=2 cohorts agree <0, >=1 p<0.05): n={len(stem_multi)} ===")
if len(stem_multi) > 0:
    print(stem_multi[show_c].head(20).to_string(index=False))

# Also highlight compounds mechanistically linked to Mediator/TEAD/transcription/PI3K/apoptosis or tSNARE/Golgi/secretion/WNT/IGF1R/BMI1
mech_kw = re.compile(r"MED|TEAD|YAP|TAZ|CDK|BRD|EP300|CREBBP|HDAC|PARP|PI3K|MTOR|AKT|SRC|ERK|MEK|RAF|BCL|BIRC|SURVIVIN|SNARE|STX|SNAP|GOLGI|COG|VCP|P97|WNT|LGR5|BMI1|IGF", re.I)
mech_hits = tri[(tri["n_cohorts"] >= 2) & (tri["drug_name"].str.contains(mech_kw, na=False) | tri.get("target", pd.Series("", index=tri.index)).astype(str).str.contains(mech_kw, na=False))].copy()
mech_hits["max_abs_r"] = mech_hits[rho_cols].abs().max(axis=1)
mech_hits = mech_hits.sort_values(["n_pos_InvSens", "n_neg_StemSens", "max_abs_r"], ascending=[False, False, False])
print(f"\n=== [3] Mechanistically Relevant Compounds Tested in >=2 Cohorts (top 20 by cross-cohort consistency & effect) ===")
if len(mech_hits) > 0:
    print(mech_hits[show_c].head(20).to_string(index=False))

print(f"\nDone in {time.time()-t0:.1f}s.")
