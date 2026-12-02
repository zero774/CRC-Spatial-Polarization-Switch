import io
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats

t0 = time.time()

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"
PDO_RNA_CACHE = OUT_DIR / "cache_pdo3d_log2tpm.pkl"

def ols_target_effect(y, x, cov_df):
    df = pd.DataFrame({"y": y, "x": x}).join(cov_df)
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    n = len(df)
    cov_cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    if n <= len(cov_cols) + 4 or df["x"].std() == 0 or df["y"].std() == 0:
        return {"n": n, "beta": np.nan, "p_ols": np.nan, "part_r": np.nan, "p_part": np.nan}
    yv = df["y"].to_numpy(dtype=np.float64)
    xv = df["x"].to_numpy(dtype=np.float64)
    C = df[cov_cols].to_numpy(dtype=np.float64) if cov_cols else np.empty((n, 0))
    X = np.column_stack([np.ones(n), (xv - xv.mean()) / xv.std(), C])
    ys = (yv - yv.mean()) / yv.std()
    coef = np.linalg.lstsq(X, ys, rcond=None)[0]
    resid = ys - X @ coef
    dof = n - X.shape[1]
    s2 = float((resid @ resid) / dof)
    se = np.sqrt(max(float((s2 * np.linalg.pinv(X.T @ X))[1, 1]), 1e-18))
    p_ols = float(2.0 * stats.t.sf(abs(coef[1] / se), df=dof))
    Xc = np.column_stack([np.ones(n), C]) if cov_cols else np.ones((n, 1))
    ry, rx = stats.rankdata(yv), stats.rankdata(xv)
    res_y = ry - Xc @ np.linalg.lstsq(Xc, ry, rcond=None)[0]
    res_x = rx - Xc @ np.linalg.lstsq(Xc, rx, rcond=None)[0]
    pr, _ = stats.pearsonr(res_x, res_y)
    t_pr = pr * np.sqrt(max(dof, 1) / max(1.0 - pr ** 2, 1e-15))
    p_part = float(2.0 * stats.t.sf(abs(t_pr), df=max(dof, 1)))
    return {"n": n, "beta": round(float(coef[1]), 3), "p_ols": round(p_ols, 5), "part_r": round(float(pr), 3), "p_part": round(p_part, 5)}

# === 1. Load axes, CRISPR, expression ===
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
common_2d, common_3d = ax2.index.tolist(), ax3.index.tolist()

c2_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in c2_raw.columns else c2_raw.columns[0]
c2 = c2_raw[c2_raw[id_c].isin(common_2d)].set_index(id_c).reindex(common_2d)
c2.columns = [c.split(" (")[0].strip() for c in c2.columns]
c2 = c2.loc[:, ~c2.columns.duplicated()]

e2_raw = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in e2_raw.columns:
    e2_raw = e2_raw[e2_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in e2_raw.columns else e2_raw.columns[0]
e2 = e2_raw[e2_raw[id_e].isin(common_2d)].set_index(id_e).reindex(common_2d)
e2.columns = [c.split(" (")[0].strip() for c in e2.columns]
e2 = e2.loc[:, ~e2.columns.duplicated()]

def load_sanger_org_tsv(zf, member_name):
    with zf.open(member_name) as f:
        h0 = f.readline().decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
        for _ in range(4): f.readline()
        df = pd.read_csv(f, sep="\t", header=None, low_memory=False)
    mnames = [x.strip() for x in h0[3:]]
    df.columns = ["gene_id", "symbol", "ensembl_gene_id"] + mnames
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df[(df["symbol"] != "") & (df["symbol"] != "nan")].drop_duplicates("symbol").set_index("symbol")
    return df[mnames].apply(pd.to_numeric, errors="coerce").T

with zipfile.ZipFile(SANGER_FIT_ZIP, "r") as zf:
    c3_lfc = load_sanger_org_tsv(zf, "Organoids_fitness_scores_fold_change_values_20260723.tsv").reindex(common_3d)
    c3_sbf = -1.0 * load_sanger_org_tsv(zf, "Organoids_fitness_scores_scaled_bayesian_factors_20260723.tsv").reindex(common_3d).reindex(columns=c3_lfc.columns)
    c3_bin = load_sanger_org_tsv(zf, "Organoids_fitness_scores_binary_matrix_20260723.tsv").reindex(common_3d).reindex(columns=c3_lfc.columns)
e3 = pd.read_pickle(PDO_RNA_CACHE).reindex(common_3d)

ov_genes = sorted(set(c2.columns) & set(c3_lfc.columns))
c2, c3_lfc, c3_sbf, c3_bin = c2[ov_genes], c3_lfc[ov_genes], c3_sbf[ov_genes], c3_bin[ov_genes]

n_dep04_2 = (c2 <= -0.4).sum(axis=0)
frac04_2 = n_dep04_2 / np.maximum(c2.notna().sum(axis=0), 1)
frac05_2 = (c2 <= -0.5).sum(axis=0) / np.maximum(c2.notna().sum(axis=0), 1)
n_bin_3 = (c3_bin == 1).sum(axis=0)
frac_bin_3 = n_bin_3 / np.maximum(c3_bin.notna().sum(axis=0), 1)
pass_g1_both = (n_dep04_2 >= 6) & (frac04_2 >= 0.10) & (n_bin_3 >= 5)
is_pan_ess = (frac05_2 >= 0.90) | (frac_bin_3 >= 0.90)
pan_genes = [g for g in ov_genes if is_pan_ess[g]]

# === 2. Confounders (2D & 3D) ===
DRIVERS = ["KRAS", "BRAF", "APC", "TP53", "SMAD4"]
cov2 = pd.DataFrame(index=common_2d)
cov2["Prolif"] = ax2["Prolif_RankZ"]
cov2["PanEss"] = c2[pan_genes].mean(axis=1)
mut_fp = DEPMAP_DIR / "OmicsSomaticMutations.csv"
with open(mut_fp, "r", encoding="utf-8", errors="ignore") as f:
    mut_hdr = [x.strip().strip('"') for x in f.readline().rstrip("\r\n").split(",")]
mod_c = next((c for c in ["ModelID", "DepMap_ID"] if c in mut_hdr), None)
gene_c = next((c for c in ["HugoSymbol", "Gene"] if c in mut_hdr), None)
use_c = [c for c in [mod_c, gene_c, "VepImpact", "VariantInfo"] if c in mut_hdr]
mut_hits = {g: set() for g in DRIVERS}
set_2d = set(common_2d)
for chunk in pd.read_csv(mut_fp, usecols=use_c, chunksize=200000, low_memory=False):
    sub = chunk[chunk[mod_c].isin(set_2d) & chunk[gene_c].isin(DRIVERS)]
    if "VepImpact" in sub.columns:
        sub = sub[sub["VepImpact"].astype(str).str.upper().isin(["HIGH", "MODERATE"])]
    for g, grp in sub.groupby(gene_c):
        mut_hits[g].update(grp[mod_c].dropna().astype(str))
for g in DRIVERS:
    cov2[f"mut_{g}"] = [1 if m in mut_hits[g] else 0 for m in common_2d]
cov2["MSI_H"] = (c2["WRN"] <= -0.5).astype(int)

pdo_meta = pd.read_csv(PDO_META_FP)
pdo_meta["Organoid_ID"] = pdo_meta["Organoid_ID"].astype(str).str.strip()
pdo_meta["Sanger_ID"] = pdo_meta["Sanger_ID"].astype(str).str.strip()
m3 = pdo_meta[pdo_meta["Sanger_ID"].isin(common_3d)].drop_duplicates("Sanger_ID").set_index("Sanger_ID").reindex(common_3d)
org_to_sanger = m3.reset_index().set_index("Organoid_ID")["Sanger_ID"].to_dict()

cov3 = pd.DataFrame(index=common_3d)
cov3["Prolif"] = ax3["Prolif_RankZ"]
cov3["PanEss_sBF"] = c3_sbf[pan_genes].mean(axis=1)
cov3["PanEss_LFC"] = c3_lfc[pan_genes].mean(axis=1)
cov3["AUC_ROC"] = pd.to_numeric(m3["QC_AUROC_min"], errors="coerce")
cov3["is_minLib"] = m3["Screen_libraries"].astype(str).str.contains("minLib", case=False, na=False).astype(int)
cov3["is_Meta"] = m3["Source_type"].astype(str).str.contains("Meta", case=False, na=False).astype(int)

def read_zip_excel(zf, xlsx_name, sheet_name):
    wb = openpyxl.load_workbook(io.BytesIO(zf.read(xlsx_name)), read_only=True, data_only=True)
    ws = wb[sheet_name]
    it = ws.iter_rows(values_only=True)
    hdr = [str(x).strip() if x is not None else "" for x in next(it)]
    rows = [r for r in it if any(v is not None for v in r)]
    wb.close()
    return pd.DataFrame(rows, columns=hdr)

with zipfile.ZipFile(NATURE_ZIP_FP, "r") as zf:
    s3_drv = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "genomic_driver_events")
    s3_cms = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "CMS_CRIS_subtypes")
    s3_wgs = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "data_obtained_from_WGS")
    s8_sig = read_zip_excel(zf, "supplementary_table_8_revision.xlsx", "significant_biomarker_assoc")
    s8_crc = read_zip_excel(zf, "supplementary_table_8_revision.xlsx", "priority_biomarkers_COADREAD")

wgs_tmp = s3_wgs[s3_wgs["model"].astype(str).str.contains("organoid", case=False, na=False)].copy()
wgs_tmp["SID"] = wgs_tmp["sanger_ID"].astype(str).str.strip()
cov3["MSI_H"] = wgs_tmp.drop_duplicates("SID").set_index("SID").reindex(common_3d)["msStatus"].astype(str).str.contains("MSI|High|Instab", case=False, na=False).astype(int)

d_tmp = s3_drv.copy()
d_tmp["SID"] = d_tmp["sanger_ID"].astype(str).str.strip()
for g in DRIVERS:
    hits = set(d_tmp.loc[d_tmp["gene"].astype(str).str.strip() == g, "SID"])
    cov3[f"mut_{g}"] = [1 if s in hits else 0 for s in common_3d]

cms_tmp = s3_cms.copy()
cms_tmp["SID"] = cms_tmp["sample_ID"].astype(str).str.strip().map(lambda x: org_to_sanger.get(x, x))
cms_sub = cms_tmp.drop_duplicates("SID").set_index("SID").reindex(common_3d)
for c_val in ["CMS1", "CMS2", "CMS3", "CMS4"]:
    cov3[f"is_{c_val}"] = (cms_sub["CMS_prediction"].astype(str).str.strip() == c_val).astype(int)

# === 3. Candidate Complex Stress Tests (Full + Non-Pan-Essential Subset + Subunit Anatomy) ===
CANDS = [
    ("CRSP_Mediator2_910", "Axis1c_InvT2_minus_PureStem", ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]),
    ("ARC_Mediator_232", "Axis1c_InvT2_minus_PureStem", ["ACAD8", "MED1", "MED12", "MED13", "MED14", "MED15", "MED17", "MED23", "MED24", "MED25", "MED26", "MED4", "MED6", "MED7", "MED8"]),
    ("MRIT_BCL2L1_CFLAR_5749", "Axis1b_InvT2_NoProlif", ["BCL2L1", "CASP8", "CFLAR"]),
    ("MRIT_on_Axis1c", "Axis1c_InvT2_minus_PureStem", ["BCL2L1", "CASP8", "CFLAR"]),
    ("ESCRT_I_8134", "Axis1b_InvT2_NoProlif", ["MVB12B", "PDCD6", "PDCD6IP", "TSG101", "VPS28", "VPS37A"]),
    ("ESCRT_III_1186", "Axis1b_InvT2_NoProlif", ["CHMP1A", "CHMP1B", "CHMP2A", "CHMP2B", "CHMP3", "CHMP4A", "CHMP4B", "CHMP4C", "CHMP5", "CHMP6"]),
    ("PTEFb_CDK9_2873", "Axis1b_InvT2_NoProlif", ["CCNT1", "CDK9", "HEXIM1"]),
    ("MBD3_NuRD_7947", "Axis1b_InvT2_NoProlif", ["CDK2AP1", "CHD3", "CHD4", "GATAD2A", "GATAD2B", "HDAC1", "HDAC2", "MBD3", "MTA2", "RBBP4", "RBBP7", "ZMYND8", "ZNF598"]),
    ("ING5_KAT6_7253", "Axis1b_InvT2_NoProlif", ["BRPF3", "ING5", "KAT6A", "KAT6B", "MEAF6"]),
    ("tSNARE_STX4_SNAP23_core", "Axis1c_InvT2_minus_PureStem", ["STX4", "SNAP23"]),
]

cov2_m1 = cov2[["Prolif", "PanEss"]]
cov2_m2 = cov2[["Prolif", "PanEss", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]
cov3_m1 = cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib"]]
cov3_m2 = cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib", "is_Meta", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]
cov3_m3 = cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib", "is_Meta", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H", "is_CMS1", "is_CMS2", "is_CMS3", "is_CMS4"]]
cov3_lfc_m2 = cov3[["Prolif", "PanEss_LFC", "AUC_ROC", "is_minLib", "is_Meta", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 25)
summary_rows = []
all_cand_genes = set()

for cname, ax_name, genes in CANDS:
    pres = [g for g in genes if g in ov_genes]
    nonpan = [g for g in pres if not is_pan_ess[g]]
    all_cand_genes.update(pres)

    print(f"\n===========================================================================")
    print(f"CANDIDATE: {cname} | Axis={ax_name} | n_cov={len(pres)} (non-pan={len(nonpan)})")
    print(f"===========================================================================")

    # Subunit drift-cleaned M1 & M2 anatomy
    sub_rows = []
    for g in pres:
        r2_m1 = ols_target_effect(c2[g], ax2[ax_name], cov2_m1)
        r3_m1 = ols_target_effect(c3_sbf[g], ax3[ax_name], cov3_m1)
        r3_m2 = ols_target_effect(c3_sbf[g], ax3[ax_name], cov3_m2)
        sub_rows.append({
            "gene": g, "G1": bool(pass_g1_both[g]), "Pan": bool(is_pan_ess[g]),
            "n2d": int(n_dep04_2[g]), "n3d": int(n_bin_3[g]),
            "pr2_M1": r2_m1["part_r"], "p2_M1": r2_m1["p_part"],
            "pr3s_M1": r3_m1["part_r"], "p3s_M1": r3_m1["p_part"],
            "pr3s_M2": r3_m2["part_r"], "p3s_M2": r3_m2["p_part"],
        })
    print(pd.DataFrame(sub_rows).to_string(index=False))

    # Complex-level stress tests: ALL covered subunits vs Non-Pan-Essential subunits only
    for tag, gset in [("ALL_SUB", pres), ("NONPAN_ONLY", nonpan)]:
        if len(gset) == 0 or (tag == "NONPAN_ONLY" and len(gset) == len(pres)):
            continue
        y2, y3s, y3l = c2[gset].mean(axis=1), c3_sbf[gset].mean(axis=1), c3_lfc[gset].mean(axis=1)
        t2_m1 = ols_target_effect(y2, ax2[ax_name], cov2_m1)
        t2_m2 = ols_target_effect(y2, ax2[ax_name], cov2_m2)
        t3_m1 = ols_target_effect(y3s, ax3[ax_name], cov3_m1)
        t3_m2 = ols_target_effect(y3s, ax3[ax_name], cov3_m2)
        t3_m3 = ols_target_effect(y3s, ax3[ax_name], cov3_m3)
        t3l_m2 = ols_target_effect(y3l, ax3[ax_name], cov3_lfc_m2)
        print(f"  [{tag} n={len(gset)}] 2D M1: b={t2_m1['beta']:+.3f} (p={t2_m1['p_ols']:.4f}, pr={t2_m1['part_r']:+.3f}) | 2D M2(Drv+MSI): b={t2_m2['beta']:+.3f} (p={t2_m2['p_ols']:.4f}, pr={t2_m2['part_r']:+.3f}, pp={t2_m2['p_part']:.4f})")
        print(f"  [{tag} n={len(gset)}] 3D sBF M1: b={t3_m1['beta']:+.3f} (p={t3_m1['p_ols']:.4f}) | M2(Drv+MSI): b={t3_m2['beta']:+.3f} (p={t3_m2['p_ols']:.4f}, pr={t3_m2['part_r']:+.3f}) | M3(+CMS): b={t3_m3['beta']:+.3f} (p={t3_m3['p_ols']:.4f}, pr={t3_m3['part_r']:+.3f}) | LFC M2: b={t3l_m2['beta']:+.3f} (p={t3l_m2['p_ols']:.4f})")
        summary_rows.append({
            "Candidate": cname, "Subset": tag, "Axis": ax_name, "n_genes": len(gset),
            "2D_M2_b": t2_m2["beta"], "2D_M2_p": t2_m2["p_ols"], "2D_M2_pr": t2_m2["part_r"], "2D_M2_pp": t2_m2["p_part"],
            "3Ds_M2_b": t3_m2["beta"], "3Ds_M2_p": t3_m2["p_ols"], "3Ds_M2_pr": t3_m2["part_r"], "3Ds_M2_pp": t3_m2["p_part"],
            "3Ds_M3_b": t3_m3["beta"], "3Ds_M3_p": t3_m3["p_ols"], "3Ds_M3_pr": t3_m3["part_r"], "3Ds_M3_pp": t3_m3["p_part"],
            "3Dl_M2_b": t3l_m2["beta"], "3Dl_M2_p": t3l_m2["p_ols"],
        })

print("\n===========================================================================")
print("SUMMARY SCOREBOARD (ALL M2/M3 CONFOUND-ADJUSTED)")
print("===========================================================================")
sum_df = pd.DataFrame(summary_rows)
sum_df.to_csv(OUT_DIR / "step4b_final_candidates_scoreboard.csv", index=False)
print(sum_df.to_string(index=False))

print("\n===========================================================================")
print("TABLE S8 COLLISION CHECK (Colorectal only)")
print("===========================================================================")
s8_col = s8_sig[(s8_sig["Gene"].astype(str).str.strip().isin(all_cand_genes)) & (s8_sig["ct"].astype(str).str.contains("Colorectal", case=False, na=False))]
print(f"  Colorectal hits in Table S8 significant_biomarker_assoc: {len(s8_col)}")
if len(s8_col) > 0:
    print(s8_col[["Feature", "Gene", "Feature_type", "b_coef", "P_val_LRT_BH", "ASSOCIATION_EFFECT", "biomarker_class"]].to_string(index=False))

print(f"\nDone in {time.time()-t0:.1f}s.")
