import io
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats

t0 = time.time()
rng = np.random.default_rng(20261130)

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"
PDO_RNA_CACHE = OUT_DIR / "cache_pdo3d_log2tpm.pkl"

MED_ALL = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]
MED_NONPAN = ["MED15", "MED16", "MED18", "MED23", "MED24", "MED7"]
MED_TAIL_HEAD = ["MED16", "MED18", "MED14", "MED6"]
TSNARE = ["STX4", "SNAP23"]
COG_ALL = ["COG1", "COG2", "COG3", "COG4", "COG5", "COG6", "COG7", "COG8"]
TRAFFIC_ALL = TSNARE + COG_ALL

def zscore(s):
    return (s - s.mean()) / s.std()

def ols_boot(y, x, cov_df, n_boot=2000):
    df = pd.DataFrame({"y": y, "x": x}).join(cov_df).apply(pd.to_numeric, errors="coerce").dropna()
    n = len(df)
    cov_cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    yv = zscore(df["y"]).to_numpy(dtype=np.float64)
    xv = zscore(df["x"]).to_numpy(dtype=np.float64)
    C = df[cov_cols].to_numpy(dtype=np.float64) if cov_cols else np.empty((n, 0))
    X = np.column_stack([np.ones(n), xv, C])
    coef = np.linalg.lstsq(X, yv, rcond=None)[0]
    resid = yv - X @ coef
    dof = n - X.shape[1]
    se = np.sqrt(max(float(((resid @ resid) / dof) * np.linalg.pinv(X.T @ X)[1, 1]), 1e-18))
    p_ols = float(2.0 * stats.t.sf(abs(coef[1] / se), df=dof))

    # Non-parametric case bootstrap
    betas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Xb, yb = X[idx], yv[idx]
        betas[i] = np.linalg.lstsq(Xb, yb, rcond=None)[0][1]
    ci_lo, ci_hi = np.percentile(betas, [2.5, 97.5])
    boot_p = float(2.0 * min((betas <= 0).mean(), (betas >= 0).mean()))
    return {"n": n, "beta": round(float(coef[1]), 3), "p_ols": round(p_ols, 5), "CI95": f"[{ci_lo:+.3f}, {ci_hi:+.3f}]", "p_boot": round(boot_p, 4)}

# === 1. Load 2D & 3D Matrices ===
print("[1/4] Loading 2D & 3D matrices + CNV + covariates ...")
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
common_2d, common_3d = ax2.index.tolist(), ax3.index.tolist()

c2_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in c2_raw.columns else c2_raw.columns[0]
c2 = c2_raw[c2_raw[id_c].isin(common_2d)].set_index(id_c).reindex(common_2d)
c2.columns = [c.split(" (")[0].strip() for c in c2.columns]
c2 = c2.loc[:, ~c2.columns.duplicated()]

cn_raw = pd.read_csv(DEPMAP_DIR / "PortalOmicsCNGeneLog2.csv", low_memory=False)
id_cn = "ModelID" if "ModelID" in cn_raw.columns else cn_raw.columns[0]
cn2 = cn_raw[cn_raw[id_cn].isin(common_2d)].set_index(id_cn).reindex(common_2d)
cn2.columns = [c.split(" (")[0].strip() for c in cn2.columns]
cn2 = cn2.loc[:, ~cn2.columns.duplicated()]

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

ov_genes = sorted(set(c2.columns) & set(c3_lfc.columns))
c2, c3_lfc, c3_sbf, c3_bin = c2[ov_genes], c3_lfc[ov_genes], c3_sbf[ov_genes], c3_bin[ov_genes]

frac05_2 = (c2 <= -0.5).sum(axis=0) / np.maximum(c2.notna().sum(axis=0), 1)
frac_bin_3 = (c3_bin == 1).sum(axis=0) / np.maximum(c3_bin.notna().sum(axis=0), 1)
pan_genes = [g for g in ov_genes if (frac05_2[g] >= 0.90) or (frac_bin_3[g] >= 0.90)]

# Covariates
DRIVERS = ["KRAS", "BRAF", "APC", "TP53", "SMAD4"]
cov2 = pd.DataFrame(index=common_2d)
cov2["Prolif"] = ax2["Prolif_RankZ"]
cov2["PanEss"] = c2[pan_genes].mean(axis=1)
mut_fp = DEPMAP_DIR / "OmicsSomaticMutations.csv"
with open(mut_fp, "r", encoding="utf-8", errors="ignore") as f:
    mut_hdr = [x.strip().strip('"') for x in f.readline().rstrip("\r\n").split(",")]
mod_c = next((c for c in ["ModelID", "DepMap_ID"] if c in mut_hdr), None)
gene_c = next((c for c in ["HugoSymbol", "Gene"] if c in mut_hdr), None)
use_c = [c for c in [mod_c, gene_c, "VepImpact"] if c in mut_hdr]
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
cov3["CMS_str"] = cms_sub["CMS_prediction"].astype(str).str.strip()
for c_val in ["CMS1", "CMS2", "CMS3", "CMS4"]:
    cov3[f"is_{c_val}"] = (cov3["CMS_str"] == c_val).astype(int)

# === 2. Bipolar Switch Index + 2,000x Bootstrap + CNV Control ===
print("\n[2/4] Bipolar Switch Index, 2,000x Bootstrap & CNV Control (Axis1c_InvT2_minus_PureStem) ...")
x2 = ax2["Axis1c_InvT2_minus_PureStem"]
x3 = ax3["Axis1c_InvT2_minus_PureStem"]

def build_modules(mat):
    df = pd.DataFrame(index=mat.index)
    df["MED_All10"] = mat[MED_ALL].mean(axis=1)
    df["MED_NonPan6"] = mat[MED_NONPAN].mean(axis=1)
    df["TEAD1"] = mat["TEAD1"]
    df["MED_TEAD1_Axis"] = 0.5 * (zscore(df["MED_All10"]) + zscore(df["TEAD1"]))
    df["tSNARE_2"] = mat[TSNARE].mean(axis=1)
    df["COG_8"] = mat[COG_ALL].mean(axis=1)
    df["Traffic_10"] = 0.5 * (zscore(df["tSNARE_2"]) + zscore(df["COG_8"]))
    df["Switch_MED_minus_tSNARE"] = zscore(df["MED_All10"]) - zscore(df["tSNARE_2"])
    df["Switch_MEDNonPan_minus_tSNARE"] = zscore(df["MED_NonPan6"]) - zscore(df["tSNARE_2"])
    df["Switch_Full_InvPole_minus_StemPole"] = zscore(df["MED_TEAD1_Axis"]) - zscore(df["Traffic_10"])
    return df

mod2 = build_modules(c2)
mod3s = build_modules(c3_sbf)
mod3l = build_modules(c3_lfc)

cov2_m2 = cov2[["Prolif", "PanEss", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]
cov3_m2 = cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib", "is_Meta", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]
cov3_m3 = cov3_m2.join(cov3[["is_CMS1", "is_CMS2", "is_CMS3", "is_CMS4"]])

rows = []
for col in ["MED_All10", "MED_NonPan6", "TEAD1", "tSNARE_2", "COG_8", "Switch_MED_minus_tSNARE", "Switch_MEDNonPan_minus_tSNARE", "Switch_Full_InvPole_minus_StemPole"]:
    r2 = ols_boot(mod2[col], x2, cov2_m2)
    r3 = ols_boot(mod3s[col], x3, cov3_m2)
    r3_cms = ols_boot(mod3s[col], x3, cov3_m3)
    rows.append({"Module": col, "Platform": "2D_M2(n=58)", **r2})
    rows.append({"Module": col, "Platform": "3D_sBF_M2(n=83)", **r3})
    rows.append({"Module": col, "Platform": "3D_sBF_M3+CMS(n=83)", **r3_cms})

pd.set_option("display.width", 220)
res_df = pd.DataFrame(rows)
res_df.to_csv(OUT_DIR / "step5a_bipolar_switch_bootstrap.csv", index=False)
print(res_df.to_string(index=False))

# Check 2D CNV control for key genes
print("\n  --- 2D CNV Control Check (Controlling local gene CNV in M2) ---")
for tag, gset in [("MED_All10", MED_ALL), ("MED_NonPan6", MED_NONPAN), ("TEAD1", ["TEAD1"]), ("tSNARE_2", TSNARE), ("COG_8", COG_ALL)]:
    pres_cn = [g for g in gset if g in cn2.columns]
    c_cn = cov2_m2.copy()
    c_cn["mean_CNV"] = cn2[pres_cn].mean(axis=1)
    r_cn = ols_boot(c2[gset].mean(axis=1), x2, c_cn, n_boot=1000)
    print(f"  {tag:14s} (+CNV n={r_cn['n']}): beta={r_cn['beta']:+.3f}, p_ols={r_cn['p_ols']:.5f}, CI95={r_cn['CI95']}")

# === 3. Co-dependency Matrix & 3D Library / CMS-known Stratified Checks ===
print("\n[3/4] Functional Co-dependency (Drift-cleaned) & 3D Subgroup Sensitivity ...")
def resid_vec(s, cov):
    df = pd.DataFrame({"y": s}).join(cov).apply(pd.to_numeric, errors="coerce").dropna()
    X = np.column_stack([np.ones(len(df)), df[cov.columns].to_numpy(dtype=np.float64)])
    y = df["y"].to_numpy(dtype=np.float64)
    return pd.Series(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], index=df.index)

for pname, mdf, cdf_ in [("2D (resid Prolif+PanEss)", mod2, cov2[["Prolif", "PanEss"]]), ("3D sBF (resid Prolif+PanEss+QC+Lib)", mod3s, cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib"]])]:
    rm = pd.DataFrame({c: resid_vec(mdf[c], cdf_) for c in ["MED_All10", "MED_NonPan6", "TEAD1", "tSNARE_2", "COG_8"]})
    print(f"\n  Co-dependency Spearman matrix — {pname}:")
    print(rm.corr(method="spearman").round(3).to_string())

print("\n  --- 3D Library & CMS-known Subgroup Check (Raw Spearman rho with Axis1c) ---")
subgroups = {
    "3D_All (n=83)": cov3.index,
    "3D_minLib_only": cov3.index[cov3["is_minLib"] == 1],
    "3D_v1_1_only": cov3.index[cov3["is_minLib"] == 0],
    "3D_Primary_only": cov3.index[cov3["is_Meta"] == 0],
    "3D_Metastasis_only": cov3.index[cov3["is_Meta"] == 1],
    "3D_MSS_only": cov3.index[cov3["MSI_H"] == 0],
    "3D_CMS_known_only": cov3.index[cov3["CMS_str"].isin(["CMS1", "CMS2", "CMS3", "CMS4"])],
}
sg_rows = []
for sname, idx in subgroups.items():
    row = {"Subgroup": f"{sname} (n={len(idx)})"}
    for col in ["MED_All10", "MED_NonPan6", "TEAD1", "tSNARE_2", "COG_8", "Switch_Full_InvPole_minus_StemPole"]:
        r, p = stats.spearmanr(x3.loc[idx], mod3s.loc[idx, col])
        star = "*" if p < 0.05 else ""
        row[col] = f"{r:+.3f}{star}"
    sg_rows.append(row)
print(pd.DataFrame(sg_rows).to_string(index=False))

# === 4. Peek Phase 2B External Validation Resources (Clinical, Proteomics, Drugs) ===
print("\n[4/4] Peeking Phase 2B External Validation Resources ...")
ext_files = [
    DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\CCLE_Proteomics_Metabolomics\protein_quant_current_normalized.csv.gz",
    DB_ROOT / r"04_Patient_Clinical_Cohorts\TCGA\TCGA_expr.txt",
    DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx",
    BASE / r"00_data\raw\GDSC\GDSC2_fitted_dose_response_27Oct23.xlsx",
]
for fp in ext_files:
    print(f"  {fp.name:48s} | exists={fp.exists()} | size={(fp.stat().st_size/1024/1024 if fp.exists() else 0):.1f} MB")
    if fp.exists() and fp.name == "Tables_S1_S7.xlsx":
        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
        print("    Tables_S1_S7 sheets:", wb.sheetnames)
        for sh in ["S1", "S7"]:
            if sh in wb.sheetnames:
                ws = wb[sh]
                it = ws.iter_rows(values_only=True)
                r0 = [str(x)[:25] if x is not None else "" for x in next(it)[:8]]
                r1 = [str(x)[:25] if x is not None else "" for x in next(it)[:8]]
                print(f"      [{sh}] R0={r0} | R1={r1}")
        wb.close()

# List all files in 04_Patient_Clinical_Cohorts/TCGA
tcga_dir = DB_ROOT / r"04_Patient_Clinical_Cohorts\TCGA"
if tcga_dir.exists():
    print("  TCGA folder files:", [p.name for p in tcga_dir.glob("*")])

print(f"\nDone in {time.time()-t0:.1f}s.")
