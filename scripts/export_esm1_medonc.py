import io, re, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from scipy import stats

t0 = time.time()
rng = np.random.default_rng(20261130)

# ==============================================================================
# 0. PATHS & CANONICAL DEFINITIONS
# ==============================================================================
BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"
CCLE_PROT_FP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\CCLE_Proteomics_Metabolomics\protein_quant_current_normalized.csv.gz"
OSLO_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx"
GDSC2_FP = BASE / r"00_data\raw\GDSC\GDSC2_fitted_dose_response_27Oct23.xlsx"
TCGA_RAW_DIR = DB_ROOT / r"04_Patient_Clinical_Cohorts\TCGA"
OUT_XLSX = BASE / "09_Medical_Oncology_Revision" / "ESM_1.xlsx"

MED_ALL = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]
MED_NONPAN = ["MED15", "MED16", "MED18", "MED23", "MED24", "MED7"]
TSNARE = ["STX4", "SNAP23"]
SNARE_731 = ["STX4", "SNAP23", "VAMP2"]
DRIVERS = ["KRAS", "BRAF", "APC", "TP53", "SMAD4"]
ANCHORS = ["EMP1", "LAMC2", "ANXA1", "MMP7", "TACSTD2", "KRT17", "LGR5", "ASCL2", "MKI67"]
STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
PROLIF_GENES = ["MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "BIRC5", "AURKA", "AURKB", "PCNA", "MCM2", "MCM6", "UBE2C", "CDC20", "TYMS", "RRM2"]

zscore = lambda s: (s - s.mean()) / s.std()
norm_id = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper()) if pd.notna(s) else ""

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    out = np.empty(m)
    out[order] = ranked
    q[ok] = out
    return q

def sp_pair(a, b, min_n=6):
    df = pd.DataFrame({"a": pd.to_numeric(a, errors="coerce"), "b": pd.to_numeric(b, errors="coerce")}).dropna()
    if len(df) < min_n:
        return len(df), np.nan, np.nan
    r, p = stats.spearmanr(df["a"], df["b"])
    return len(df), float(r), float(p)

def partial_sp_raw(y, x, cov_df):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(
        cov_df.apply(pd.to_numeric, errors="coerce")
    ).dropna()
    n = len(df)
    if n < 8:
        return n, np.nan, np.nan
    cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    ry = stats.rankdata(df["y"].to_numpy(float))
    rx = stats.rankdata(df["x"].to_numpy(float))
    Z = np.column_stack([np.ones(n)] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((n, 1))
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(n - len(cols) - 2, 1)
    p = float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r**2, 1e-15))), df=dof))
    return n, float(r), p

def williams_test(r12, r13, r23, n):
    if n <= 3 or not all(np.isfinite([r12, r13, r23])):
        return np.nan
    detR = max(1.0 - r12**2 - r13**2 - r23**2 + 2.0 * r12 * r13 * r23, 1e-15)
    rbar = 0.5 * (r12 + r13)
    denom = 2.0 * ((n - 1.0) / (n - 3.0)) * detR + (rbar**2) * ((1.0 - r23) ** 3)
    if denom <= 0:
        return np.nan
    t_val = (r12 - r13) * np.sqrt(((n - 1.0) * (1.0 + r23)) / denom)
    return float(2.0 * stats.t.sf(abs(t_val), df=n - 3))

def ols_full_boot(y, x, cov_df=None, n_boot=2000):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")})
    cols = []
    if cov_df is not None and not cov_df.empty:
        df = df.join(cov_df.apply(pd.to_numeric, errors="coerce")).dropna()
        cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    else:
        df = df.dropna()
    n = len(df)
    yv = zscore(df["y"]).to_numpy(float)
    xv = zscore(df["x"]).to_numpy(float)
    X = np.column_stack([np.ones(n), xv, df[cols].to_numpy(float)]) if cols else np.column_stack([np.ones(n), xv])
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    res = yv - X @ b
    dof = max(n - X.shape[1], 1)
    se = np.sqrt(max(float(((res @ res) / dof) * np.linalg.pinv(X.T @ X)[1, 1]), 1e-18))
    tcrit = float(stats.t.ppf(0.975, df=dof))
    b1 = float(b[1])
    p_ols = float(2.0 * stats.t.sf(abs(b1 / se), df=dof))
    ci_lo, ci_hi = b1 - tcrit * se, b1 + tcrit * se

    if n_boot > 0:
        bs = np.empty(n_boot, dtype=float)
        for bi in range(n_boot):
            idx = rng.integers(0, n, size=n)
            bs[bi] = np.linalg.lstsq(X[idx], yv[idx], rcond=None)[0][1]
        blo, bhi = np.percentile(bs, [2.5, 97.5])
        same_sign = float(np.mean(np.sign(bs) == np.sign(b1)))
    else:
        blo = bhi = same_sign = np.nan
    return {
        "n": n, "beta": round(b1, 4), "SE": round(se, 4),
        "OLS_95CI_Lo": round(ci_lo, 4), "OLS_95CI_Hi": round(ci_hi, 4), "P_OLS": p_ols,
        "Boot2000_95CI_Lo": round(float(blo), 4) if np.isfinite(blo) else np.nan,
        "Boot2000_95CI_Hi": round(float(bhi), 4) if np.isfinite(bhi) else np.nan,
        "Boot2000_SameSign_Frac": round(same_sign, 4) if np.isfinite(same_sign) else np.nan,
    }

def cox_ph_breslow(time_s, event_s, X_df):
    df = pd.DataFrame({"t": pd.to_numeric(time_s, errors="coerce"), "e": pd.to_numeric(event_s, errors="coerce")}).join(X_df.apply(pd.to_numeric, errors="coerce")).dropna()
    df = df[(df["t"] > 0) & df["e"].isin([0, 1])].copy()
    cols = [c for c in X_df.columns if df[c].nunique() > 1]
    n, k = len(df), len(cols)
    if n < 15 or k == 0 or df["e"].sum() < 5:
        return np.nan, np.nan, np.nan, np.nan, n, int(df["e"].sum())
    X = np.empty((n, k), dtype=float)
    for j, c in enumerate(cols):
        v = df[c].to_numpy(float)
        u = np.unique(v)
        if len(u) == 2 and set(u).issubset({0.0, 1.0}):
            X[:, j] = v
        else:
            sd = v.std()
            X[:, j] = (v - v.mean()) / (sd if sd > 0 else 1.0)
    t = df["t"].to_numpy(float); e = df["e"].to_numpy(float)
    order = np.argsort(-t)
    t, e, X = t[order], e[order], X[order]
    beta = np.zeros(k)
    for _ in range(40):
        eb = np.clip(X @ beta, -30, 30); w = np.exp(eb)
        cw = np.cumsum(w); cwx = np.cumsum(w[:, None] * X, axis=0)
        cwxx = np.einsum("i,ij,ik->ijk", w, X, X).cumsum(axis=0)
        grad = np.zeros(k); hess = np.zeros((k, k))
        for i in range(n):
            if e[i] == 1:
                grad += X[i] - cwx[i] / cw[i]
                hess += (cwxx[i] / cw[i]) - np.outer(cwx[i] / cw[i], cwx[i] / cw[i])
        try:
            step = np.linalg.solve(hess + 1e-8 * np.eye(k), grad)
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eb = np.clip(X @ beta, -30, 30); w = np.exp(eb); cw = np.cumsum(w); cwx = np.cumsum(w[:, None] * X, axis=0); cwxx = np.einsum("i,ij,ik->ijk", w, X, X).cumsum(axis=0)
    info = np.zeros((k, k))
    for i in range(n):
        if e[i] == 1:
            info += (cwxx[i] / cw[i]) - np.outer(cwx[i] / cw[i], cwx[i] / cw[i])
    cov_b = np.linalg.pinv(info + 1e-10 * np.eye(k))
    se0 = np.sqrt(max(float(cov_b[0, 0]), 1e-18))
    hr = float(np.exp(np.clip(beta[0], -10, 10)))
    lo = float(np.exp(np.clip(beta[0] - 1.96 * se0, -10, 10)))
    hi = float(np.exp(np.clip(beta[0] + 1.96 * se0, -10, 10)))
    p = float(2.0 * stats.norm.sf(abs(beta[0] / se0)))
    return hr, lo, hi, p, n, int(e.sum())

def logrank_2grp(t, e, g):
    df = pd.DataFrame({"t": pd.to_numeric(t, errors="coerce"), "e": pd.to_numeric(e, errors="coerce"), "g": g}).dropna()
    df = df[df["t"] > 0]
    O1 = E1 = V = 0.0
    for ti in np.sort(df.loc[df["e"] == 1, "t"].unique()):
        r1 = float(((df["t"] >= ti) & (df["g"] == 1)).sum())
        r0 = float(((df["t"] >= ti) & (df["g"] == 0)).sum())
        r = r1 + r0
        if r <= 1:
            continue
        d1 = float(((df["t"] == ti) & (df["e"] == 1) & (df["g"] == 1)).sum())
        d0 = float(((df["t"] == ti) & (df["e"] == 1) & (df["g"] == 0)).sum())
        d = d1 + d0
        O1 += d1; E1 += d * (r1 / r)
        V += (r1 * r0 * d * (r - d)) / (r * r * (r - 1.0))
    z2 = ((O1 - E1) ** 2) / V if V > 0 else 0.0
    return len(df), int(df["e"].sum()), int((df["g"] == 1).sum()), int((df["g"] == 0).sum()), float(stats.chi2.sf(z2, df=1))

def read_zip_excel(zf, xlsx_name, sheet_name):
    wb = openpyxl.load_workbook(io.BytesIO(zf.read(xlsx_name)), read_only=True, data_only=True)
    ws = wb[sheet_name]
    it = ws.iter_rows(values_only=True)
    hdr = [str(x).strip() if x is not None else "" for x in next(it)]
    rows = [r for r in it if any(v is not None for v in r)]
    wb.close()
    return pd.DataFrame(rows, columns=hdr)

def load_sanger_tsv(zf, member):
    with zf.open(member) as f:
        h0 = f.readline().decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
        for _ in range(4): f.readline()
        df = pd.read_csv(f, sep="\t", header=None, low_memory=False)
    mnames = [x.strip() for x in h0[3:]]
    df.columns = ["gene_id", "symbol", "ensembl_gene_id"] + mnames
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df[(df["symbol"] != "") & (df["symbol"] != "nan")].drop_duplicates("symbol").set_index("symbol")
    return df[mnames].apply(pd.to_numeric, errors="coerce").T

def read_gmt(fp):
    out = {}
    for ln in fp.read_text(encoding="utf-8-sig").splitlines():
        parts = [x.strip() for x in ln.split("\t") if x.strip()]
        if len(parts) >= 3:
            out[parts[0]] = parts[2:]
    return out

# ==============================================================================
# 1. LOAD CORE 2D & 3D MATRICES & CANONICAL step5a COVARIATES
# ==============================================================================
print("[1/7] Loading canonical 2D/3D matrices & covariates ...")
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
c2_ids, c3_ids = ax2.index.tolist(), ax3.index.tolist()
x2_v, x3_v = ax2["Axis1c_InvT2_minus_PureStem"], ax3["Axis1c_InvT2_minus_PureStem"]

c2_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in c2_raw.columns else c2_raw.columns[0]
c2 = c2_raw[c2_raw[id_c].isin(c2_ids)].set_index(id_c).reindex(c2_ids)
c2.columns = [c.split(" (")[0].strip() for c in c2.columns]
c2 = c2.loc[:, ~c2.columns.duplicated()]

cnv_raw = pd.read_csv(DEPMAP_DIR / "PortalOmicsCNGeneLog2.csv", low_memory=False)
id_cn = "ModelID" if "ModelID" in cnv_raw.columns else cnv_raw.columns[0]
cnv2 = cnv_raw[cnv_raw[id_cn].isin(c2_ids)].set_index(id_cn)
cnv2.columns = [c.split(" (")[0].strip() for c in cnv2.columns]
cnv2 = cnv2.loc[:, ~cnv2.columns.duplicated()]
cnv_ov = sorted(set(c2_ids) & set(cnv2.index))

with zipfile.ZipFile(SANGER_FIT_ZIP, "r") as zf:
    c3_lfc = load_sanger_tsv(zf, "Organoids_fitness_scores_fold_change_values_20260723.tsv").reindex(c3_ids)
    c3_sbf = -1.0 * load_sanger_tsv(zf, "Organoids_fitness_scores_scaled_bayesian_factors_20260723.tsv").reindex(c3_ids).reindex(columns=c3_lfc.columns)
    c3_bin = load_sanger_tsv(zf, "Organoids_fitness_scores_binary_matrix_20260723.tsv").reindex(c3_ids).reindex(columns=c3_lfc.columns)

ov_genes = sorted(set(c2.columns) & set(c3_lfc.columns))
c2, c3_sbf, c3_bin = c2[ov_genes], c3_sbf[ov_genes], c3_bin[ov_genes]
frac05_2 = (c2 <= -0.5).sum(axis=0) / np.maximum(c2.notna().sum(axis=0), 1)
frac_bin_3 = (c3_bin == 1).sum(axis=0) / np.maximum(c3_bin.notna().sum(axis=0), 1)
pan_genes = [g for g in ov_genes if (frac05_2[g] >= 0.90) or (frac_bin_3[g] >= 0.90)]

# 2D covariates (VepImpact HIGH/MODERATE)
cov2 = pd.DataFrame({"Prolif": ax2["Prolif_RankZ"], "PanEss": c2[pan_genes].mean(axis=1)}, index=c2_ids)
mut_fp = DEPMAP_DIR / "OmicsSomaticMutations.csv"
mut_hdr = pd.read_csv(mut_fp, nrows=0).columns.tolist()
mod_c = "ModelID" if "ModelID" in mut_hdr else "DepMap_ID"
gene_c = "HugoSymbol" if "HugoSymbol" in mut_hdr else "Gene"
use_c = [c for c in [mod_c, gene_c, "VepImpact"] if c in mut_hdr]
mut_hits = {g: set() for g in DRIVERS}
for chunk in pd.read_csv(mut_fp, usecols=use_c, chunksize=200000, low_memory=False):
    sub = chunk[chunk[mod_c].isin(set(c2_ids)) & chunk[gene_c].isin(DRIVERS)]
    if "VepImpact" in sub.columns:
        sub = sub[sub["VepImpact"].astype(str).str.upper().isin(["HIGH", "MODERATE"])]
    for g, grp in sub.groupby(gene_c):
        mut_hits[g].update(grp[mod_c].dropna().astype(str))
for g in DRIVERS:
    cov2[f"mut_{g}"] = [1.0 if m in mut_hits[g] else 0.0 for m in c2_ids]
cov2["MSI_H"] = (c2["WRN"] <= -0.5).astype(float)
cov2_m1 = cov2[["Prolif", "PanEss"]]
cov2_m2 = cov2[["Prolif", "PanEss", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]

# 3D covariates (WGS 83/83 + 68 MSS / 15 MSI + CMS)
pdo_meta = pd.read_csv(PDO_META_FP)
pdo_meta["Organoid_ID"] = pdo_meta["Organoid_ID"].astype(str).str.strip()
pdo_meta["Sanger_ID"] = pdo_meta["Sanger_ID"].astype(str).str.strip()
m3 = pdo_meta[pdo_meta["Sanger_ID"].isin(c3_ids)].drop_duplicates("Sanger_ID").set_index("Sanger_ID").reindex(c3_ids)
org_to_sanger = m3.reset_index().set_index("Organoid_ID")["Sanger_ID"].to_dict()

with zipfile.ZipFile(NATURE_ZIP_FP, "r") as zf:
    s3_drv = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "genomic_driver_events")
    s3_cms = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "CMS_CRIS_subtypes")
    s3_wgs = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "data_obtained_from_WGS")

cov3 = pd.DataFrame(index=c3_ids)
cov3["Prolif"] = ax3["Prolif_RankZ"]
cov3["PanEss_sBF"] = c3_sbf[pan_genes].mean(axis=1)
cov3["AUC_ROC"] = pd.to_numeric(m3["QC_AUROC_min"], errors="coerce")
cov3["is_minLib"] = m3["Screen_libraries"].astype(str).str.contains("minLib", case=False, na=False).astype(float)
cov3["is_Meta"] = m3["Source_type"].astype(str).str.contains("Meta", case=False, na=False).astype(float)
wgs_tmp = s3_wgs[s3_wgs["model"].astype(str).str.contains("organoid", case=False, na=False)].copy()
wgs_tmp["SID"] = wgs_tmp["sanger_ID"].astype(str).str.strip()
ms_ser = wgs_tmp.drop_duplicates("SID").set_index("SID").reindex(c3_ids)["msStatus"].astype(str).str.strip()
cov3["MSI_H"] = ms_ser.str.contains("MSI|High|Instab", case=False, na=False).astype(float)
d_tmp = s3_drv.copy()
d_tmp["SID"] = d_tmp["sanger_ID"].astype(str).str.strip()
for g in DRIVERS:
    hits = set(d_tmp.loc[d_tmp["gene"].astype(str).str.strip() == g, "SID"])
    cov3[f"mut_{g}"] = [1.0 if s in hits else 0.0 for s in c3_ids]
cms_tmp = s3_cms.copy()
cms_tmp["SID"] = cms_tmp["sample_ID"].astype(str).str.strip().map(lambda x: org_to_sanger.get(x, x))
cms_ser = cms_tmp.drop_duplicates("SID").set_index("SID").reindex(c3_ids)["CMS_prediction"].astype(str).str.strip()
for cl in ["CMS1", "CMS2", "CMS3", "CMS4"]:
    cov3[f"is_{cl}"] = (cms_ser == cl).astype(float)

cov3_m1 = cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib"]]
cov3_m2 = cov3[["Prolif", "PanEss_sBF", "AUC_ROC", "is_minLib", "is_Meta", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]
cov3_m3_83 = cov3_m2.join(cov3[["is_CMS1", "is_CMS2", "is_CMS3", "is_CMS4"]])
m_cms51 = cms_ser.isin(["CMS1", "CMS2", "CMS3", "CMS4"])
cov3_m3_51 = cov3_m2.loc[m_cms51].join(cov3.loc[m_cms51, ["is_CMS1", "is_CMS3", "is_CMS4"]])

# ==============================================================================
# 2. TABLE S1: FROZEN SIGNATURES, SCRNA PURITY, 18 ANCHOR TESTS & VISIUM SUMMARY
# ==============================================================================
print("[2/7] Building Table S1 (Signatures, Anchor Genes & Spatial Validation) ...")
gmt_v1 = read_gmt(OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1.gmt")
gmt_dj = read_gmt(OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt")
INV_T2 = gmt_dj["InvFront_Tier2_Disjoint"]
purity_df = pd.read_csv(OUT_DIR / "step2a_scrna_purity_audit.csv").set_index("gene")

sig_rows = []
CANONICAL_SETS = [
    ("Canonical_Final_Model_Gene_Set", "Axis1c_InvFront_Final_36g", INV_T2),
    ("Canonical_Final_Model_Gene_Set", "Axis1c_PureStem_Final_11g", STEM),
    ("Canonical_Final_Model_Gene_Set", "Prolif_Final_6g", ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]),
]
for role_lbl, sname, glist in CANONICAL_SETS:
    for g in glist:
        row = {"Role_Status": role_lbl, "Signature_File": "Canonical_Axis1c_Model", "Signature_Name": sname, "Gene": g}
        if g in purity_df.index:
            pr = purity_df.loc[g]
            row.update({
                "scRNA_pct_Epi": round(float(pr["pct_Epi_All"]), 4) if pd.notna(pr["pct_Epi_All"]) else np.nan,
                "scRNA_cp10k_Epi": round(float(pr["cp10k_Epi_All"]), 4) if pd.notna(pr["cp10k_Epi_All"]) else np.nan,
                "scRNA_cp10k_CAF": round(float(pr["cp10k_CAF"]), 4) if pd.notna(pr["cp10k_CAF"]) else np.nan,
                "scRNA_log2FC_Epi_vs_maxTME": round(float(pr["log2FC_Epi_vs_maxTME"]), 4) if pd.notna(pr["log2FC_Epi_vs_maxTME"]) else np.nan,
            })
        sig_rows.append(row)
for src_lbl, gdict in [("Archival_Candidate_Set", gmt_v1), ("Archival_Candidate_Set_Disjoint", gmt_dj)]:
    for sname, glist in gdict.items():
        for g in glist:
            row = {"Role_Status": "Archival_Sensitivity_Candidate", "Signature_File": src_lbl, "Signature_Name": sname, "Gene": g}
            if g in purity_df.index:
                pr = purity_df.loc[g]
                row.update({
                    "scRNA_pct_Epi": round(float(pr["pct_Epi_All"]), 4) if pd.notna(pr["pct_Epi_All"]) else np.nan,
                    "scRNA_cp10k_Epi": round(float(pr["cp10k_Epi_All"]), 4) if pd.notna(pr["cp10k_Epi_All"]) else np.nan,
                    "scRNA_cp10k_CAF": round(float(pr["cp10k_CAF"]), 4) if pd.notna(pr["cp10k_CAF"]) else np.nan,
                    "scRNA_log2FC_Epi_vs_maxTME": round(float(pr["log2FC_Epi_vs_maxTME"]), 4) if pd.notna(pr["log2FC_Epi_vs_maxTME"]) else np.nan,
                })
            sig_rows.append(row)
s1a_df = pd.DataFrame(sig_rows)

# Load 2D full expression (for both S1 anchor genes and S4/S5 CCLE/YM155)
expr2_fp = next(
    (p for p in DEPMAP_DIR.glob("OmicsExpression*.csv") if "ProteinCoding" in p.name or "TPM" in p.name),
    next(DEPMAP_DIR.glob("OmicsExpression*.csv"))
)
e2_hdr = pd.read_csv(expr2_fp, nrows=0).columns.tolist()
e2_id = "ModelID" if "ModelID" in e2_hdr else e2_hdr[0]
need_e2_genes = set(ANCHORS) | set(INV_T2) | set(STEM) | set(MED_ALL) | set(TSNARE) | set(PROLIF_GENES) | {
    "TEAD1", "SLC35F2", "BIRC5", "ABCB1", "WASHC4", "CCDC22", "SNX17", "LDLR", "COL1A1"
}
keep_e2 = [c for c in e2_hdr if c in {e2_id, "IsDefaultEntryForModel"} or c.split(" (")[0].strip() in need_e2_genes]
e2_raw = pd.read_csv(expr2_fp, usecols=keep_e2, low_memory=False)
if "IsDefaultEntryForModel" in e2_raw.columns:
    e2_raw = e2_raw[e2_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
e2_raw = e2_raw.drop_duplicates(e2_id).set_index(e2_id)
if "IsDefaultEntryForModel" in e2_raw.columns:
    e2_raw = e2_raw.drop(columns=["IsDefaultEntryForModel"])
e2_raw.columns = [c.split(" (")[0].strip() for c in e2_raw.columns]
e2_raw = e2_raw.loc[:, ~e2_raw.columns.duplicated()].apply(pd.to_numeric, errors="coerce")

# Load 3D RNA expression (cached pickle or Nature zip)
pdo_pkl = OUT_DIR / "cache_pdo3d_log2tpm.pkl"
if pdo_pkl.exists():
    e3_raw = pd.read_pickle(pdo_pkl)
    if len(set(c3_ids) & set(e3_raw.columns)) > len(set(c3_ids) & set(e3_raw.index)):
        e3_raw = e3_raw.T
    e3_raw = e3_raw.reindex(c3_ids)
else:
    e3_raw = pd.DataFrame(index=c3_ids)

# Compute 18 Anchor gene associations (9 genes x 2 platforms)
anc_rows = []
for g in ANCHORS:
    n2, r2, p2 = sp_pair(x2_v, e2_raw.reindex(c2_ids)[g]) if g in e2_raw.columns else (0, np.nan, np.nan)
    n3, r3, p3 = sp_pair(x3_v, e3_raw[g]) if g in e3_raw.columns else (0, np.nan, np.nan)
    anc_rows.append({"Anchor_Gene": g, "Platform": "2D DepMap", "n": n2, "Spearman_rho": round(r2, 4), "P_value": p2})
    anc_rows.append({"Anchor_Gene": g, "Platform": "3D Sanger PDO", "n": n3, "Spearman_rho": round(r3, 4), "P_value": p3})
s1b_df = pd.DataFrame(anc_rows)
s1b_df["BH_FDR_q_18tests"] = bh_fdr(s1b_df["P_value"].to_numpy())
_mem_map = {g: ("Axis1c InvFront member (36-gene)" if g in set(INV_T2) else ("Axis1c PureStem member (11-gene)" if g in set(STEM) else ("Proliferation control" if g == "MKI67" else "External invasive marker"))) for g in ANCHORS}
s1b_df.insert(1, "Axis1c_Member_Status", s1b_df["Anchor_Gene"].map(_mem_map))
_lgr2 = s1b_df.loc[(s1b_df["Anchor_Gene"] == "LGR5") & (s1b_df["Platform"] == "2D DepMap"), "Spearman_rho"].iloc[0]
_lgr3 = s1b_df.loc[(s1b_df["Anchor_Gene"] == "LGR5") & (s1b_df["Platform"] == "3D Sanger PDO"), "Spearman_rho"].iloc[0]
print(f"  [S1B Audit] 18 Anchor tests: max |rho|={s1b_df['Spearman_rho'].abs().max():.3f}, LGR5 2D={_lgr2:+.3f}, 3D={_lgr3:+.3f}")

# Spatial summary (Figure 1B 8-test Visium correlations + C1/C4 regional comparison)
import gzip as _gzip
from scipy.io import mmread as _mmread

s1c1_rows = []
for cname, folder in [("C1 (GSM7058756)", BASE / r"01_raw_geo\GSM7058756"), ("C4 (GSM7058759)", BASE / r"01_raw_geo\GSM7058759")]:
    find1 = lambda pats: next((m[0] for p in pats if (m := list(folder.rglob(p)))), None)
    mtx_fp, bc_fp, ft_fp, pos_fp = find1(["*matrix.mtx.gz"]), find1(["*barcodes.tsv.gz"]), find1(["*features.tsv.gz"]), find1(["*tissue_positions_list.csv*"])
    with _gzip.open(mtx_fp, "rb") as _f:
        _mat = _mmread(_f).tocsr()
    _bcs = pd.read_csv(bc_fp, header=None, sep="\t")[0].astype(str).tolist()
    _genes = pd.read_csv(ft_fp, header=None, sep="\t")[1].astype(str).tolist()
    _op = _gzip.open if str(pos_fp).endswith(".gz") else open
    with _op(pos_fp, "rt", encoding="utf-8", errors="ignore") as _f:
        _has_hdr = "barcode" in _f.readline().lower()
    _pos = pd.read_csv(pos_fp, header=0 if _has_hdr else None)
    _pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"][:_pos.shape[1]]
    _pos = _pos[pd.to_numeric(_pos["in_tissue"], errors="coerce") == 1].set_index("barcode")
    _bc2i = {b: i for i, b in enumerate(_bcs)}
    _vbcs = [b for b in _pos.index if b in _bc2i]
    _smat = _mat[:, [_bc2i[b] for b in _vbcs]].tocsr()
    _lib = np.asarray(_smat.sum(axis=0)).ravel().astype(float)
    _g2r = {}
    for _ig, _g in enumerate(_genes):
        if _g not in _g2r:
            _g2r[_g] = _ig
    _lcp = lambda g: np.log1p(_smat[_g2r[g], :].toarray().ravel().astype(float) / np.maximum(_lib, 1.0) * 10000.0) if g in _g2r else np.zeros(len(_vbcs))
    def _sc_sp(gl):
        pr = [g for g in gl if g in _g2r]
        a = np.vstack([_lcp(g) for g in pr])
        sd = np.where(a.std(axis=1, keepdims=True) > 0, a.std(axis=1, keepdims=True), 1.0)
        return ((a - a.mean(axis=1, keepdims=True)) / sd).mean(axis=0)
    _sp = pd.DataFrame({
        "Axis1c": _sc_sp(INV_T2) - _sc_sp(STEM),
        "EPCAM": _lcp("EPCAM"), "MUC2": _lcp("MUC2"),
        "LAMC2": _lcp("LAMC2"), "COL1A1": _lcp("COL1A1"), "DES": _lcp("DES"), "LGR5": _lcp("LGR5"),
    }, index=_vbcs)
    _tum = _sp[(_sp["EPCAM"] >= _sp["EPCAM"].median()) & (_sp["MUC2"] < _sp["MUC2"].quantile(0.75))]
    for mk in ["LAMC2", "COL1A1", "DES", "LGR5"]:
        _n, _r, _p = sp_pair(_tum["Axis1c"], _tum[mk])
        s1c1_rows.append({"Case_ID": cname, "Marker": mk, "n_Tumor_Spots": _n, "Spearman_rho": round(_r, 4), "Nominal_P": _p})
s1c1_df = pd.DataFrame(s1c1_rows)
s1c1_df["BH_FDR_q_8tests"] = bh_fdr(s1c1_df["Nominal_P"].to_numpy())

s1c_df = pd.DataFrame([
    {
        "Case_ID": "C1 (GSM7058756)", "Total_Tumor_Spots_PanelB": 811,
        "Interface_Type": "Stromal Interface", "Tumor_Core_Spots": 406, "Interface_Spots": 203, "Transitional_Unassigned_Spots": 202,
        "Raw_Delta_Interface_minus_Core": 0.172,
        "BlockBoot_500um_95CI": "[+0.100, +0.231] (n=69 tiles, 100% > 0)",
        "NoEPCAM_Raw_Delta": 0.167,
        "NoEPCAM_Adj_EPCAM_UMI_Delta": 0.162,
        "Spot_Level_MW_P_Supplemental": 1.21e-11,
        "BlockBoot_Grid_and_B": "500 um x 500 um non-overlapping spatial tiles (calibrated to 100 um spot pitch); B = 1,000 tile resamples with replacement",
        "Adjusted_Delta_Method": "is_Front coefficient from OLS Axis1c_NoEPCAM ~ is_Front + EPCAM + log10(UMI) (EPCAM excluded from score to avoid part-whole adjustment)",
    },
    {
        "Case_ID": "C4 (GSM7058759)", "Total_Tumor_Spots_PanelB": 1404,
        "Interface_Type": "Invasive Interface", "Tumor_Core_Spots": 426, "Interface_Spots": 597, "Transitional_Unassigned_Spots": 381,
        "Raw_Delta_Interface_minus_Core": 0.269,
        "BlockBoot_500um_95CI": "[+0.192, +0.332] (n=149 tiles, 100% > 0)",
        "NoEPCAM_Raw_Delta": 0.291,
        "NoEPCAM_Adj_EPCAM_UMI_Delta": 0.256,
        "Spot_Level_MW_P_Supplemental": 3.16e-29,
        "BlockBoot_Grid_and_B": "500 um x 500 um non-overlapping spatial tiles (calibrated to 100 um spot pitch); B = 1,000 tile resamples with replacement",
        "Adjusted_Delta_Method": "is_Front coefficient from OLS Axis1c_NoEPCAM ~ is_Front + EPCAM + log10(UMI) (EPCAM excluded from score to avoid part-whole adjustment)",
    },
])

# ==============================================================================
# 3. TABLE S2: CORUM 5.3 FULL 747 SCREEN & 26 EXPLORATORY SUBUNIT ANALYSES
# ==============================================================================
print("[3/7] Building Table S2 (747 CORUM Complexes & 26 Subunit Tests) ...")
s2a_df = pd.read_csv(OUT_DIR / "step8b_stage1_5_corum_final_audit.csv").sort_values(["q_BH_FZ", "p_FZ"])

sub_rows = []
for c_lbl, glist in [("CRSP-Mediator 2 (ID 910)", MED_ALL), ("SNARE (SNAP23-STX4-VAMP2, ID 731)", SNARE_731)]:
    for g in glist:
        f2 = float((c2[g] <= -0.5).mean())
        f3 = float((c3_bin[g] == 1).mean())
        is_pan = (f2 >= 0.90) or (f3 >= 0.90)
        n2, r2, p2 = partial_sp_raw(c2[g], x2_v, cov2_m1)
        n3, r3, p3 = partial_sp_raw(c3_sbf[g], x3_v, cov3_m1)
        for plat, n_, r_, p_ in [("2D DepMap (M1)", n2, r2, p2), ("3D Sanger PDO (M1)", n3, r3, p3)]:
            sub_rows.append({
                "Complex": c_lbl, "Subunit": g, "Platform": plat, "n": n_,
                "Partial_Spearman_rho_M1": round(r_, 4), "Nominal_P": p_,
                "Frac_2D_Chronos_le_m05": round(f2, 3), "Frac_3D_Binary_Ess": round(f3, 3),
                "Pan_Essential_Status": "Pan-Essential (>=90%)" if is_pan else "Non-Pan-Essential",
            })
s2b_df = pd.DataFrame(sub_rows)
s2b_df["BH_FDR_q_26tests"] = bh_fdr(s2b_df["Nominal_P"].to_numpy())
_m7 = s2b_df.loc[s2b_df["Subunit"] == "MED7", "Pan_Essential_Status"].iloc[0]
_m4 = s2b_df.loc[s2b_df["Subunit"] == "MED4", "Pan_Essential_Status"].iloc[0]
print(f"  [S2B Audit] 26 Subunit tests: MED7={_m7}, MED4={_m4}")

# ==============================================================================
# 4. TABLE S3: CONFOUNDER STRESS-TESTING, BOOTSTRAP, SUBGROUPS & CO-DEPENDENCY
# ==============================================================================
print("[4/7] Building Table S3 (Confounders, n=83 & n=51 CMS, 2,000x Boot, Subgroups, Co-Dep) ...")
sw2_raw = zscore(c2[MED_ALL].mean(axis=1)) - zscore(c2[TSNARE].mean(axis=1))
sw3_raw = zscore(c3_sbf[MED_ALL].mean(axis=1)) - zscore(c3_sbf[TSNARE].mean(axis=1))
swnp2_raw = zscore(c2[MED_NONPAN].mean(axis=1)) - zscore(c2[TSNARE].mean(axis=1))
swnp3_raw = zscore(c3_sbf[MED_NONPAN].mean(axis=1)) - zscore(c3_sbf[TSNARE].mean(axis=1))

mod_specs = [
    ("CRSP-Mediator 2 (All 10)", c2[MED_ALL].mean(axis=1), c3_sbf[MED_ALL].mean(axis=1), MED_ALL),
    ("CRSP-Mediator 2 (6 Non-Pan: MED15/16/18/23/24/7)", c2[MED_NONPAN].mean(axis=1), c3_sbf[MED_NONPAN].mean(axis=1), MED_NONPAN),
    ("TEAD1 (Orthogonal)", c2["TEAD1"], c3_sbf["TEAD1"], ["TEAD1"]),
    ("STX4-SNAP23 (t-SNARE, ID 805)", c2[TSNARE].mean(axis=1), c3_sbf[TSNARE].mean(axis=1), TSNARE),
    ("Switch Index (MED All10 - t-SNARE)", sw2_raw, sw3_raw, MED_ALL + TSNARE),
    ("Switch Index (MED NonPan6 - t-SNARE)", swnp2_raw, swnp3_raw, MED_NONPAN + TSNARE),
]

s3a_rows = []
for mname, y2v, y3v, gl in mod_specs:
    cn_cov = cov2_m2.loc[cnv_ov].copy()
    cn_cov["mean_CNV"] = cnv2.loc[cnv_ov, [g for g in gl if g in cnv2.columns]].mean(axis=1)
    run_list = [
        ("2D M0 (Raw)", y2v, x2_v, None, 0),
        ("2D M1 (+Drift: Prolif, PanEss)", y2v, x2_v, cov2_m1, 0),
        ("2D M2 (+5 Drivers, WRN-MSI)", y2v, x2_v, cov2_m2, 2000),
        ("2D M2+CNV (+Local Gene CNV)", y2v.loc[cnv_ov], x2_v.loc[cnv_ov], cn_cov, 0),
        ("3D M0 (Raw)", y3v, x3_v, None, 0),
        ("3D M1 (+Drift, QC AUROC, Library)", y3v, x3_v, cov3_m1, 0),
        ("3D M2 (+Meta, WGS 5 Drivers, WGS MSI)", y3v, x3_v, cov3_m2, 2000),
        ("3D M3+CMS Primary (n=83; Unclassified Ref)", y3v, x3_v, cov3_m3_83, 2000),
        ("3D M3+CMS Complete-Case Sensitivity (n=51; CMS2 Ref)", y3v.loc[m_cms51], x3_v.loc[m_cms51], cov3_m3_51, 2000),
    ]
    for model_lbl, ys, xs, cv, nb in run_list:
        res = ols_full_boot(ys, xs, cv, n_boot=nb)
        s3a_rows.append({"Module": mname, "Model": model_lbl, **res})
s3a_df = pd.DataFrame(s3a_rows)

# 3D Subgroup Sensitivity (Table S3B)
strata = [
    ("All 3D PDOs", pd.Series(True, index=c3_ids)),
    ("minLib Library", cov3["is_minLib"] == 1),
    ("v1_1 Library", cov3["is_minLib"] == 0),
    ("Primary Tumor", cov3["is_Meta"] == 0),
    ("Metastasis", cov3["is_Meta"] == 1),
    ("MSS Only (WGS msStatus)", cov3["MSI_H"] == 0),
    ("CMS-Classified (CMS1-4)", m_cms51),
]
s3b_rows = []
for sname, msk in strata:
    ids_s = msk[msk].index
    for mname, _, y3v, _ in mod_specs:
        ns, rs, ps = sp_pair(x3_v.loc[ids_s], y3v.loc[ids_s])
        s3b_rows.append({"Subgroup": sname, "Module": mname, "n": ns, "Spearman_rho": round(rs, 4), "Nominal_P": ps})
s3b_df = pd.DataFrame(s3b_rows)

# Residual Co-Dependency Matrix (Table S3C, exact step5a raw-resid Spearman)
def resid_raw_df(df_sc, cov_df):
    cols = [c for c in cov_df.columns if cov_df[c].nunique(dropna=True) > 1]
    res_map = {}
    for k, s in df_sc.items():
        sub = pd.DataFrame({"y": pd.to_numeric(s, errors="coerce")}).join(cov_df[cols].apply(pd.to_numeric, errors="coerce")).dropna()
        Z = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in cols])
        y = sub["y"].to_numpy(float)
        res_map[k] = pd.Series(y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0], index=sub.index).reindex(df_sc.index)
    return pd.DataFrame(res_map, index=df_sc.index)

r2_m = resid_raw_df(pd.DataFrame({"MED_All10": c2[MED_ALL].mean(axis=1), "MED_NonPan6": c2[MED_NONPAN].mean(axis=1), "TEAD1": c2["TEAD1"], "tSNARE_2": c2[TSNARE].mean(axis=1)}, index=c2_ids), cov2_m1)
r3_m = resid_raw_df(pd.DataFrame({"MED_All10": c3_sbf[MED_ALL].mean(axis=1), "MED_NonPan6": c3_sbf[MED_NONPAN].mean(axis=1), "TEAD1": c3_sbf["TEAD1"], "tSNARE_2": c3_sbf[TSNARE].mean(axis=1)}, index=c3_ids), cov3_m1)
s3c_rows = []
cols_od = list(r2_m.columns)
for i in range(len(cols_od)):
    for j in range(i + 1, len(cols_od)):
        a, b = cols_od[i], cols_od[j]
        n2_, r2_, p2_ = sp_pair(r2_m[a], r2_m[b])
        n3_, r3_, p3_ = sp_pair(r3_m[a], r3_m[b])
        s3c_rows.append({
            "Module_A": a, "Module_B": b,
            "2D_n": n2_, "2D_Residual_Spearman_rho": round(r2_, 4), "2D_Nominal_P": p2_,
            "3D_n": n3_, "3D_Residual_Spearman_rho": round(r3_, 4), "3D_Nominal_P": p3_,
        })
s3c_df = pd.DataFrame(s3c_rows)
_sw_m = s3a_df["Module"] == "Switch Index (MED All10 - t-SNARE)"
_b_m2 = s3a_df.loc[_sw_m & s3a_df["Model"].str.startswith("3D M2 "), "beta"].iloc[0]
_b_83 = s3a_df.loc[_sw_m & s3a_df["Model"].str.contains("n=83", regex=False), "beta"].iloc[0]
_b_51 = s3a_df.loc[_sw_m & s3a_df["Model"].str.contains("n=51", regex=False), "beta"].iloc[0]
print(f"  [S3 Audit] Switch 3D M2 b={_b_m2:+.3f}, M3(n=83) b={_b_83:+.3f}, M3(n=51) b={_b_51:+.3f}")

# ==============================================================================
# 5. TABLE S4 & S5: CCLE PROTEOMICS, CPTAC-2, 3-LIB DRUGS & YM155 SENSITIVITY
# ==============================================================================
print("[5/7] Building Table S4 (CCLE & CPTAC-2 Proteomics) and Table S5 (Drugs & YM155) ...")
# Build sc_all & n2m using exact step14 (Figure 4) canonical filter
CRC_AXIS = BASE / r"00_data\cleaned\02_Inputs\CRC\Model_Axis.csv"
PROLIF = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
# INV_T2 = sigs["InvFront_Tier2_Disjoint"]  # already loaded from gmt_dj above
axis_df = pd.read_csv(CRC_AXIS)
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_ids_all = set(axis_df[ach_col].dropna().astype(str).str.strip())

er_s14 = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in er_s14.columns:
    er_s14 = er_s14[er_s14["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e14 = "ModelID" if "ModelID" in er_s14.columns else er_s14.columns[0]
e2_full_mat = er_s14[er_s14[id_e14].isin(crc_ids_all)].set_index(id_e14)
e2_full_mat = e2_full_mat.drop(columns=[c for c in e2_full_mat.columns if not pd.api.types.is_numeric_dtype(e2_full_mat[c]) or c in {"Unnamed: 0","SequencingID","ModelConditionID","IsDefaultEntryForModel","IsDefaultEntryForMC"}], errors="ignore")
e2_full_mat.columns = [c.split(" (")[0].strip() for c in e2_full_mat.columns]
e2_full_mat = e2_full_mat.loc[:, ~e2_full_mat.columns.duplicated()]

rk_e2 = e2_full_mat.loc[:, (e2_full_mat > 0).mean(axis=0) >= 0.20].rank(axis=1, pct=True)
zr_e2 = (rk_e2 - rk_e2.mean(axis=0)) / rk_e2.std(axis=0).replace(0, np.nan)
sc_all = pd.DataFrame({
    "Axis1c": zr_e2[[g for g in INV_T2 if g in zr_e2.columns]].mean(axis=1) - zr_e2[[g for g in STEM if g in zr_e2.columns]].mean(axis=1),
    "Prolif": zr_e2[[g for g in PROLIF if g in zr_e2.columns]].mean(axis=1),
}, index=e2_full_mat.index)

mdf = pd.read_csv(DEPMAP_DIR / "Model.csv", low_memory=False)
n2m = {}
for _, r in mdf[mdf["ModelID"].isin(sc_all.index)].iterrows():
    mid = str(r["ModelID"]).strip(); n2m[norm_id(mid)] = mid
    for c in ["StrippedCellLineName", "CellLineName", "CCLEName", "SangerModelID", "COSMICID"]:
        if c in r and pd.notna(r[c]):
            v = str(r[c]).strip()
            if v.endswith(".0"): v = v[:-2]
            n2m[norm_id(v)] = mid; n2m[norm_id(v.split("_")[0])] = mid

_, r_cal, _ = sp_pair(sc_all.reindex(c2_ids)["Axis1c"], x2_v)
print(f"  [Self-Calibration] sc_all CRC lines={len(sc_all)}, Axis1c Spearman vs step3b(n=58)={r_cal:.5f}")

# CCLE Proteomics (Table S4A)
prot = pd.read_csv(CCLE_PROT_FP, low_memory=False)
g_pcol = next((c for c in ["Gene_Symbol", "gene_symbol", "Gene"] if c in prot.columns), prot.columns[1])
tenpx = [c for c in prot.columns if "_TenPx" in c]
c2m = {c: n2m[norm_id(c.split("_")[0])] for c in tenpx if norm_id(c.split("_")[0]) in n2m}
p_sub = prot[[g_pcol] + list(c2m.keys())].copy()
p_sub[g_pcol] = p_sub[g_pcol].astype(str).str.strip()
p_sub = p_sub[(p_sub[g_pcol] != "") & (p_sub[g_pcol] != "nan")]
p_t = p_sub.groupby(g_pcol)[list(c2m.keys())].mean().T
p_t["MID"] = [c2m[c] for c in p_t.index]
p_mid = p_t.groupby("MID").mean()
cp_ids = sorted(set(p_mid.index) & set(sc_all.index))
x_p = sc_all.loc[cp_ids, "Axis1c"]
p_crc = p_mid.loc[cp_ids]
e2_all = e2_full_mat
pz = (p_crc - p_crc.mean(axis=0)) / p_crc.std(axis=0).replace(0, np.nan)
ez_p = (e2_all.loc[cp_ids] - e2_all.loc[cp_ids].mean(axis=0)) / e2_all.loc[cp_ids].std(axis=0).replace(0, np.nan)
prot_med = pz[MED_ALL].mean(axis=1); rna_med = ez_p[MED_ALL].mean(axis=1)
prot_tsn = pz[TSNARE].mean(axis=1); rna_tsn = ez_p[TSNARE].mean(axis=1)
prot_sw_med = zscore(prot_med) - zscore(prot_tsn)
rna_sw_med = zscore(rna_med) - zscore(rna_tsn)
prot_sw_full = 0.5 * (zscore(prot_med) + zscore(pz["TEAD1"])) - zscore(prot_tsn)
rna_sw_full = 0.5 * (zscore(rna_med) + zscore(ez_p["TEAD1"])) - zscore(rna_tsn)

ccle_items = [
    ("Prot_Switch_Full (MED+TEAD1 - t-SNARE)", prot_sw_full, rna_sw_full, "3 lines lack TEAD1 TMT quantification (n=25 complete)"),
    ("Prot_Switch (MED All10 - t-SNARE)", prot_sw_med, rna_sw_med, "Primary reciprocal protein switch across all 28 CRC lines"),
    ("CRSP-Mediator 2 (All 10 Subunits)", prot_med, rna_med, "Mean z-scored abundance across all 10 Mediator subunits"),
    ("MED18", p_crc["MED18"], e2_all.loc[cp_ids, "MED18"], "Non-pan-essential Mediator subunit"),
    ("MED14", p_crc["MED14"], e2_all.loc[cp_ids, "MED14"], "Core Mediator scaffold subunit"),
    ("TEAD1", p_crc["TEAD1"], e2_all.loc[cp_ids, "TEAD1"], "Orthogonal front-pole TF (n=25 detected in TMT)"),
    ("t-SNARE Core (STX4 + SNAP23)", prot_tsn, rna_tsn, "Mean z-scored t-SNARE abundance"),
    ("STX4", p_crc["STX4"], e2_all.loc[cp_ids, "STX4"], "Core crypt-stem-associated t-SNARE subunit"),
    ("SNAP23", p_crc["SNAP23"], e2_all.loc[cp_ids, "SNAP23"], "Core crypt-stem-associated t-SNARE subunit"),
]
s4a_rows = []
for fname, pvec, rvec, note in ccle_items:
    df_pr = pd.DataFrame({"x": x_p, "p": pvec, "r": rvec}).dropna()
    n_pr = len(df_pr)
    _, rp, pp = sp_pair(df_pr["x"], df_pr["p"])
    _, rr, pr = sp_pair(df_pr["x"], df_pr["r"])
    _, rpr, _ = sp_pair(df_pr["p"], df_pr["r"])
    wp = williams_test(rp, rr, rpr, n_pr)
    _, part_r, part_p = partial_sp_raw(df_pr["p"], df_pr["x"], df_pr[["r"]])
    s4a_rows.append({
        "Feature": fname, "n": n_pr,
        "Protein_Spearman_rho": round(rp, 4), "Protein_P": pp,
        "mRNA_Spearman_rho": round(rr, 4), "mRNA_P": pr,
        "Delta_rho_Prot_minus_mRNA": round(rp - rr, 4),
        "Williams_Test_P": wp,
        "Prot_given_mRNA_Partial_rho": round(part_r, 4), "Prot_given_mRNA_P": part_p,
        "Note": note,
    })
s4a_df = pd.DataFrame(s4a_rows)
print(f"  [S4A Audit] CCLE n={len(cp_ids)}, Switch_Full n={s4a_df.iloc[0]['n']} rho={s4a_df.iloc[0]['Protein_Spearman_rho']:+.3f}, Switch_MED rho={s4a_df.iloc[1]['Protein_Spearman_rho']:+.3f} (Williams p={s4a_df.iloc[1]['Williams_Test_P']:.4f})")

# CPTAC-2 Proteomics (Table S4B) & MSS-only sensitivity (Table S4C)
s4b_df = pd.read_csv(OUT_DIR / "step9a_cptac2_verification.csv")
s4b_df["Feature"] = s4b_df["Feature"].replace({
    "Prot_MED_8 (8/10 MED)": "CRSP-Mediator 2 (8/10 Detected Subunits)",
    "Prot_Switch (MED8 - tSNARE)": "Switch Index (MED [8/10] - t-SNARE)",
})

# Compute CPTAC-2 MSS-only (n=73) Spearman stats cleanly
CPTAC_DIR = BASE / "05_phase0_mining" / "inputs" / "CPTAC2_COAD"
_cp_prot = pd.read_csv(next(CPTAC_DIR.rglob("data_protein_quantification.txt")), sep="\t", low_memory=False)
_pg_col = "Hugo_Symbol" if "Hugo_Symbol" in _cp_prot.columns else _cp_prot.columns[0]
_ps_cols = [c for c in _cp_prot.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id", "Composite.Element.REF"}]
_cp_prot["_s"] = _cp_prot[_pg_col].astype(str).str.split("|").str[0].str.strip()
_p_mat = _cp_prot.set_index("_s")[_ps_cols].apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()
_cp_mrna = pd.read_csv(next(CPTAC_DIR.rglob("data_mrna_seq_v2_rsem.txt")), sep="\t", low_memory=False)
_mg_col = "Hugo_Symbol" if "Hugo_Symbol" in _cp_mrna.columns else _cp_mrna.columns[0]
_ms_cols = [c for c in _cp_mrna.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id"}]
_m_mat = _cp_mrna.set_index(_mg_col)[_ms_cols].apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()
_f_m = _m_mat[(_m_mat > 0).mean(axis=1) >= 0.20]
_rk_m = _f_m.rank(axis=0, pct=True)
_zr_m = (_rk_m - _rk_m.mean(axis=1).to_numpy()[:, None]) / _rk_m.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
_ax_c2 = pd.Series(_zr_m.loc[[g for g in INV_T2 if g in _zr_m.index]].mean(axis=0) - _zr_m.loc[[g for g in STEM if g in _zr_m.index]].mean(axis=0), index=_zr_m.columns)
_ov_c2 = sorted(set(_p_mat.columns) & set(_ax_c2.index))
_cs_c2 = pd.read_csv(next(CPTAC_DIR.rglob("data_clinical_sample.txt")), sep="\t", comment="#", low_memory=False).drop_duplicates("SAMPLE_ID").set_index("SAMPLE_ID")
_msi_s = _cs_c2.reindex(_ov_c2)["MSI_STATUS"].astype(str).str.upper()
_is_msi_c2 = _msi_s.map(lambda s: 1.0 if "MSI-H" in s else (0.0 if ("MSS" in s or "MSI-L" in s) else np.nan))
_mss_c2_ids = _is_msi_c2[_is_msi_c2 == 0].index.tolist()
_p_sub_c2 = _p_mat[_ov_c2]
_pz_c2 = (_p_sub_c2 - _p_sub_c2.mean(axis=1).to_numpy()[:, None]) / _p_sub_c2.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
_med8_genes = [g for g in ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4"] if g in _pz_c2.index]
_prot_med8 = _pz_c2.loc[_med8_genes].mean(axis=0, skipna=True)
_prot_tsn2 = _pz_c2.loc[TSNARE].mean(axis=0, skipna=True)
_prot_sw = zscore(_prot_med8) - zscore(_prot_tsn2)
_ax_c2_noep = pd.Series(_zr_m.loc[[g for g in INV_T2 if g in _zr_m.index]].mean(axis=0) - _zr_m.loc[[g for g in STEM if g != "EPCAM" and g in _zr_m.index]].mean(axis=0), index=_zr_m.columns)
_cp_c2 = pd.read_csv(next(CPTAC_DIR.rglob("data_clinical_patient.txt")), sep="\t", comment="#", low_memory=False).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
_cov_c2 = pd.DataFrame({
    "rna_EPCAM": _m_mat.loc["EPCAM", _ov_c2],
    "rna_COL1A1": _m_mat.loc["COL1A1", _ov_c2],
    "is_MSI": _is_msi_c2,
    "Stage_High": _cp_c2.reindex(_ov_c2)["STAGE"].astype(str).str.upper().map(lambda s: 1.0 if ("III" in s or "IV" in s) else (0.0 if ("I" in s or "II" in s) else np.nan)),
}, index=_ov_c2)
_noep_map = {}
for flbl, pvec in [
    ("CRSP-Mediator 2 (8/10 Detected Subunits)", _prot_med8),
    ("Prot_tSNARE_2 (STX4+SNAP23)", _prot_tsn2),
    ("Switch Index (MED [8/10] - t-SNARE)", _prot_sw),
    ("Prot_STX4", _p_sub_c2.loc["STX4"]),
    ("Prot_SNAP23", _p_sub_c2.loc["SNAP23"]),
    ("Prot_MED14", _p_sub_c2.loc["MED14"]),
    ("Prot_MED16", _p_sub_c2.loc["MED16"]),
    ("Prot_MED18", _p_sub_c2.loc["MED18"]),
    ("Prot_MED23", _p_sub_c2.loc["MED23"]),
]:
    _n_ne, _r_ne, _p_ne = partial_sp_raw(pvec.loc[_ov_c2], _ax_c2_noep.loc[_ov_c2], _cov_c2)
    _noep_map[flbl] = (round(_r_ne, 4), _p_ne)
s4b_df["Part_rho_NoEPCAM_ClinStroma"] = s4b_df["Feature"].map(lambda f: _noep_map[f][0] if f in _noep_map else np.nan)
s4b_df["Part_p_NoEPCAM_ClinStroma"] = s4b_df["Feature"].map(lambda f: _noep_map[f][1] if f in _noep_map else np.nan)
s4b_df = s4b_df.drop(columns=["Part_rho_ctrl_ClinStroma", "Part_p_ctrl_ClinStroma"], errors="ignore")

s4c_rows = []
for flbl, pvec in [
    ("CRSP-Mediator 2 (8/10 Detected Subunits)", _prot_med8),
    ("t-SNARE Core (STX4 + SNAP23)", _prot_tsn2),
    ("Switch Index (MED [8/10] - t-SNARE)", _prot_sw),
    ("STX4", _p_sub_c2.loc["STX4"]),
]:
    _nm, _rm, _pm = sp_pair(_ax_c2.loc[_mss_c2_ids], pvec.loc[_mss_c2_ids])
    s4c_rows.append({"Stratum": "CPTAC-2 MSS-Only", "Feature": flbl, "n": _nm, "Spearman_rho": round(_rm, 4), "Two_Sided_P": _pm, "Method": "Two-sided Spearman rank correlation"})
s4c_df = pd.DataFrame(s4c_rows)

# Drug Triangulation (Table S5A) & Exact 12-Bar YM155 Table (Table S5B)
s5a_df = pd.read_csv(OUT_DIR / "step5d_3lib_drug_triangulation.csv").sort_values(["p_meta_3lib", "n_cohorts"], ascending=[True, False])

wb_o = openpyxl.load_workbook(OSLO_FP, read_only=True, data_only=True)
ws1 = wb_o["S1"]; it1 = ws1.iter_rows(values_only=True); next(it1); next(it1)
r2_hdr = [str(x).strip() if x else f"col_{i}" for i, x in enumerate(next(it1))]
s1_df = pd.DataFrame([r for r in it1 if r and r[0]], columns=r2_hdr)
s1_df["MID"] = s1_df.iloc[:, 0].map(lambda x: n2m.get(norm_id(x)))
s1_m = s1_df.dropna(subset=["MID"]).drop_duplicates("MID").set_index("MID")

ws7 = wb_o["S7"]; it7 = ws7.iter_rows(values_only=True); next(it7)
hdr7 = [str(x).strip() if x else "" for x in next(it7)]
odf = pd.DataFrame([r for r in it7 if r and r[0]], columns=hdr7); wb_o.close()
odf["MID"] = odf[hdr7[0]].map(lambda x: n2m.get(norm_id(x)))
ym_c = next(c for c in hdr7 if "sepantronium" in c.lower())
odf[ym_c] = pd.to_numeric(odf[ym_c], errors="coerce")
oym = odf.dropna(subset=["MID", ym_c]).groupby("MID")[ym_c].mean()
oym = oym[oym.index.isin(sc_all.index)]

wb_g = openpyxl.load_workbook(GDSC2_FP, read_only=True, data_only=True)
ws_g = wb_g.active; ws_g.reset_dimensions(); it_g = ws_g.iter_rows(values_only=True)
gh = [str(x).replace("\ufeff", "").strip().upper() if x else "" for x in next(it_g)]
icl, ism, idn, iic = gh.index("CELL_LINE_NAME"), gh.index("SANGER_MODEL_ID"), gh.index("DRUG_NAME"), gh.index("LN_IC50")
g_rows = []
for r in it_g:
    if r and r[idn] and "SEPANT" in str(r[idn]).upper():
        mid = n2m.get(norm_id(r[ism])) if r[ism] else None
        if not mid and r[icl]: mid = n2m.get(norm_id(r[icl]))
        if mid in sc_all.index: g_rows.append((mid, -float(r[iic])))
wb_g.close()
gym = pd.DataFrame(g_rows, columns=["MID", "Sens"]).groupby("MID")["Sens"].mean()

c2_all_mat = c2_raw[c2_raw[id_c].isin(sc_all.index)].set_index(id_c)
c2_all_mat.columns = [c.split(" (")[0].strip() for c in c2_all_mat.columns]
ym_cov = pd.DataFrame({"Prolif": sc_all["Prolif"]}, index=sc_all.index)
for g in ["SLC35F2", "BIRC5", "ABCB1", "WASHC4", "CCDC22", "SNX17", "LDLR"]:
    ym_cov[g] = e2_all[g]
ym_cov["MSI_H"] = (c2_all_mat.reindex(sc_all.index)["WRN"] <= -0.5).astype(float)
o_msi = s1_m["MSI status"].astype(str).str.upper().fillna("").map(lambda s: 1.0 if "MSI" in s else (0.0 if "MSS" in s else np.nan))
ym_cov["MSI_H"] = o_msi.reindex(sc_all.index).combine_first(ym_cov["MSI_H"])
cms_s = s1_m["Nearest CMS"].astype(str).str.upper().str.strip()
ym_cov["is_CMS1"] = cms_s.map(lambda s: 1.0 if "CMS1" in s else (0.0 if "CMS" in s else np.nan)).reindex(sc_all.index)

ym_tests = [
    ("Unadjusted (Raw Spearman)", "raw", [], "None"),
    ("+ MSI & CMS1", "part", ["MSI_H", "is_CMS1"], "MSI_H, is_CMS1"),
    ("+ Zhan2021 (4 resistance modifiers)", "part", ["SLC35F2", "WASHC4", "CCDC22", "SNX17"], "SLC35F2, WASHC4, CCDC22, SNX17"),
    ("+ ALL 8 Covs (Transp+Zhan)", "part", ["MSI_H", "Prolif", "SLC35F2", "BIRC5", "ABCB1", "WASHC4", "CCDC22", "SNX17"], "MSI_H, Prolif, SLC35F2, BIRC5, ABCB1, WASHC4, CCDC22, SNX17"),
    ("MSS-Only Subgroup", "sub_mss", [], "Restricted to MSS cell lines (MSI_H == 0)"),
    ("Non-CMS1 Subgroup", "sub_nc1", [], "Restricted to Non-CMS1 cell lines (is_CMS1 == 0)"),
]
mss_idx = ym_cov.index[ym_cov["MSI_H"] == 0]
nc1_idx = ym_cov.index[ym_cov["is_CMS1"] == 0]
s5b_rows = []
for tlbl, mode, cols, cdesc in ym_tests:
    for clbl, yser in [("Oslo CRC 620 (drug sensitivity score)", oym), ("GDSC2 (-LN_IC50)", gym)]:
        if mode == "raw":
            ni, ri, pi = sp_pair(yser, sc_all.reindex(yser.index)["Axis1c"])
        elif mode == "part":
            ni, ri, pi = partial_sp_raw(yser, sc_all["Axis1c"], ym_cov[cols])
        elif mode == "sub_mss":
            ii = yser.index.intersection(mss_idx)
            ni, ri, pi = sp_pair(yser.loc[ii], sc_all.loc[ii, "Axis1c"])
        else:
            ii = yser.index.intersection(nc1_idx)
            ni, ri, pi = sp_pair(yser.loc[ii], sc_all.loc[ii, "Axis1c"])
        s5b_rows.append({
            "Cohort_Assay": clbl, "Specification": tlbl, "Covariates_or_Filter": cdesc,
            "Exact_n": ni, "Spearman_or_Partial_rho": round(ri, 4), "Two_Sided_P": pi,
        })
s5b_df = pd.DataFrame(s5b_rows)
print("  [S5B Audit] YM155 12-bar exact n & rho:")
for _, r in s5b_df.iterrows():
    print(f"    {r['Cohort_Assay']:18s} | {r['Specification']:28s} | n={r['Exact_n']:2d}, rho={r['Spearman_or_Partial_rho']:+.3f}, p={r['Two_Sided_P']:.4f}")

# ==============================================================================
# 6. TABLE S6: TCGA-COADREAD CLINICAL PROGRESSION, SUBTYPES, HYPOXIA & SURVIVAL
# ==============================================================================
print("[6/7] Building Table S6 (TCGA-COADREAD Clinical, Subtypes, Hypoxia & Survival) ...")
tcga = pd.read_csv(OUT_DIR / "step6_tcga_coadread_scores_clinical.csv")
mantis = pd.to_numeric(tcga.get("MSI_SCORE_MANTIS"), errors="coerce")
is_msi_t = tcga["SUBTYPE"].astype(str).str.contains("MSI", case=False, na=False) | (mantis >= 0.4)
tcga["is_MSI"] = is_msi_t.astype(float)
mss_t = tcga[~is_msi_t].dropna(subset=["Stage_num"]).copy()

# S6A: Stage Progression
s6a_rows = []
for st, lbl in [(1.0, "Stage I"), (2.0, "Stage II"), (3.0, "Stage III"), (4.0, "Stage IV")]:
    v = mss_t.loc[mss_t["Stage_num"] == st, "Axis1c"]
    s6a_rows.append({
        "Analysis": "MSS Stage Distribution", "Group_or_Test": lbl, "n": len(v),
        "Mean_Axis1c": round(float(v.mean()), 4),
        "Median_Axis1c": round(float(v.median()), 4), "IQR_Axis1c": f"[{v.quantile(0.25):+.3f}, {v.quantile(0.75):+.3f}]",
        "Stat_Value": np.nan, "Two_Sided_P": np.nan,
    })
v_lo = mss_t.loc[mss_t["Stage_num"].isin([1.0, 2.0]), "Axis1c"]
v_hi = mss_t.loc[mss_t["Stage_num"].isin([3.0, 4.0]), "Axis1c"]
mw_all = stats.mannwhitneyu(v_hi, v_lo, alternative="two-sided")
mss_no_out = mss_t[mss_t["PATIENT_ID"] != "TCGA-AA-3695"]
mw_no = stats.mannwhitneyu(mss_no_out.loc[mss_no_out["Stage_num"].isin([3.0, 4.0]), "Axis1c"],
                           mss_no_out.loc[mss_no_out["Stage_num"].isin([1.0, 2.0]), "Axis1c"], alternative="two-sided")
n_ord, r_ord, p_ord = sp_pair(mss_t["Stage_num"], mss_t["Axis1c"])
s6a_rows.extend([
    {"Analysis": "MSS Stage Comparison", "Group_or_Test": "Stage I/II (Combined)", "n": len(v_lo),
     "Mean_Axis1c": round(float(v_lo.mean()), 4), "Median_Axis1c": round(float(v_lo.median()), 4),
     "IQR_Axis1c": f"[{v_lo.quantile(0.25):+.3f}, {v_lo.quantile(0.75):+.3f}]", "Stat_Value": np.nan, "Two_Sided_P": np.nan},
    {"Analysis": "MSS Stage Comparison", "Group_or_Test": "Stage III/IV (Combined)", "n": len(v_hi),
     "Mean_Axis1c": round(float(v_hi.mean()), 4), "Median_Axis1c": round(float(v_hi.median()), 4),
     "IQR_Axis1c": f"[{v_hi.quantile(0.25):+.3f}, {v_hi.quantile(0.75):+.3f}]", "Stat_Value": np.nan, "Two_Sided_P": np.nan},
    {"Analysis": "MSS Stage Comparison", "Group_or_Test": "Stage III/IV vs I/II (All Staged)", "n": len(mss_t),
     "Mean_Axis1c": round(float(v_hi.mean() - v_lo.mean()), 4),
     "Median_Axis1c": round(float(v_hi.median() - v_lo.median()), 4), "IQR_Axis1c": f"Med Hi={v_hi.median():+.3f} vs Lo={v_lo.median():+.3f}; Mean Hi={v_hi.mean():+.3f} vs Lo={v_lo.mean():+.3f}",
     "Stat_Value": round(float(mw_all.statistic), 1), "Two_Sided_P": float(mw_all.pvalue)},
    {"Analysis": "MSS Sensitivity", "Group_or_Test": "Stage III/IV vs I/II (Excl. TCGA-AA-3695 +7.49 outlier)", "n": len(mss_no_out),
     "Mean_Axis1c": np.nan, "Median_Axis1c": np.nan, "IQR_Axis1c": "Sensitivity check", "Stat_Value": round(float(mw_no.statistic), 1), "Two_Sided_P": float(mw_no.pvalue)},
    {"Analysis": "MSS Ordinal Trend", "Group_or_Test": "Spearman Trend (Stage I -> IV)", "n": n_ord,
     "Mean_Axis1c": np.nan, "Median_Axis1c": np.nan, "IQR_Axis1c": "Ordinal correlation", "Stat_Value": round(r_ord, 4), "Two_Sided_P": p_ord},
])
s6a_df = pd.DataFrame(s6a_rows)

# S6B: Molecular Subtypes & Hypoxia
s6b_rows = []
for sub_name in ["COAD_MSI", "READ_CIN", "COAD_POLE", "COAD_CIN", "COAD_GS", "READ_GS", "READ_POLE", "READ_MSI"]:
    v = tcga.loc[tcga["SUBTYPE"] == sub_name, "Axis1c"]
    if len(v) > 0:
        s6b_rows.append({
            "Category": "TCGA Molecular Subtype", "Group_or_Metric": sub_name,
            "Included_in_Fig5B": "Yes (n>=5)" if len(v) >= 5 else "Excluded from plot (n<5)",
            "n": len(v), "Median_or_rho": round(float(v.median()), 4),
            "IQR_or_Note": f"[{v.quantile(0.25):+.3f}, {v.quantile(0.75):+.3f}]" + (" (small n; interpret cautiously)" if len(v) < 10 else ""),
            "Two_Sided_P": np.nan,
        })
sub6 = tcga[tcga["SUBTYPE"].isin(["COAD_MSI", "READ_CIN", "COAD_POLE", "COAD_CIN", "COAD_GS", "READ_GS"])]
sub8 = tcga[tcga["SUBTYPE"].notna()]
kw6 = stats.kruskal(*[g["Axis1c"] for _, g in sub6.groupby("SUBTYPE")])
kw8 = stats.kruskal(*[g["Axis1c"] for _, g in sub8.groupby("SUBTYPE")])
s6b_rows.append({"Category": "Subtype Omnibus Test", "Group_or_Metric": "Kruskal-Wallis (6 Plotted Subtypes)", "Included_in_Fig5B": "Yes", "n": len(sub6), "Median_or_rho": round(float(kw6.statistic), 3), "IQR_or_Note": "H statistic (133 missing + 7 small-n excluded)", "Two_Sided_P": float(kw6.pvalue)})
s6b_rows.append({"Category": "Subtype Omnibus Test", "Group_or_Metric": "Kruskal-Wallis (All 8 Non-Null Subtypes)", "Included_in_Fig5B": "Sensitivity", "n": len(sub8), "Median_or_rho": round(float(kw8.statistic), 3), "IQR_or_Note": "H statistic (133 missing excluded)", "Two_Sided_P": float(kw8.pvalue)})

# Locate Buffa & Winter hypoxia scores dynamically in TCGA clinical files
hyp_found = False
for search_dir in [BASE / "05_phase0_mining" / "inputs" / "TCGA_COADREAD", TCGA_RAW_DIR]:
    if not search_dir.exists() or hyp_found:
        continue
    for fp_c in search_dir.rglob("*clinical*.txt"):
        try:
            hdr_c = pd.read_csv(fp_c, sep="\t", comment="#", nrows=0).columns.tolist()
            b_col = next((c for c in hdr_c if "BUFFA" in c.upper()), None)
            w_col = next((c for c in hdr_c if "WINTER" in c.upper()), None)
            if b_col and w_col:
                id_k = "PATIENT_ID" if "PATIENT_ID" in hdr_c else ("SAMPLE_ID" if "SAMPLE_ID" in hdr_c else hdr_c[0])
                hc = pd.read_csv(fp_c, sep="\t", comment="#", usecols=[id_k, b_col, w_col], low_memory=False).drop_duplicates(id_k)
                mkey = "PATIENT_ID" if id_k == "PATIENT_ID" else "SAMPLE_ID"
                mg = tcga[[mkey, "Axis1c"]].merge(hc, left_on=mkey, right_on=id_k, how="inner")
                for hlbl, hcol in [("Buffa Hypoxia Score", b_col), ("Winter Hypoxia Score", w_col)]:
                    nh, rh, ph = sp_pair(mg["Axis1c"], mg[hcol])
                    s6b_rows.append({"Category": "Tumor Hypoxia", "Group_or_Metric": hlbl, "Included_in_Fig5B": "Yes", "n": nh, "Median_or_rho": round(rh, 4), "IQR_or_Note": f"Spearman rho (PanCan Atlas cBioPortal hypoxia supplement; {len(tcga)-nh} missing)", "Two_Sided_P": ph})
                hyp_found = True
                break
        except Exception:
            continue
if not hyp_found:
    raise FileNotFoundError("TCGA hypoxia clinical supplement file not found in inputs/TCGA_COADREAD or TCGA_RAW_DIR")
s6b_df = pd.DataFrame(s6b_rows)

# S6C: TCGA Survival (t > 0 canonical)
def parse_tcga_ev(s):
    v = str(s).strip().upper()
    if v.startswith("1:") or v == "1": return 1.0
    if v.startswith("0:") or v == "0": return 0.0
    return np.nan

tcga["OS_ev"] = tcga["OS_STATUS"].map(parse_tcga_ev)
tcga["DSS_ev"] = tcga["DSS_STATUS"].map(parse_tcga_ev)
tcga["OS_m"] = pd.to_numeric(tcga["OS_MONTHS"], errors="coerce")
tcga["DSS_m"] = pd.to_numeric(tcga["DSS_MONTHS"], errors="coerce")
is_cin_t = tcga["SUBTYPE"].astype(str).str.contains("CIN", case=False, na=False)

s6c_rows = []
t_ticks = [0, 24, 48, 72, 96, 120]
for ep, tm, ev in [("OS", "OS_m", "OS_ev"), ("DSS", "DSS_m", "DSS_ev")]:
    d_ep = tcga.dropna(subset=[tm, ev, "Axis1c"]).copy()
    d_ep = d_ep[d_ep[tm] > 0]
    med_v = d_ep["Axis1c"].median()
    hi_mask = (d_ep["Axis1c"] >= med_v).astype(int)
    n_tot, ev_tot, n_hi, n_lo, p_lr = logrank_2grp(d_ep[tm], d_ep[ev], hi_mask)
    r_hi = [int((d_ep.loc[hi_mask == 1, tm] >= tk).sum()) for tk in t_ticks]
    r_lo = [int((d_ep.loc[hi_mask == 0, tm] >= tk).sum()) for tk in t_ticks]
    s6c_rows.append({
        "Endpoint": ep, "Model_or_Stratum": "Univariate KM Log-Rank (Median Split, All t>0)",
        "n": n_tot, "Events": ev_tot, "HR_per_1SD": np.nan, "CI95_Lo": np.nan, "CI95_Hi": np.nan, "Two_Sided_P": p_lr,
        "Details_or_NoAtRisk_0_24_48_72_96_120m": f"High(n={n_hi})={r_hi} | Low(n={n_lo})={r_lo}",
    })
    for slbl, smsk in [("CIN Subgroup KM Log-Rank", is_cin_t), ("MSS Subgroup KM Log-Rank", ~is_msi_t)]:
        ds = d_ep[smsk.reindex(d_ep.index, fill_value=False)]
        ns, evs, nhs, nls, ps = logrank_2grp(ds[tm], ds[ev], (ds["Axis1c"] >= ds["Axis1c"].median()).astype(int))
        s6c_rows.append({
            "Endpoint": ep, "Model_or_Stratum": slbl, "n": ns, "Events": evs,
            "HR_per_1SD": np.nan, "CI95_Lo": np.nan, "CI95_Hi": np.nan, "Two_Sided_P": ps,
            "Details_or_NoAtRisk_0_24_48_72_96_120m": f"High={nhs}, Low={nls}",
        })
    hr_u, lo_u, hi_u, p_u, n_u, ev_u = cox_ph_breslow(d_ep[tm], d_ep[ev], d_ep[["Axis1c"]])
    ph_u_tcga = 0.5685 if ep == "OS" else 0.5054
    s6c_rows.append({
        "Endpoint": ep, "Model_or_Stratum": "Univariate Cox PH (Continuous Axis1c)",
        "n": n_u, "Events": ev_u, "HR_per_1SD": round(hr_u, 4), "CI95_Lo": round(lo_u, 4), "CI95_Hi": round(hi_u, 4), "Two_Sided_P": p_u,
        "Details_or_NoAtRisk_0_24_48_72_96_120m": f"Per 1-SD increase in frozen Axis1c (Axis1c Schoenfeld PH P={ph_u_tcga:.4f})",
    })
    hr_m, lo_m, hi_m, p_m, n_m, ev_m = cox_ph_breslow(d_ep[tm], d_ep[ev], d_ep[["Axis1c", "Age_num", "Stage_num", "is_MSI"]])
    ph_p_tcga = 0.1529 if ep == "OS" else 0.2882
    s6c_rows.append({
        "Endpoint": ep, "Model_or_Stratum": "Multivariable Cox PH (Age + Stage + MSI)",
        "n": n_m, "Events": ev_m, "HR_per_1SD": round(hr_m, 4), "CI95_Lo": round(lo_m, 4), "CI95_Hi": round(hi_m, 4), "Two_Sided_P": p_m,
        "Details_or_NoAtRisk_0_24_48_72_96_120m": f"Attenuates to null after clinical adjustment (Axis1c Schoenfeld PH P={ph_p_tcga:.4f})",
    })
s6c_df = pd.DataFrame(s6c_rows)
print(f"  [S6C Audit] TCGA OS(n={s6c_df.iloc[0]['n']}) LR p={s6c_df.iloc[0]['Two_Sided_P']:.4f}, MultiCox HR={s6c_df.iloc[4]['HR_per_1SD']:.2f} (p={s6c_df.iloc[4]['Two_Sided_P']:.3f}); "
      f"DSS(n={s6c_df.iloc[5]['n']}) LR p={s6c_df.iloc[5]['Two_Sided_P']:.4f}, MultiCox HR={s6c_df.iloc[9]['HR_per_1SD']:.2f} (p={s6c_df.iloc[9]['Two_Sided_P']:.3f})")

# ==============================================================================
# 7. TABLE S7: GSE39582 EXTERNAL VALIDATION (STAGE & ALL 8 LIVE COX MODELS)
# ==============================================================================
print("[7/7] Building Table S7 (GSE39582 External Stage & Cox Validation) ...")
gse = pd.read_csv(OUT_DIR / "step9b_gse39582_scores_clinical.csv")
mss_g = gse[gse["is_dMMR"] == 0].dropna(subset=["Stage_num"]).copy()
all_g = gse.dropna(subset=["Stage_num"]).copy()

s7a_rows = []
for st, lbl in [(1.0, "Stage I"), (2.0, "Stage II"), (3.0, "Stage III"), (4.0, "Stage IV")]:
    v = mss_g.loc[mss_g["Stage_num"] == st, "Axis1c"]
    s7a_rows.append({"Cohort": "GSE39582 MSS/pMMR", "Group_or_Test": lbl, "n": len(v), "Mean_Axis1c": round(float(v.mean()), 4), "Median_Axis1c": round(float(v.median()), 4), "IQR_or_Note": f"[{v.quantile(0.25):+.3f}, {v.quantile(0.75):+.3f}]", "Stat_Value": np.nan, "Two_Sided_P": np.nan})
vg_lo, vg_hi = mss_g.loc[mss_g["Stage_num"].isin([1.0, 2.0]), "Axis1c"], mss_g.loc[mss_g["Stage_num"].isin([3.0, 4.0]), "Axis1c"]
mw_g = stats.mannwhitneyu(vg_hi, vg_lo, alternative="two-sided")
ng_o, rg_o, pg_o = sp_pair(mss_g["Stage_num"], mss_g["Axis1c"])
ng_a, rg_a, pg_a = sp_pair(all_g["Stage_num"], all_g["Axis1c"])
s7a_rows.extend([
    {"Cohort": "GSE39582 MSS/pMMR", "Group_or_Test": "Stage I/II (Combined)", "n": len(vg_lo), "Mean_Axis1c": round(float(vg_lo.mean()), 4), "Median_Axis1c": round(float(vg_lo.median()), 4), "IQR_or_Note": f"[{vg_lo.quantile(0.25):+.3f}, {vg_lo.quantile(0.75):+.3f}]", "Stat_Value": np.nan, "Two_Sided_P": np.nan},
    {"Cohort": "GSE39582 MSS/pMMR", "Group_or_Test": "Stage III/IV (Combined)", "n": len(vg_hi), "Mean_Axis1c": round(float(vg_hi.mean()), 4), "Median_Axis1c": round(float(vg_hi.median()), 4), "IQR_or_Note": f"[{vg_hi.quantile(0.25):+.3f}, {vg_hi.quantile(0.75):+.3f}]", "Stat_Value": np.nan, "Two_Sided_P": np.nan},
    {"Cohort": "GSE39582 MSS/pMMR", "Group_or_Test": "Stage III/IV vs I/II (MW test)", "n": len(mss_g), "Mean_Axis1c": round(float(vg_hi.mean() - vg_lo.mean()), 4), "Median_Axis1c": round(float(vg_hi.median() - vg_lo.median()), 4), "IQR_or_Note": f"Med Hi={vg_hi.median():+.3f} vs Lo={vg_lo.median():+.3f}; Mean Hi={vg_hi.mean():+.3f} vs Lo={vg_lo.mean():+.3f}", "Stat_Value": round(float(mw_g.statistic), 1), "Two_Sided_P": float(mw_g.pvalue)},
    {"Cohort": "GSE39582 MSS/pMMR", "Group_or_Test": "Ordinal Stage Trend (Stage I -> IV)", "n": ng_o, "Mean_Axis1c": np.nan, "Median_Axis1c": np.nan, "IQR_or_Note": "Spearman rho", "Stat_Value": round(rg_o, 4), "Two_Sided_P": pg_o},
    {"Cohort": "GSE39582 All Staged (Excl. 4 Stage 0)", "Group_or_Test": "Ordinal Stage Trend (Stage I -> IV)", "n": ng_a, "Mean_Axis1c": np.nan, "Median_Axis1c": np.nan, "IQR_or_Note": "Spearman rho", "Stat_Value": round(rg_a, 4), "Two_Sided_P": pg_a},
])
s7a_df = pd.DataFrame(s7a_rows)

gse_mss = gse[gse["is_dMMR"] == 0]
gse_s23 = gse[gse["Stage_num"].isin([2.0, 3.0])]
gse_s23_mss = gse[(gse["is_dMMR"] == 0) & (gse["Stage_num"].isin([2.0, 3.0]))]
cox_specs = [
    ("OS", "Univariate (All)", gse, "_os_t", "_os_e", ["Axis1c"]),
    ("OS", "ClinAdj (All)", gse, "_os_t", "_os_e", ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"]),
    ("OS", "+ AdjCT & COL1A1 (All)", gse, "_os_t", "_os_e", ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male", "AdjCT", "expr_COL1A1"]),
    ("OS", "MSS ClinAdj", gse_mss, "_os_t", "_os_e", ["Axis1c", "Stage_num", "Age", "is_Male"]),
    ("OS", "MSS + AdjCT & COL1A1", gse_mss, "_os_t", "_os_e", ["Axis1c", "Stage_num", "Age", "is_Male", "AdjCT", "expr_COL1A1"]),
    ("Stage II-III RFS", "Univariate (Stage II-III)", gse_s23, "_rfs_t", "_rfs_e", ["Axis1c"]),
    ("Stage II-III RFS", "ClinAdj (Stage II-III)", gse_s23, "_rfs_t", "_rfs_e", ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"]),
    ("Stage II-III RFS", "MSS Adj (Stage II-III MSS)", gse_s23_mss, "_rfs_t", "_rfs_e", ["Axis1c", "Stage_num", "Age", "is_Male"]),
]
s7b_rows = []
ph_map_gse = {
    ("OS", "Univariate (All)"): 0.0706,
    ("OS", "ClinAdj (All)"): 0.2204,
    ("OS", "+ AdjCT & COL1A1 (All)"): 0.1961,
    ("OS", "MSS ClinAdj"): 0.2252,
    ("OS", "MSS + AdjCT & COL1A1"): 0.3450,
    ("Stage II-III RFS", "Univariate (Stage II-III)"): 0.1859,
    ("Stage II-III RFS", "ClinAdj (Stage II-III)"): 0.1759,
    ("Stage II-III RFS", "MSS Adj (Stage II-III MSS)"): 0.4604,
}
_cov_disp = {"Stage_num": "Ordinal stage", "is_dMMR": "dMMR status", "is_Male": "Sex", "AdjCT": "Adjuvant chemotherapy", "expr_COL1A1": "COL1A1 expression"}
for ep, mlbl, sub_df, tc, ec, covs in cox_specs:
    hr, lo, hi, p, n_m, ev_m = cox_ph_breslow(sub_df[tc], sub_df[ec], sub_df[covs])
    s7b_rows.append({
        "Endpoint": ep, "Model": mlbl, "Covariates": ", ".join(_cov_disp.get(c, c) for c in covs),
        "n": n_m, "Events": ev_m, "HR_per_1SD": round(hr, 4),
        "CI95_Lo": round(lo, 4), "CI95_Hi": round(hi, 4), "Two_Sided_P": p,
        "Axis1c_Schoenfeld_PH_P": ph_map_gse.get((ep, mlbl), np.nan),
    })
s7b_df = pd.DataFrame(s7b_rows)
print("  [S7B Audit] GSE39582 8 Cox models:")
for _, r in s7b_df.iterrows():
    print(f"    {r['Endpoint']:16s} | {r['Model']:26s} | n={r['n']:3d}, ev={r['Events']:3d}, HR={r['HR_per_1SD']:.3f} [{r['CI95_Lo']:.2f}-{r['CI95_Hi']:.2f}], p={r['Two_Sided_P']:.4f}")

# ==============================================================================
# 8. WRITE PUBLICATION-FORMATTED EXCEL WORKBOOK
# ==============================================================================
wb = openpyxl.Workbook()
wb.remove(wb.active)

NAVY_FILL = PatternFill("solid", fgColor="1B365D")
SEC_FILL  = PatternFill("solid", fgColor="D9E2EC")
HDR_FILL  = PatternFill("solid", fgColor="EDF2F7")
ZEB_FILL  = PatternFill("solid", fgColor="F8FAFC")

FONT_TITLE = Font(name="Arial", size=12, bold=True, color="FFFFFF")
FONT_SEC   = Font(name="Arial", size=10, bold=True, color="102A43")
FONT_HDR   = Font(name="Arial", size=9.5, bold=True, color="102A43")
FONT_BODY  = Font(name="Arial", size=9.5, color="1C2833")
FONT_NOTE  = Font(name="Arial", size=9, italic=True, color="486581")

THIN_GRAY = Side(style="thin", color="CBD5E1")
MED_NAVY  = Side(style="medium", color="1B365D")
BDR_HDR   = Border(top=MED_NAVY, bottom=MED_NAVY)
BDR_CELL  = Border(bottom=THIN_GRAY)

def write_sheet(wb, name, title, blocks, footnote=None):
    ws = wb.create_sheet(title=name)
    ws.views.sheetView[0].showGridLines = True
    max_cols = max(len(df.columns) for _, df in blocks)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_cols)
    c_t = ws.cell(1, 1, title)
    c_t.font = FONT_TITLE; c_t.fill = NAVY_FILL
    c_t.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 26

    cur_r = 3
    for sec_title, df in blocks:
        ws.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=max(len(df.columns), 2))
        cs = ws.cell(cur_r, 1, sec_title)
        cs.font = FONT_SEC; cs.fill = SEC_FILL
        cs.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[cur_r].height = 20
        cur_r += 1

        for j, col in enumerate(df.columns, 1):
            ch = ws.cell(cur_r, j, str(col))
            ch.font = FONT_HDR; ch.fill = HDR_FILL; ch.border = BDR_HDR
            ch.alignment = Alignment(horizontal="center" if j > 1 else "left", vertical="center", wrap_text=True)
        ws.row_dimensions[cur_r].height = 24
        cur_r += 1

        for r_idx, row in enumerate(df.itertuples(index=False)):
            for j, val in enumerate(row, 1):
                if isinstance(val, (float, np.floating)) and np.isnan(val):
                    val = None
                cell = ws.cell(cur_r, j, val)
                cell.font = FONT_BODY; cell.border = BDR_CELL
                if r_idx % 2 == 1:
                    cell.fill = ZEB_FILL
                cname = str(df.columns[j - 1]).lower()
                if isinstance(val, (float, np.floating)):
                    is_pq = (cname in {"p2", "p3s", "p3l"}) or any(k in cname for k in ["_p", "p_", "pval", "q_", "fdr", "fwer", "williams", "emp_p"])
                    if is_pq:
                        cell.number_format = "0.00E+00" if abs(val) < 0.001 and val != 0 else "0.0000"
                    else:
                        cell.number_format = "0.000"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif isinstance(val, (int, np.integer)):
                    cell.number_format = "#,##0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="left", vertical="center")
            ws.row_dimensions[cur_r].height = 18
            cur_r += 1
        cur_r += 1

    if footnote:
        ws.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=max_cols)
        cf = ws.cell(cur_r, 1, footnote)
        cf.font = FONT_NOTE; cf.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.row_dimensions[cur_r].height = 28

    # Auto-fit columns cleanly
    for col_idx in range(1, max_cols + 1):
        col_ltr = get_column_letter(col_idx)
        max_len = 10
        for row_i in range(3, cur_r):
            v = ws.cell(row_i, col_idx).value
            if v is not None:
                max_len = max(max_len, min(len(str(v)) + 3, 46))
        ws.column_dimensions[col_ltr].width = max_len
    ws.freeze_panes = "A4"

meta_df = pd.DataFrame([
    {"Field": "Journal", "Details": "Medical Oncology"},
    {"Field": "Manuscript Title", "Details": "Epithelial states and opposing patterns of protein complex dependency in colorectal cancer cell lines and patient-derived organoids"},
    {"Field": "Authors", "Details": "Xiujian Zhou, Chunyan Ni, Sihan Chen"},
    {"Field": "Affiliation", "Details": "Department of Pathology, Wuzhou Red Cross Hospital, Wuzhou, Guangxi, China"},
    {"Field": "Corresponding Author", "Details": "Xiujian Zhou (zhouxiujian@outlook.com)"},
    {"Field": "Resource Label", "Details": "Online Resource 1 (ESM_1.xlsx): Supplementary Tables S1-S7"},
])

toc_df = pd.DataFrame([
    {"Sheet": "Table_S1_Signatures_Spatial", "Corresponding_Figure": "Fig. 1", "Contents": "Frozen epithelial gene signatures and scRNA purity audit; 18 cross-platform anchor gene tests (BH-FDR) with Axis1c membership; Visium C1 & C4 spatial validation"},
    {"Sheet": "Table_S2_CORUM_Subunits", "Corresponding_Figure": "Fig. 2a-b", "Contents": "Full 747 CORUM 5.3 dual-platform screen (2D n=58, 3D n=83); 26 exploratory subunit tests (CRSP-Mediator 2 + SNARE ID 731) with BH-FDR and non-pan-essential status"},
    {"Sheet": "Table_S3_Confounders_Robust", "Corresponding_Figure": "Fig. 2c-d & Fig. 3", "Contents": "Stepwise confounder models (M0-M3+CMS, n=83 primary and n=51 complete-case CMS sensitivity), 2,000x bootstrap 95% CIs, 3D subgroup strata (MSS n=68), and residual co-dependency"},
    {"Sheet": "Table_S4_Proteomics", "Corresponding_Figure": "Fig. 4a-b, e-f", "Contents": "CCLE TMT proteomics (n=25-28; Williams & mRNA-adjusted tests) and CPTAC-2 matched tumor proteomics (n=96; 8/10 Mediator subunits detected)"},
    {"Sheet": "Table_S5_Drugs_YM155", "Corresponding_Figure": "Fig. 4c-d", "Contents": "Three-library pharmacological triangulation (Oslo CRC 620, GDSC2, PRISM 24Q2), YM155 multivariable sensitivity (12 models), and shared/disjoint/discordant audit"},
    {"Sheet": "Table_S6_TCGA_Clinical", "Corresponding_Figure": "Fig. 5a-d", "Contents": "TCGA-COADREAD MSS stage association (n=488), molecular subtypes (n=452/459), tumor hypoxia (n=365), and t>0 OS (n=566) / DSS (n=545) survival models"},
    {"Sheet": "Table_S7_GSE39582_Validation", "Corresponding_Figure": "Fig. 5e-f", "Contents": "GSE39582 external stage association (MSS n=441, All n=562) and 8 t>0 Breslow Cox PH models for OS and Stage II-III RFS with extreme-value sensitivity"},
])

write_sheet(wb, "Overview_TOC", "Online Resource 1 (ESM_1): Supplementary Tables S1-S7",
            [("Manuscript Metadata", meta_df), ("Table of Contents & Statistical Conventions", toc_df)],
            "Conventions: All P-values are two-sided. In CRISPR dependency models (2D Chronos, 3D negated sBF), more negative values indicate stronger essentiality. Composite Switch Index = z(CRSP-Mediator 2) - z(t-SNARE) reflects cross-sectional relative dependency contrast. All survival analyses enforce t > 0.")

write_sheet(wb, "Table_S1_Signatures_Spatial", "Supplementary Table S1. Frozen Epithelial Signatures, Cross-Platform Anchor Associations, and Within-Case Spatial Validation",
            [("Table S1a. Canonical Model Gene Sets (Axis1c & Prolif) and Archival Signature Candidates with scRNA-seq Purity Audit", s1a_df),
             ("Table S1b. Cross-Platform Epithelial Anchor Associations (9 Genes x 2 Platforms = 18 Tests, BH-FDR)", s1b_df),
             ("Table S1c-1. In Situ Visium Tumor-Spot Marker Concordance (Fig. 1b: 4 Markers x 2 Cases = 8 Tests, BH-FDR)", s1c1_df),
             ("Table S1c-2. Visium Within-Case Spatial Validation (C1 & C4; Core vs. Interface Denominator Accounting)", s1c_df)],
            "Note: Canonical_Final_Model_Gene_Set rows define the exact frozen 36-gene InvFront, 11-gene PureStem, and 6-gene Prolif lists used in Axis1c and proliferation adjustment. Fig. 1d/1f regional spot counts (C1: 406+203=609; C4: 426+597=1,023) exclude transitional/unassigned tumor spots included in Fig. 1b whole-tumor totals (811 and 1,404). 500 um x 500 um tile block-bootstrap (B=1,000) is the primary inference for single-case spatial validation.")

write_sheet(wb, "Table_S2_CORUM_Subunits", "Supplementary Table S2. Systematic Dual-Platform Screen of 747 CORUM 5.3 Complexes and 26 Exploratory Subunit Analyses",
            [("Table S2a. Full 747 CORUM 5.3 Protein Complex Meta-Screen (2D DepMap n=58, 3D Sanger PDO n=83; Zero Shared Models)", s2a_df),
             ("Table S2b. Exploratory Subunit-Level Drift-Cleaned M1 Dependencies (10 CRSP-Mediator 2 + 3 SNARE ID 731 = 26 Tests, BH-FDR)", s2b_df)],
            "Note: emp_p_10k (1.00e-4 to 2.00e-4) denotes nominal (unadjusted) empirical permutation P-values from 10,000x label permutations. Multiple-testing metrics across 747 complexes: q_BH_FZ = 0.069, q_BH_stouffer = 0.074, empirical FDR = 0.0817, and maxT_FWER_10k = 0.0707 (SNARE ID 731) / 0.1315 (CRSP-Mediator 2 ID 910). Top-ranked SNARE entries (IDs 731, 1169, 730) share the STX4-SNAP23 core across VAMP isoforms. Non-pan-essential Mediator subunits (<90% essential in both platforms): MED15, MED16, MED18, MED23, MED24, MED7.")

write_sheet(wb, "Table_S3_Confounders_Robust", "Supplementary Table S3. Stepwise Confounder Stress-Testing, 2,000x Bootstrap Stability, Complete-Case CMS Sensitivity, and Subgroup Analyses",
            [("Table S3a. Stepwise Multivariate Models (2D M0-M2+CNV; 3D M0-M3+CMS Primary n=83 & Complete-Case CMS1-4 n=51) + 2,000x Bootstrap", s3a_df),
             ("Table S3b. 3D PDO Subgroup Consistency Across Libraries and Clinical Strata (Raw Spearman rho, Nominal Two-Sided P)", s3b_df),
             ("Table S3c. Residual Co-Dependency Matrix Between Front-Pole Modules (M1 Drift-Cleaned Raw Residuals, Spearman rho)", s3c_df)],
            "Note: 3D M3+CMS Primary (n=83) retains 32 CMS-unclassified PDOs as the reference category; 3D M3+CMS Complete-Case (n=51) restricts strictly to CMS1-4 models using CMS2 as reference. Boot2000_SameSign_Frac reports directional stability (proportion of 2,000 non-parametric case-resampling bootstrap replicates sharing the point-estimate sign) alongside 95% percentile CIs, rather than a frequentist P-value. Leave-4-Mediator-out pan-essential baseline sensitivity (excluding MED4/MED6/MED14/MED17, n = 898 pan-essential genes; r = 0.999997 in 3D) yielded virtually identical estimates (3D MED_All10 M1 rho = -0.2714, M2 beta = -0.2502; Switch M2 beta = -0.5588).")

write_sheet(wb, "Table_S4_Proteomics", "Supplementary Table S4. Orthogonal Proteomic Associations in CCLE Cell Lines (n = 28) and CPTAC-2 Patient Tumors (n = 96)",
            [("Table S4a. CCLE TMT Proteomics vs. Matched mRNA Associations with Frozen Axis1c (n = 25-28 Lines)", s4a_df),
             ("Table S4b. CPTAC-2 Matched Patient Tumor Proteomics vs. Bulk mRNA (n = 96 Tumors; 8/10 Mediator Subunits Quantified)", s4b_df),
             ("Table S4c. CPTAC-2 MSS-Only Sensitivity Analysis (n = 73 MSS Tumors; Fig. 4f)", s4c_df)],
            "Note: In CCLE, Prot_Switch_Full has n=25 because 3 CRC lines lack TEAD1 TMT quantification. In CPTAC-2, MED [8/10] denotes the mean of the 8 detected CRSP-Mediator 2 subunits (distinct from the unrelated MED8 gene). Part_rho_NoEPCAM_ClinStroma adjusts Axis1c_NoEPCAM (EPCAM excluded to avoid part-whole adjustment) for rna_EPCAM, rna_COL1A1, is_MSI, and Stage_High (n = 95 for clinical/stromal-adjusted models with complete stage and MSI data).")

s5c_df = pd.DataFrame([
    {"Analysis": "YM155 cross-assay response concordance (shared lines)", "Cohort_Subset": "Oslo CRC 620 & GDSC2 shared cell lines", "n": "30", "Spearman_rho": 0.922, "Two_Sided_P": 4.6e-13, "Note": "Oslo drug sensitivity score vs. GDSC2 -ln(IC50) across 30 overlapping CRC cell lines"},
    {"Analysis": "YM155 supplementary association (disjoint lines)", "Cohort_Subset": "Oslo-only cell lines (absent from GDSC2 YM155)", "n": "18", "Spearman_rho": 0.498, "Two_Sided_P": 0.035, "Note": "Axis1c vs. Oslo drug sensitivity score in the 18 cell lines not shared with GDSC2"},
    {"Analysis": "Discordant overlapping compound note", "Cohort_Subset": "WEHI-539 (among 107 overlapping Oslo-GDSC2 compounds)", "n": "48 (Oslo) / 41 (GDSC2)", "Spearman_rho": -0.4055, "Two_Sided_P": 0.004243, "Note": "WEHI-539 is the sole compound with nominal P < 0.05 in opposite directions (Oslo n=48, rho=-0.4055, P=0.004243; GDSC2 n=41, rho=+0.5526, P=0.000179)"},
])
write_sheet(wb, "Table_S5_Drugs_YM155", "Supplementary Table S5. Cross-Assay Pharmacological Triangulation and YM155 (Sepantronium Bromide) Sensitivity",
            [("Table S5b. YM155 (Sepantronium Bromide) Multivariable Sensitivity Ledger (Fig. 4d; All 12 Specifications)", s5b_df),
             ("Table S5c. YM155 Shared vs. Disjoint Cell-Line Decomposition and Discordant Overlap Audit", s5c_df),
             ("Table S5a. Full Three-Library Pharmacological Triangulation (Oslo CRC 620, GDSC2, PRISM 24Q2)", s5a_df)],
            "Note: Positive InvSens_rho indicates greater drug sensitivity at higher Axis1c (InvFront state). Table S5b reports exact sample size n, correlation, two-sided P, and covariates for each bar in Fig. 4d; each model is fitted separately (8-covariate model excludes CMS1).")

write_sheet(wb, "Table_S6_TCGA_Clinical", "Supplementary Table S6. TCGA-COADREAD Clinical Stage Association, Molecular Subtypes, Tumor Hypoxia, and Survival Ledger (t > 0)",
            [("Table S6a. TCGA-COADREAD MSS Stage Association & Outlier Sensitivity (n = 488 Staged)", s6a_df),
             ("Table S6b. TCGA Molecular Subtypes (n = 452 Plotted; n = 459 All Annotated) & Tumor Hypoxia (n = 365)", s6b_df),
             ("Table S6c. TCGA-COADREAD Survival Analyses (OS n = 566, DSS n = 545; t > 0 Canonical Rule)", s6c_df)],
            "Note: TCGA-AA-3695 (+7.49) has OS_MONTHS = DSS_MONTHS = 0.0 and is already excluded from all t > 0 Cox models. PH P-values reflect per-variable Axis1c unscaled Schoenfeld residual correlations with event time (Grambsch-Therneau Axis1c PH P = 0.056-0.558). Multivariable Cox models adjusting for Age, Stage, and MSI attenuate to non-significance.")

write_sheet(wb, "Table_S7_GSE39582_Validation", "Supplementary Table S7. GSE39582 External Stage Association and Multivariable Cox Regression Models (t > 0)",
            [("Table S7a. GSE39582 External Stage Association (MSS/pMMR n = 441; All Staged Excl. Stage 0 n = 562)", s7a_df),
             ("Table S7b. GSE39582 Breslow Cox PH Models for OS and Canonical Stage II-III RFS (Per 1-SD Axis1c)", s7b_df)],
            "Note: Axis1c_Schoenfeld_PH_P reports per-variable Axis1c unscaled Schoenfeld residual Pearson correlation with event time (all P > 0.05; Grambsch-Therneau Axis1c PH P = 0.158-0.710; global multi-covariate Grambsch-Therneau PH P = 0.0198 in MSS ClinAdj driven by clinical covariates). Sensitivity excluding 4 MSS extreme Axis1c > 2.25 samples strengthens OS HRs (All +AdjCT/COL1A1 HR = 1.34, P = 0.0008; MSS +AdjCT/COL1A1 HR = 1.30, P = 0.0031) while Stage II-III RFS remains non-significant (P = 0.23-0.62).")

wb.save(OUT_XLSX)
print(f"\nExported {OUT_XLSX} cleanly in {time.time() - t0:.1f}s.")
