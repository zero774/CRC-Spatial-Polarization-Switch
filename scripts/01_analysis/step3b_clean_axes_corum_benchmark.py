import io
import re
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats

t0 = time.time()

BASE = Path(r"D:\CRC_Spatial_Project")
INP_DIR = BASE / "05_phase0_mining" / "inputs"
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
CRC_CLEAN_AXIS = BASE / "00_data" / "cleaned" / "02_Inputs" / "CRC" / "Model_Axis.csv"

DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"
ICMS_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\iCMS_signature_symbols.txt"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"
AUDIT_FP = OUT_DIR / "step2a_scrna_purity_audit.csv"
PDO_RNA_CACHE = OUT_DIR / "cache_pdo3d_log2tpm.pkl"

# === Safe stats ===
def spearman_matrix_safe(y_vec, mat_df, min_n=10):
    y = np.asarray(y_vec, dtype=np.float64)
    X = mat_df.to_numpy(dtype=np.float64)
    n_genes = X.shape[1]
    rhos = np.full(n_genes, np.nan, dtype=np.float64)
    pvals = np.full(n_genes, np.nan, dtype=np.float64)
    y_ok = np.isfinite(y)
    if np.all(y_ok):
        col_ok = np.all(np.isfinite(X), axis=0) & (np.ptp(np.where(np.isfinite(X), X, 0.0), axis=0) > 0)
        if np.any(col_ok):
            Xc = X[:, col_ok]
            ry = stats.rankdata(y)
            ry = ry - ry.mean()
            rX = np.apply_along_axis(stats.rankdata, 0, Xc)
            rX = rX - rX.mean(axis=0, keepdims=True)
            denom = np.sqrt(np.sum(ry ** 2) * np.sum(rX ** 2, axis=0))
            r = np.where(denom > 0, (ry @ rX) / denom, np.nan)
            r = np.clip(r, -1.0, 1.0)
            n = len(y)
            t_val = r * np.sqrt((n - 2.0) / np.maximum(1.0 - r ** 2, 1e-15))
            p = 2.0 * stats.t.sf(np.abs(t_val), df=n - 2)
            rhos[col_ok] = r
            pvals[col_ok] = p
        rem = np.flatnonzero(~col_ok)
    else:
        rem = np.arange(n_genes)
    for j in rem:
        col = X[:, j]
        m = y_ok & np.isfinite(col)
        if m.sum() < min_n:
            continue
        xv, yv = col[m], y[m]
        if np.ptp(xv) == 0 or np.ptp(yv) == 0:
            continue
        r, p = stats.spearmanr(yv, xv)
        rhos[j], pvals[j] = r, p
    return rhos, pvals

def spearman_pair_safe(a, b, min_n=10):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n:
        return np.nan, np.nan
    av, bv = a[m], b[m]
    if np.ptp(av) == 0 or np.ptp(bv) == 0:
        return np.nan, np.nan
    r, p = stats.spearmanr(av, bv)
    return float(r), float(p)

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok):
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.clip(adj, 0.0, 1.0)
    q[ok] = out
    return q

def stouffer_same_sign(r1, p1, n1, r2, p2, n2):
    if not (np.isfinite(r1) and np.isfinite(r2) and np.isfinite(p1) and np.isfinite(p2)):
        return np.nan, np.nan
    if np.sign(r1) == 0 or np.sign(r1) != np.sign(r2):
        return np.nan, np.nan
    z1 = np.sign(r1) * stats.norm.isf(np.clip(p1, 1e-300, 1.0 - 1e-16) / 2.0)
    z2 = np.sign(r2) * stats.norm.isf(np.clip(p2, 1e-300, 1.0 - 1e-16) / 2.0)
    w1, w2 = np.sqrt(n1), np.sqrt(n2)
    zm = (w1 * z1 + w2 * z2) / np.sqrt(w1 ** 2 + w2 ** 2)
    return float(zm), float(2.0 * stats.norm.sf(abs(zm)))

def residualize(y, cov):
    y = np.asarray(y, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(c)
    out = np.full_like(y, np.nan)
    if ok.sum() < 5:
        return pd.Series(y)
    slope, intercept = np.polyfit(c[ok], y[ok], 1)
    out[ok] = y[ok] - (slope * c[ok] + intercept)
    return out

# === 1. Parse signatures (InvFront Disjoint, Table6 EpiDet76, iCMS2/iCMS3) ===
print("[1/5] Loading gene sets (InvFront Disjoint, Table6 EpiDet76, iCMS) ...")
sigs = {}
with open(GMT_FP, "r", encoding="utf-8") as f:
    for ln in f:
        p = ln.rstrip("\r\n").split("\t")
        sigs[p[0]] = p[2:]

audit = pd.read_csv(AUDIT_FP)
epi76 = audit[(audit["in_T6_UP_075"] == True) & (audit["pct_Epi_NoTu10"] >= 0.10)]["gene"].dropna().unique().tolist()
sigs["InvFront_T6_EpiDet76"] = epi76

# Parse iCMS_signature_symbols.txt flexibly
icms2_genes, icms3_genes = [], []
if ICMS_FP.exists():
    lines = [ln.strip() for ln in ICMS_FP.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    print(f"  Peek iCMS_signature_symbols.txt ({len(lines)} lines): {lines[:5]}")
    # Try table format first (gene, subtype) or 2 columns
    parsed = False
    for ln in lines:
        low = ln.lower()
        toks = re.split(r"[\t,; ]+", ln)
        if len(toks) >= 2 and ("icms2" in low or "icms3" in low):
            if "icms2" in toks[0].lower() and len(toks) > 3:
                icms2_genes.extend([t for t in toks[1:] if t and not t.lower().startswith("icms")])
                parsed = True
            elif "icms3" in toks[0].lower() and len(toks) > 3:
                icms3_genes.extend([t for t in toks[1:] if t and not t.lower().startswith("icms")])
                parsed = True
            else:
                g = toks[0] if "icms" not in toks[0].lower() else toks[1]
                lab = low
                if "icms2" in lab and "up" in lab or ("icms2" in lab and "down" not in lab and "icms3" not in lab):
                    icms2_genes.append(g)
                    parsed = True
                elif "icms3" in lab and "up" in lab or ("icms3" in lab and "down" not in lab and "icms2" not in lab):
                    icms3_genes.append(g)
                    parsed = True
    # Try column-based header (e.g., iCMS2_up\tiCMS3_up)
    if not parsed and len(lines) > 2:
        hdr = re.split(r"[\t,]+", lines[0])
        if any("icms" in h.lower() for h in hdr):
            df_i = pd.read_csv(ICMS_FP, sep=None, engine="python")
            for c in df_i.columns:
                cl = c.lower()
                if "icms2" in cl and "down" not in cl:
                    icms2_genes.extend(df_i[c].dropna().astype(str).str.strip().tolist())
                elif "icms3" in cl and "down" not in cl:
                    icms3_genes.extend(df_i[c].dropna().astype(str).str.strip().tolist())
    icms2_genes = sorted(set(g for g in icms2_genes if g and g.lower() not in {"gene", "symbol", "icms2", "icms3"}))
    icms3_genes = sorted(set(g for g in icms3_genes if g and g.lower() not in {"gene", "symbol", "icms2", "icms3"}))
    print(f"  Parsed iCMS genes: iCMS2={len(icms2_genes)}, iCMS3={len(icms3_genes)}")
    if len(icms2_genes) >= 10 and len(icms3_genes) >= 10:
        sigs["iCMS2"] = icms2_genes
        sigs["iCMS3"] = icms3_genes

# === 2. Load 2D DepMap CRC (n=58) & 3D PDO (n=83) ===
print("\n[2/5] Loading 2D DepMap (n=58) & 3D PDO (n=83) ...")
pdo_meta = pd.read_csv(PDO_META_FP)
crc_pdo_all = pdo_meta[
    pdo_meta["primary_tumour_type"].astype(str).str.contains("Colorectal", case=False, na=False)
    & pdo_meta["CRISPR_screened"].eq(True)
    & pdo_meta["RNA"].eq(True)
].copy()
crc_pdo_all["Organoid_ID"] = crc_pdo_all["Organoid_ID"].astype(str).str.strip()
crc_pdo_all["Sanger_ID"] = crc_pdo_all["Sanger_ID"].astype(str).str.strip()
overlap_ach_ids = set(crc_pdo_all["Local_ACH_unique_HCMIID"].dropna().astype(str).str.strip())

axis_df = pd.read_csv(CRC_CLEAN_AXIS)
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_models_2d = set(axis_df[ach_col].dropna().astype(str).str.strip()) - overlap_ach_ids

expr2d_raw = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in expr2d_raw.columns:
    expr2d_raw = expr2d_raw[expr2d_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in expr2d_raw.columns else expr2d_raw.columns[0]
expr2d = expr2d_raw[expr2d_raw[id_e].isin(crc_models_2d)].set_index(id_e)
drop_e = [c for c in expr2d.columns if not pd.api.types.is_numeric_dtype(expr2d[c]) or c in {"Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForModel", "IsDefaultEntryForMC"}]
expr2d = expr2d.drop(columns=drop_e, errors="ignore")
expr2d.columns = [c.split(" (")[0].strip() for c in expr2d.columns]
expr2d = expr2d.loc[:, ~expr2d.columns.duplicated()]

crispr2d_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in crispr2d_raw.columns else crispr2d_raw.columns[0]
crispr2d = crispr2d_raw[crispr2d_raw[id_c].isin(crc_models_2d)].set_index(id_c)
crispr2d.columns = [c.split(" (")[0].strip() for c in crispr2d.columns]
crispr2d = crispr2d.loc[:, ~crispr2d.columns.duplicated()]

common_2d = sorted(set(expr2d.index) & set(crispr2d.index))
expr2d = expr2d.loc[common_2d]
crispr2d = crispr2d.loc[common_2d]

def load_sanger_org_tsv(zf, member_name):
    with zf.open(member_name) as f:
        h0 = f.readline().decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
        _ = f.readline(); _ = f.readline()
        h3 = f.readline().decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
        _ = f.readline()
        df = pd.read_csv(f, sep="\t", header=None, low_memory=False)
    model_names = [x.strip() for x in h0[3:]]
    qc_flags = [x.strip().upper() == "TRUE" for x in h3[3:]]
    df.columns = ["gene_id", "symbol", "ensembl_gene_id"] + model_names
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df[(df["symbol"] != "") & (df["symbol"] != "nan")].drop_duplicates("symbol").set_index("symbol")
    return df[model_names].apply(pd.to_numeric, errors="coerce").T, pd.Series(qc_flags, index=model_names)

with zipfile.ZipFile(SANGER_FIT_ZIP, "r") as zf:
    pdo_lfc, qc_lfc = load_sanger_org_tsv(zf, "Organoids_fitness_scores_fold_change_values_20260723.tsv")
    pdo_sbf, _ = load_sanger_org_tsv(zf, "Organoids_fitness_scores_scaled_bayesian_factors_20260723.tsv")
    pdo_bin, _ = load_sanger_org_tsv(zf, "Organoids_fitness_scores_binary_matrix_20260723.tsv")

if PDO_RNA_CACHE.exists():
    expr3d_all = pd.read_pickle(PDO_RNA_CACHE)
    print(f"  Loaded cached 3D PDO RNAseq: {expr3d_all.shape}")
else:
    with zipfile.ZipFile(NATURE_ZIP_FP, "r") as zf:
        raw_s3 = zf.read("supplementary_table_3_revision.xlsx")
    wb = openpyxl.load_workbook(io.BytesIO(raw_s3), read_only=True, data_only=True)
    ws = wb["RNAseq_TPM"]
    it = ws.iter_rows(values_only=True)
    hdr = [str(x).strip() if x is not None else "" for x in next(it)]
    rows = [r for r in it if r and r[0] is not None]
    wb.close()
    rna_raw = pd.DataFrame(rows, columns=hdr)
    all_org_to_sanger = pdo_meta.assign(
        Organoid_ID=pdo_meta["Organoid_ID"].astype(str).str.strip(),
        Sanger_ID=pdo_meta["Sanger_ID"].astype(str).str.strip()
    ).set_index("Organoid_ID")["Sanger_ID"].to_dict()
    scols = [c for c in rna_raw.columns if c in all_org_to_sanger]
    rna_num = rna_raw[scols].apply(pd.to_numeric, errors="coerce")
    rna_num.index = rna_raw["gene"].astype(str).str.strip()
    rna_num = rna_num[rna_num.index.notna() & (rna_num.index != "") & (rna_num.index != "nan")].groupby(level=0).mean()
    expr3d_all = np.log2(np.maximum(rna_num.T, 0.0) + 1.0)
    expr3d_all.index = [all_org_to_sanger[c] for c in expr3d_all.index]
    expr3d_all.to_pickle(PDO_RNA_CACHE)
    print(f"  Cached 3D PDO RNAseq to {PDO_RNA_CACHE.name}: {expr3d_all.shape}")

valid_sanger = set(crc_pdo_all["Sanger_ID"]) & set(expr3d_all.index) & set(pdo_lfc.index)
qc_ok = {s for s in valid_sanger if bool(qc_lfc.get(s, False))}
crc_dedup = crc_pdo_all[crc_pdo_all["Sanger_ID"].isin(qc_ok)].sort_values("QC_AUROC_min", ascending=False).drop_duplicates("Patient_ID", keep="first")
common_3d = sorted(crc_dedup["Sanger_ID"].tolist())

expr3d = expr3d_all.loc[common_3d]
lfc3d = pdo_lfc.loc[common_3d]
sbf3d = -1.0 * pdo_sbf.loc[common_3d].reindex(columns=lfc3d.columns)  # negative = lethal
bin3d = pdo_bin.loc[common_3d].reindex(columns=lfc3d.columns)

# === 3. Within-Sample Rank Normalization (Eliminates TPM baseline drift!) ===
print("\n[3/5] Computing Within-Sample Rank-Normalized Scores & Checking Gate 0 ...")
PROLIF_GENES = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
STEM_CORE_PURE = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]

def build_clean_axes(expr_df):
    # Restrict to expressed genes (>0 in >=20% samples) before within-sample percentile ranking
    keep_g = (expr_df > 0).mean(axis=0) >= 0.20
    ex = expr_df.loc[:, keep_g]
    rk = ex.rank(axis=1, pct=True)  # within-sample percentile rank (Singscore-style)
    zr = (rk - rk.mean(axis=0)) / rk.std(axis=0).replace(0, np.nan)

    def score_set(genes):
        pres = [g for g in genes if g in zr.columns and zr[g].notna().all()]
        return zr[pres].mean(axis=1), len(pres)

    axes = pd.DataFrame(index=expr_df.index)
    prolif, _ = score_set(PROLIF_GENES)
    stem_pure, _ = score_set(STEM_CORE_PURE)
    axes["Prolif_RankZ"] = prolif
    axes["StemCorePure_RankZ"] = stem_pure

    inv_t2, n1 = score_set(sigs["InvFront_Tier2_Disjoint"])
    axes["Axis1_InvT2_RankZ"] = inv_t2
    axes["Axis1b_InvT2_NoProlif"] = residualize(inv_t2, prolif)
    axes["Axis1c_InvT2_minus_PureStem"] = inv_t2 - stem_pure

    inv_76, n2 = score_set(sigs["InvFront_T6_EpiDet76"])
    axes["Axis2_Epi76_RankZ"] = inv_76
    axes["Axis2b_Epi76_NoProlif"] = residualize(inv_76, prolif)

    if "iCMS2" in sigs and "iCMS3" in sigs:
        s2, ni2 = score_set(sigs["iCMS2"])
        s3, ni3 = score_set(sigs["iCMS3"])
        axes["Axis3_iCMS3_minus_iCMS2"] = s3 - s2
        axes["Axis3b_iCMS3v2_NoProlif"] = residualize(s3 - s2, prolif)
    return axes, rk

axes2d, rk2d = build_clean_axes(expr2d)
axes3d, rk3d = build_clean_axes(expr3d)
axes2d.to_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv")
axes3d.to_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv")

# Print Gate 0 anchor check on 3D PDOs (using within-sample rank-normalized expression for fair comparison)
anchors = ["EMP1", "LAMC2", "ANXA1", "TGFBI", "MMP7", "TACSTD2", "KRT17", "LGR5", "ASCL2", "MKI67"]
for pname, ax_df, rk_df in [("2D DepMap (n=58)", axes2d, rk2d), ("3D PDO (n=83)", axes3d, rk3d)]:
    print(f"\n  --- Gate 0 Rank-Normalized Anchor rho in {pname} ---")
    rows = []
    for col in [c for c in ax_df.columns if c.startswith("Axis")]:
        r = {"Axis": col}
        for a in anchors:
            r[a] = round(spearman_pair_safe(ax_df[col], rk_df[a])[0], 3) if a in rk_df.columns else np.nan
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

# === 4. Precompute Gate 1 masks & CORUM complexes ===
print("\n[4/5] Preparing Gate 1 & CORUM 5.3 dual-platform complex panel ...")
ov_genes = sorted(set(crispr2d.columns) & set(lfc3d.columns))
c2 = crispr2d[ov_genes]
c3_lfc = lfc3d[ov_genes]
c3_sbf = sbf3d[ov_genes]
c3_bin = bin3d[ov_genes]

n_val_2 = c2.notna().sum(axis=0)
n_dep04_2 = (c2 <= -0.4).sum(axis=0)
frac04_2 = n_dep04_2 / np.maximum(n_val_2, 1)
frac05_2 = (c2 <= -0.5).sum(axis=0) / np.maximum(n_val_2, 1)

n_val_3 = c3_bin.notna().sum(axis=0)
n_bin_3 = (c3_bin == 1).sum(axis=0)
frac_bin_3 = n_bin_3 / np.maximum(n_val_3, 1)

pass_g1_both = ((n_dep04_2 >= 6) & (frac04_2 >= 0.10) & (n_bin_3 >= 5))
is_pan_ess = ((frac05_2 >= 0.90) | (frac_bin_3 >= 0.90))
print(f"  Dual genes={len(ov_genes)} | Gate1 both={pass_g1_both.sum()} (non-pan={((pass_g1_both) & (~is_pan_ess)).sum()})")

corum = pd.read_csv(INP_DIR / "corum_humanComplexes.txt", sep="\t", low_memory=False)
ov_set = set(ov_genes)
complex_panel = []
for _, row in corum.iterrows():
    if pd.isna(row["subunits_gene_name"]):
        continue
    subs = sorted({s.strip() for s in str(row["subunits_gene_name"]).split(";") if s.strip()})
    if len(subs) < 3 or len(subs) > 30:
        continue
    cov = [g for g in subs if g in ov_set]
    if len(cov) / len(subs) < 0.60:
        continue
    n_g1 = int(pass_g1_both.loc[cov].sum())
    if n_g1 < 2:
        continue
    frac_pan = float(is_pan_ess.loc[cov].mean())
    complex_panel.append({
        "complex_id": int(row["complex_id"]),
        "complex_name": str(row["complex_name"]),
        "cov": cov,
        "n_cov": len(cov),
        "n_g1": n_g1,
        "frac_pan": round(frac_pan, 3),
        "has_drug": pd.notna(row.get("subunits_drugs")) and str(row.get("subunits_drugs")).strip() != "",
    })

# Precompute complex mean matrices (models x complexes) for ultra-fast vectorized testing
c2_comp = pd.DataFrame({cp["complex_id"]: c2[cp["cov"]].mean(axis=1) for cp in complex_panel})
c3_sbf_comp = pd.DataFrame({cp["complex_id"]: c3_sbf[cp["cov"]].mean(axis=1) for cp in complex_panel})
c3_lfc_comp = pd.DataFrame({cp["complex_id"]: c3_lfc[cp["cov"]].mean(axis=1) for cp in complex_panel})
cp_meta = pd.DataFrame(complex_panel).set_index("complex_id")
print(f"  Complexes with n_g1_both>=2: {len(complex_panel)} (non-pan frac<0.60: {(cp_meta['frac_pan']<0.60).sum()})")

# === 5. Benchmark ALL Clean Axes on Dual-Platform CORUM (Strict: 2D + 3D sBF + 3D LFC agree!) ===
print("\n[5/5] Benchmarking Clean Axes on Dual-Platform CORUM (2D Chronos + 3D sBF primary + 3D LFC co-check) ...")
test_axes = [c for c in ["Axis1b_InvT2_NoProlif", "Axis1c_InvT2_minus_PureStem", "Axis2b_Epi76_NoProlif", "Axis3_iCMS3_minus_iCMS2", "Axis3b_iCMS3v2_NoProlif"] if c in axes2d.columns and c in axes3d.columns]

n2, n3 = len(common_2d), len(common_3d)
all_hits = []
pd.set_option("display.max_colwidth", 40)
pd.set_option("display.width", 240)

for ax_name in test_axes:
    y2, y3 = axes2d[ax_name], axes3d[ax_name]
    # Gene-level
    gr2, gp2 = spearman_matrix_safe(y2, c2)
    gr3s, gp3s = spearman_matrix_safe(y3, c3_sbf)
    gr3l, gp3l = spearman_matrix_safe(y3, c3_lfc)
    gs = pd.DataFrame({"r2": gr2, "p2": gp2, "r3s": gr3s, "p3s": gp3s, "r3l": gr3l, "p3l": gp3l, "g1": pass_g1_both, "pan": is_pan_ess}, index=ov_genes)

    # Check global pan-essential drift (should be near 0 now!)
    pan_drift_sbf = gs.loc[gs["g1"] & gs["pan"], "r3s"].mean()
    nonpan_drift_sbf = gs.loc[gs["g1"] & (~gs["pan"]), "r3s"].mean()

    # Complex-level
    cr2, cp2 = spearman_matrix_safe(y2, c2_comp)
    cr3s, cp3s = spearman_matrix_safe(y3, c3_sbf_comp)
    cr3l, cp3l = spearman_matrix_safe(y3, c3_lfc_comp)

    res = cp_meta[["complex_name", "n_cov", "n_g1", "frac_pan", "has_drug"]].copy()
    res["r2"] = np.round(cr2, 3)
    res["p2"] = cp2
    res["r3_sbf"] = np.round(cr3s, 3)
    res["p3_sbf"] = cp3s
    res["r3_lfc"] = np.round(cr3l, 3)
    res["p3_lfc"] = cp3l

    z_m, p_m = [], []
    for a1, b1, a2, b2 in zip(cr2, cp2, cr3s, cp3s):
        zm, pm = stouffer_same_sign(a1, b1, n2, a2, b2, n3)
        z_m.append(zm); p_m.append(pm)
    res["z_meta_sbf"] = np.round(z_m, 3)
    res["p_meta_sbf"] = p_m
    res["q_meta_sbf"] = bh_fdr(p_m)

    # Count coherent non-pan / Gate1 subunits agreeing in BOTH 2D & 3D sBF & 3D LFC
    n_coh_neg, n_coh_pos, genes_neg, genes_pos = [], [], [], []
    for cid in res.index:
        sub = gs.loc[cp_meta.loc[cid, "cov"]]
        sub_g1 = sub[sub["g1"]]
        cn = sub_g1[(sub_g1["r2"] <= -0.15) & (sub_g1["r3s"] <= -0.15) & (sub_g1["r3l"] < 0) & (sub_g1["p2"] < 0.10) & (sub_g1["p3s"] < 0.10)]
        cp_ = sub_g1[(sub_g1["r2"] >= 0.15) & (sub_g1["r3s"] >= 0.15) & (sub_g1["r3l"] > 0) & (sub_g1["p2"] < 0.10) & (sub_g1["p3s"] < 0.10)]
        n_coh_neg.append(len(cn)); genes_neg.append(";".join(cn.index.tolist()))
        n_coh_pos.append(len(cp_)); genes_pos.append(";".join(cp_.index.tolist()))
    res["n_coh_neg"] = n_coh_neg
    res["coh_neg_genes"] = genes_neg
    res["n_coh_pos"] = n_coh_pos
    res["coh_pos_genes"] = genes_pos
    res["axis"] = ax_name

    # Strict selective hits (frac_pan < 0.60, ALL 3 metrics same sign, p2<0.05 & p3_sbf<0.05 & p3_lfc<0.10, >=2 coherent subunits)
    neg_strict = res[(res["frac_pan"] < 0.60) & (res["r2"] < 0) & (res["r3_sbf"] < 0) & (res["r3_lfc"] < 0) & (res["p2"] < 0.05) & (res["p3_sbf"] < 0.05) & (res["p3_lfc"] < 0.10) & (res["n_coh_neg"] >= 2)].sort_values("p_meta_sbf")
    pos_strict = res[(res["frac_pan"] < 0.60) & (res["r2"] > 0) & (res["r3_sbf"] > 0) & (res["r3_lfc"] > 0) & (res["p2"] < 0.05) & (res["p3_sbf"] < 0.05) & (res["p3_lfc"] < 0.10) & (res["n_coh_pos"] >= 2)].sort_values("p_meta_sbf")

    # Also check >=1 coherent subunit if >=2 is empty
    neg_1 = res[(res["frac_pan"] < 0.60) & (res["r2"] < 0) & (res["r3_sbf"] < 0) & (res["r3_lfc"] < 0) & (res["p2"] < 0.05) & (res["p3_sbf"] < 0.05) & (res["p3_lfc"] < 0.10)].sort_values("p_meta_sbf")
    pos_1 = res[(res["frac_pan"] < 0.60) & (res["r2"] > 0) & (res["r3_sbf"] > 0) & (res["r3_lfc"] > 0) & (res["p2"] < 0.05) & (res["p3_sbf"] < 0.05) & (res["p3_lfc"] < 0.10)].sort_values("p_meta_sbf")

    print(f"\n========================================================================")
    print(f"AXIS: {ax_name} | Pan-ess sBF drift={pan_drift_sbf:+.3f} (non-pan={nonpan_drift_sbf:+.3f})")
    print(f"  Strict (>=2 coh sub): High-pole lethal={len(neg_strict)}, Low-pole lethal={len(pos_strict)} | Any dual-p<0.05 (all 3 agree): High={len(neg_1)}, Low={len(pos_1)}")
    print(f"========================================================================")
    show_n = ["complex_name", "n_cov", "n_g1", "frac_pan", "r2", "p2", "r3_sbf", "p3_sbf", "r3_lfc", "p_meta_sbf", "q_meta_sbf", "n_coh_neg", "coh_neg_genes", "has_drug"]
    show_p = ["complex_name", "n_cov", "n_g1", "frac_pan", "r2", "p2", "r3_sbf", "p3_sbf", "r3_lfc", "p_meta_sbf", "q_meta_sbf", "n_coh_pos", "coh_pos_genes", "has_drug"]
    if len(neg_1) > 0:
        print("  [High-axis lethal (r<0)]:")
        print(neg_1[show_n].head(12).to_string())
    if len(pos_1) > 0:
        print("  [Low-axis lethal (r>0)]:")
        print(pos_1[show_p].head(12).to_string())

    # Save top candidates per axis
    keep_save = pd.concat([neg_1.assign(pole="High_Lethal"), pos_1.assign(pole="Low_Lethal")])
    if len(keep_save) > 0:
        all_hits.append(keep_save.reset_index())

if all_hits:
    out_df = pd.concat(all_hits, ignore_index=True)
    out_df.to_csv(OUT_DIR / "step3b_clean_axes_corum_hits.csv", index=False)
    print(f"\nSaved all dual-p<0.05 hits across axes: {OUT_DIR / 'step3b_clean_axes_corum_hits.csv'} (rows={len(out_df)})")
else:
    print("\nNo complex met dual-p<0.05 + LFC/sBF agreement across any tested axis.")

print(f"\nDone in {time.time()-t0:.1f}s.")
