import gzip
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

t0 = time.time()

# === 1. Paths ===
BASE = Path(r"D:\CRC_Spatial_Project")
INP_DIR = BASE / "05_phase0_mining" / "inputs"
OUT_DIR = BASE / "05_phase0_mining" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCEL_FP = INP_DIR / "41586_2026_10344_MOESM3_ESM.xlsx"
SC_NONIMM_META = BASE / "01_raw_geo" / "GSM7058755_non_immune_meta.txt.gz"
SC_NONIMM_CNT = BASE / "01_raw_geo" / "GSM7058755_non_immune_counts.txt.gz"
SC_IMM_META = BASE / "01_raw_geo" / "GSM7058754_immune_meta.txt.gz"
SC_IMM_CNT = BASE / "01_raw_geo" / "GSM7058754_immune_counts.txt.gz"

DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
CRC_CLEAN_AXIS = BASE / "00_data" / "cleaned" / "02_Inputs" / "CRC" / "Model_Axis.csv"

PDO_ZIPS = [
    Path(r"D:\ABC\00_Public_Raw_Databases\03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"),
    Path(r"D:\ABC\00_Public_Raw_Databases\06_Published_Organoid_And_Subtype_Resources\PDO_supp.zip"),
    Path(r"D:\ABC\00_Public_Raw_Databases\06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"),
    Path(r"D:\ABC\00_Public_Raw_Databases\06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx"),
]

# === 2. Build Candidate Gene Pool from Nature 2026 ===
print("[1/5] Loading Nature 2026 Table 2 & Table 6 ...")
t2 = pd.read_excel(EXCEL_FP, sheet_name="Table 2 Core and Inv signatures")
t6 = pd.read_excel(EXCEL_FP, sheet_name="Table 6 DE Coculture organoids")
t6_3d = t6[t6["contrast"] == "contrast 3D vs None"].copy()

NONCODING_RE = re.compile(r"^(RP\d+-|LINC|AC\d+\.|AL\d+\.|AP\d+\.|CH\d+-|CTD-|CTC-|CTB-|CTA-|MIR|SNOR|ENSG)")
is_coding = lambda s: isinstance(s, str) and len(s) > 0 and not bool(NONCODING_RE.match(s))

t2_inv = set(t2.loc[t2["Contrast"] == "up_in_panCK+_INV", "Gene"].dropna())
t2_core = set(t2.loc[t2["Contrast"] == "up_in_panCK+_CORE", "Gene"].dropna())
t2_core_noribo = {g for g in t2_core if not g.startswith(("RPL", "RPS"))}

t6_up_075 = set(
    t6_3d.loc[
        (t6_3d["padj"] < 0.05) & (t6_3d["log2FoldChange"] > 0.75) & (t6_3d["baseMean"] >= 20),
        "gene_name"
    ].dropna()
)
t6_up_075 = {g for g in t6_up_075 if is_coding(g)}

t6_up_050 = set(
    t6_3d.loc[
        (t6_3d["padj"] < 0.05) & (t6_3d["log2FoldChange"] > 0.50) & (t6_3d["baseMean"] >= 20),
        "gene_name"
    ].dropna()
)
t6_up_050 = {g for g in t6_up_050 if is_coding(g)}

t6_dn_050 = set(
    t6_3d.loc[
        (t6_3d["padj"] < 0.05) & (t6_3d["log2FoldChange"] < -0.50) & (t6_3d["baseMean"] >= 20),
        "gene_name"
    ].dropna()
)
t6_dn_050 = {g for g in t6_dn_050 if is_coding(g)}

ANCHORS = {"EMP1", "ANXA1", "LAMC2", "MMP7", "TGFBI", "TACSTD2", "CLU", "LGR5", "ASCL2", "SMOC2", "EPCAM", "KRT19", "MKI67", "COL1A1", "FAP", "PTPRC"}
TARGET_GENES = t2_inv | t2_core | t6_up_050 | t6_dn_050 | ANCHORS
print(f"  Candidate genes to stream from scRNA: {len(TARGET_GENES)} (T2_INV={len(t2_inv)}, T2_CORE_NoRibo={len(t2_core_noribo)}, T6_3D_UP_075={len(t6_up_075)})")

# === 3. Helper for Streaming scRNA Counts ===
def read_meta(fp):
    with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
        h = f.readline()
    sep = "\t" if "\t" in h else ("," if "," in h else r"\s+")
    df = pd.read_csv(fp, sep=sep, low_memory=False)
    id_col = df.columns[0]
    df = df.rename(columns={id_col: "cell_id"})
    df["cell_id"] = df["cell_id"].astype(str).str.strip('"')
    return df

def stream_group_stats(counts_fp, meta_df, group_masks_dict, target_genes, label):
    t_s = time.time()
    with gzip.open(counts_fp, "rt", encoding="utf-8", errors="ignore") as f:
        header_toks = [x.strip().strip('"') for x in f.readline().rstrip("\r\n").split("\t")]
    # First token is empty "" for row names
    cell_cols = header_toks[1:] if header_toks[0] == "" else header_toks
    n_cols = len(cell_cols)

    meta_idx = meta_df.set_index("cell_id")
    # Try exact match first, then normalize '.' -> '-'
    exact_hits = sum(c in meta_idx.index for c in cell_cols[:200])
    if exact_hits >= 180:
        mapped_ids = cell_cols
        norm_mode = "exact"
    else:
        meta_norm = meta_df.copy()
        meta_norm["norm_id"] = meta_norm["cell_id"].str.replace(".", "-", regex=False)
        meta_idx = meta_norm.set_index("norm_id")
        mapped_ids = [c.replace(".", "-") for c in cell_cols]
        norm_mode = "dot_to_hyphen"

    aligned = meta_idx.reindex(mapped_ids)
    matched = aligned["nCount_RNA"].notna().sum()
    print(f"  [{label}] columns={n_cols}, matched_meta={matched} ({matched/n_cols*100:.2f}%), mode={norm_mode}")
    if matched / n_cols < 0.95:
        raise RuntimeError(f"Low barcode alignment in {label}: {matched}/{n_cols}")

    ncount = aligned["nCount_RNA"].to_numpy(dtype=np.float32)
    scale = np.where(ncount > 0, 10000.0 / ncount, 0.0).astype(np.float32)

    group_idx = {}
    for gname, mask_fn in group_masks_dict.items():
        m = mask_fn(aligned).fillna(False).to_numpy(dtype=bool) & (ncount > 0)
        idx = np.flatnonzero(m)
        group_idx[gname] = idx
        print(f"    Group {gname}: n={len(idx)} cells")

    records = {}
    scanned = 0
    with gzip.open(counts_fp, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()  # skip header
        for line in f:
            scanned += 1
            tab_pos = line.find("\t")
            if tab_pos == -1:
                continue
            gene = line[:tab_pos].strip().strip('"')
            if gene not in target_genes:
                continue
            rest = line[tab_pos + 1:]
            if '"' in rest:
                rest = rest.replace('"', '')
            vals = np.fromstring(rest, sep="\t", dtype=np.float32)
            if vals.size != n_cols:
                continue
            cp10k = vals * scale
            rec = {}
            for gname, idx in group_idx.items():
                sub_raw = vals[idx]
                sub_cp = cp10k[idx]
                rec[f"pct_{gname}"] = float((sub_raw > 0).mean())
                rec[f"cp10k_{gname}"] = float(sub_cp.mean())
            records[gene] = rec
    print(f"  [{label}] streamed {scanned} genes, captured {len(records)}/{len(target_genes)} in {time.time()-t_s:.1f}s")
    return pd.DataFrame.from_dict(records, orient="index")

print("\n[2/5] Streaming GSM7058755 (non-immune) & GSM7058754 (immune) ...")
m_non = read_meta(SC_NONIMM_META)
is_singlet_non = lambda d: d["doublet"].astype(str).str.lower().eq("singlet")
non_groups = {
    "Epi_All": lambda d: is_singlet_non(d) & d["cluster"].astype(str).str.startswith("Tu"),
    "Epi_NoTu10": lambda d: is_singlet_non(d) & d["cluster"].astype(str).str.startswith("Tu") & ~d["cluster"].astype(str).eq("Tu10_COL3A1"),
    "Epi_CCT": lambda d: is_singlet_non(d) & d["organs"].astype(str).eq("CCT") & d["cluster"].astype(str).str.startswith("Tu") & ~d["cluster"].astype(str).eq("Tu10_COL3A1"),
    "CAF": lambda d: is_singlet_non(d) & d["cluster"].astype(str).str.startswith("F"),
    "Endo": lambda d: is_singlet_non(d) & d["cluster"].astype(str).str.startswith("E"),
}
df_non = stream_group_stats(SC_NONIMM_CNT, m_non, non_groups, TARGET_GENES, "NonImmune")

m_imm = read_meta(SC_IMM_META)
is_singlet_imm = lambda d: d["doublet"].astype(str).str.lower().eq("singlet")
imm_groups = {
    "Imm_Tumor": lambda d: is_singlet_imm(d) & d["organs"].astype(str).isin(["CCL", "LCL"]),
}
df_imm = stream_group_stats(SC_IMM_CNT, m_imm, imm_groups, TARGET_GENES, "Immune")

# === 4. Merge Audit Table & Freeze Signatures ===
print("\n[3/5] Auditing epithelial purity & freezing signatures ...")
audit = df_non.join(df_imm, how="outer")
audit.index.name = "gene"
audit = audit.reset_index()

t6_map = t6_3d.drop_duplicates("gene_name").set_index("gene_name")[["baseMean", "log2FoldChange", "padj"]]
audit = audit.merge(t6_map, left_on="gene", right_index=True, how="left")
audit["in_T2_INV"] = audit["gene"].isin(t2_inv)
audit["in_T2_CORE_NoRibo"] = audit["gene"].isin(t2_core_noribo)
audit["in_T6_UP_075"] = audit["gene"].isin(t6_up_075)
audit["in_T6_UP_050"] = audit["gene"].isin(t6_up_050)
audit["in_T6_DN_050"] = audit["gene"].isin(t6_dn_050)

audit["max_TME_cp10k"] = audit[["cp10k_CAF", "cp10k_Endo", "cp10k_Imm_Tumor"]].max(axis=1)
audit["log2FC_Epi_vs_maxTME"] = np.log2((audit["cp10k_Epi_NoTu10"] + 0.1) / (audit["max_TME_cp10k"] + 0.1))
audit["log2FC_EpiCCT_vs_maxTME"] = np.log2((audit["cp10k_Epi_CCT"] + 0.1) / (audit["max_TME_cp10k"] + 0.1))
audit["log2FC_Epi_vs_CAF"] = np.log2((audit["cp10k_Epi_NoTu10"] + 0.1) / (audit["cp10k_CAF"] + 0.1))
audit["log2FC_Epi_vs_Imm"] = np.log2((audit["cp10k_Epi_NoTu10"] + 0.1) / (audit["cp10k_Imm_Tumor"] + 0.1))

audit_fp = OUT_DIR / "step2a_scrna_purity_audit.csv"
audit.to_csv(audit_fp, index=False)

# Compare Table 2 INV vs Table 6 UP_075 in local scRNA
for name, mask in [
    ("Table2_panCK_INV (100)", audit["in_T2_INV"]),
    ("Table6_3D_Cocult_UP_lfc075", audit["in_T6_UP_075"]),
    ("Table2_panCK_CORE_NoRibo", audit["in_T2_CORE_NoRibo"]),
]:
    sub = audit[mask]
    n_det = (sub["pct_Epi_NoTu10"] >= 0.10).sum()
    n_strict = ((sub["pct_Epi_NoTu10"] >= 0.10) & (sub["log2FC_Epi_vs_maxTME"] >= 0.5)).sum()
    n_intr = ((sub["pct_Epi_NoTu10"] >= 0.10) & (sub["log2FC_Epi_vs_maxTME"] >= -0.5)).sum()
    n_tme_dom = (sub["log2FC_Epi_vs_maxTME"] < -1.0).sum()
    print(f"  Audit {name}: captured={len(sub)} | pct_Epi>=10%: {n_det} | EpiStrict(>=+0.5): {n_strict} | EpiIntrinsic(>=-0.5): {n_intr} | TME-dominated(<-1.0): {n_tme_dom}")

# Define Frozen Signatures (sorted by Table 6 log2FoldChange descending)
tier1_strict = audit[
    audit["in_T6_UP_075"] & (audit["pct_Epi_NoTu10"] >= 0.10) & (audit["log2FC_Epi_vs_maxTME"] >= 0.5)
].sort_values("log2FoldChange", ascending=False)["gene"].tolist()

tier1_strict_050 = audit[
    audit["in_T6_UP_050"] & (audit["pct_Epi_NoTu10"] >= 0.10) & (audit["log2FC_Epi_vs_maxTME"] >= 0.5)
].sort_values("log2FoldChange", ascending=False)["gene"].tolist()

tier2_intrinsic = audit[
    audit["in_T6_UP_075"] & (audit["pct_Epi_NoTu10"] >= 0.10) & (audit["log2FC_Epi_vs_maxTME"] >= -0.5)
].sort_values("log2FoldChange", ascending=False)["gene"].tolist()

core_noribo_clean = audit[
    audit["in_T2_CORE_NoRibo"] & (audit["pct_Epi_NoTu10"] >= 0.10) & (audit["log2FC_Epi_vs_maxTME"] >= 0.5)
].sort_values("log2FC_Epi_vs_maxTME", ascending=False)["gene"].tolist()

t2_inv_clean = audit[
    audit["in_T2_INV"] & (audit["pct_Epi_NoTu10"] >= 0.10) & (audit["log2FC_Epi_vs_maxTME"] >= 0.0)
].sort_values("log2FC_Epi_vs_maxTME", ascending=False)["gene"].tolist()

sigs = {
    "InvFront_Tier1_EpiStrict_lfc075": tier1_strict,
    "InvFront_Tier1_EpiStrict_lfc050": tier1_strict_050,
    "InvFront_Tier2_EpiIntrinsic_lfc075": tier2_intrinsic,
    "GeoMx_Inv_EpiClean": t2_inv_clean,
    "Core_EpiStrict_NoRibo": core_noribo_clean,
}

gmt_fp = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1.gmt"
with open(gmt_fp, "w", encoding="utf-8") as f:
    for sname, genes in sigs.items():
        f.write(f"{sname}\tscRNA_purified_GSE225857\t" + "\t".join(genes) + "\n")
sha = hashlib.sha256(gmt_fp.read_bytes()).hexdigest()
print(f"\n  Saved GMT: {gmt_fp} | SHA-256: {sha}")
for sname, genes in sigs.items():
    print(f"    {sname} (n={len(genes)}): {genes[:15]}")

print("\n  Anchor gene purity check in GSE225857 scRNA:")
anc_df = audit[audit["gene"].isin(["EMP1", "ANXA1", "LAMC2", "MMP7", "TGFBI", "TACSTD2", "CLU", "LGR5", "ASCL2", "EPCAM", "COL1A1", "BGN", "CD3E"])]
cols_show = ["gene", "log2FoldChange", "pct_Epi_NoTu10", "cp10k_Epi_NoTu10", "cp10k_CAF", "cp10k_Imm_Tumor", "log2FC_Epi_vs_maxTME"]
print(anc_df[cols_show].sort_values("log2FC_Epi_vs_maxTME", ascending=False).to_string(index=False))

# === 5. Gate 0: In Vitro Survival Check in DepMap 26Q3 2D CRC ===
print("\n[4/5] Gate 0 Check: DepMap 26Q3 2D CRC cell lines ...")
axis_df = pd.read_csv(CRC_CLEAN_AXIS)
print("  CRC Model_Axis.csv shape:", axis_df.shape, "cols:", list(axis_df.columns))
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_models = set(axis_df[ach_col].dropna().astype(str))
print(f"  Cleaned CRC ModelIDs (from {ach_col}): {len(crc_models)}")

expr_fp = DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
expr_raw = pd.read_csv(expr_fp, low_memory=False)
if "IsDefaultEntryForModel" in expr_raw.columns:
    expr_raw = expr_raw[expr_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_col = "ModelID" if "ModelID" in expr_raw.columns else expr_raw.columns[0]
expr_crc = expr_raw[expr_raw[id_col].astype(str).isin(crc_models)].copy()
expr_crc = expr_crc.set_index(id_col)
# Keep only gene columns (numeric)
meta_drop = [c for c in expr_crc.columns if not pd.api.types.is_numeric_dtype(expr_crc[c]) or c in {"Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForModel", "IsDefaultEntryForMC"}]
expr_crc = expr_crc.drop(columns=meta_drop, errors="ignore")
expr_crc.columns = [c.split(" (")[0].strip() for c in expr_crc.columns]
expr_crc = expr_crc.loc[:, ~expr_crc.columns.duplicated()]
print(f"  DepMap 26Q3 CRC Expression matrix: {expr_crc.shape[0]} lines x {expr_crc.shape[1]} genes")

# Z-score each gene across CRC lines
z_crc = (expr_crc - expr_crc.mean(axis=0)) / expr_crc.std(axis=0).replace(0, np.nan)

scores_2d = pd.DataFrame(index=expr_crc.index)
print("\n  --- Gate 0 Coverage & Variance (2D DepMap CRC) ---")
for sname, genes in sigs.items():
    present = [g for g in genes if g in expr_crc.columns]
    cov = len(present) / max(len(genes), 1) * 100
    sc = z_crc[present].mean(axis=1)
    # Also check raw mean expression across lines
    mean_tpm = expr_crc[present].mean(axis=0)
    n_expr1 = (mean_tpm >= 1.0).sum()
    scores_2d[sname] = sc
    print(f"  {sname:36s} | cov={len(present)}/{len(genes)} ({cov:.1f}%) | meanLogTPM>=1: {n_expr1}/{len(present)} | Score SD={sc.std():.3f}, IQR={(sc.quantile(0.75)-sc.quantile(0.25)):.3f}")

# Add polarization score (InvFront minus Core)
scores_2d["Pol_Tier1_minus_Core"] = scores_2d["InvFront_Tier1_EpiStrict_lfc075"] - scores_2d["Core_EpiStrict_NoRibo"]
scores_2d["Pol_Tier2_minus_Core"] = scores_2d["InvFront_Tier2_EpiIntrinsic_lfc075"] - scores_2d["Core_EpiStrict_NoRibo"]
scores_2d.to_csv(OUT_DIR / "step2a_depmap2d_crc_scores.csv")

print("\n  --- Gate 0 Anchor Correlations (Spearman rho in 2D DepMap CRC) ---")
check_markers = [g for g in ["EMP1", "LAMC2", "ANXA1", "TGFBI", "MMP7", "TACSTD2", "LGR5", "ASCL2", "MKI67"] if g in expr_crc.columns]
cor_rows = []
for sc_col in ["InvFront_Tier1_EpiStrict_lfc075", "InvFront_Tier1_EpiStrict_lfc050", "InvFront_Tier2_EpiIntrinsic_lfc075", "Pol_Tier1_minus_Core", "Pol_Tier2_minus_Core", "Core_EpiStrict_NoRibo"]:
    row = {"Signature": sc_col}
    for m in check_markers:
        r, _ = spearmanr(scores_2d[sc_col], expr_crc[m], nan_policy="omit")
        row[m] = round(float(r), 3)
    cor_rows.append(row)
print(pd.DataFrame(cor_rows).to_string(index=False))

# === 6. Peek 3D PDO Archives for Next Step ===
print("\n[5/5] Peeking 3D PDO archives & files ...")
for fp in PDO_ZIPS:
    print(f"\n  Archive: {fp.name} | exists={fp.exists()}")
    if not fp.exists():
        continue
    if fp.suffix == ".zip":
        with zipfile.ZipFile(fp, "r") as zf:
            names = zf.namelist()
            print(f"    Entries ({len(names)}): {names[:25]}")
    elif fp.suffix == ".xlsx":
        xls = pd.ExcelFile(fp)
        print(f"    Sheets ({len(xls.sheet_names)}): {xls.sheet_names}")

print(f"\nDone in {time.time()-t0:.1f}s.")
