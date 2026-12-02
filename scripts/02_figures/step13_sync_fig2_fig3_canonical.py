import io, time, zipfile
from pathlib import Path
import openpyxl
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

t0 = time.time()
rng = np.random.default_rng(20261130)

# === Unified Editorial Typography & Palette ===
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.4,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "axes.edgecolor": "#2C3E50",
    "axes.linewidth": 0.85,
    "xtick.color": "#1C2833",
    "ytick.color": "#1C2833",
    "text.color": "#1C2833",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

MED_RED     = "#D9483B"
MED_DEEP    = "#A93226"
MED_LIGHT   = "#F5B7B1"
SNARE_BLUE  = "#1F6FA8"
SNARE_DEEP  = "#154360"
SNARE_LIGHT = "#AED6F1"
TEAD_ORANGE = "#E07A2F"
VIRIDIAN    = "#1E8449"
BG_GRAY     = "#CBD5E1"
SLATE       = "#566573"
INK         = "#1C2833"
GRID_COL    = "#EBEDEF"

DIV_CMAP = LinearSegmentedColormap.from_list(
    "nature_div", ["#154360", "#2471A3", "#AED6F1", "#F8F9F9", "#F5B7B1", "#D64550", "#7B241C"]
)

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
FIG_DIR = BASE / "05_phase0_mining" / "figures"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"

MED_ALL = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]
MED_NONPAN = ["MED15", "MED16", "MED18", "MED23", "MED24", "MED7"]   # Verified canonical 6 non-pan-essential subunits
TSNARE = ["STX4", "SNAP23"]
SNARE_731 = ["STX4", "SNAP23", "VAMP2"]
DRIVERS = ["KRAS", "BRAF", "APC", "TP53", "SMAD4"]

zscore = lambda s: (s - s.mean()) / s.std()
star_str = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))

def fmt_p(p):
    if p < 1e-4: return f"{p:.1e}"
    if p < 0.001: return f"{p:.4f}"
    return f"{p:.3f}"

def safe_save(fig, stem):
    for ext in ["png", "svg", "pdf"]:
        out_p = FIG_DIR / f"{stem}.{ext}"
        try:
            fig.savefig(out_p, dpi=300, bbox_inches="tight")
        except OSError:
            alt_p = FIG_DIR / f"{stem}_FINAL.{ext}"
            fig.savefig(alt_p, dpi=300, bbox_inches="tight")
            print(f"  [Notice] {out_p.name} was locked; saved to {alt_p.name}")

def partial_sp_raw(y, x, cov_df):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(
        cov_df.apply(pd.to_numeric, errors="coerce")
    ).dropna()
    n = len(df)
    cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    ry = stats.rankdata(df["y"].to_numpy(float))
    rx = stats.rankdata(df["x"].to_numpy(float))
    Z = np.column_stack([np.ones(n)] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((n, 1))
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(n - len(cols) - 2, 1)
    p = float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r**2, 1e-15))), df=dof))
    return float(r), p

def ols_std_ci(y, x, cov_df=None):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")})
    cols = []
    if cov_df is not None and not cov_df.empty:
        df = df.join(cov_df.apply(pd.to_numeric, errors="coerce"))
        df = df.dropna()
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
    p1 = float(2.0 * stats.t.sf(abs(b1 / se), df=dof))
    return b1, b1 - tcrit * se, b1 + tcrit * se, p1, n

def ols_boot_ci(y, x, cov_df, n_boot=2000):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(
        cov_df.apply(pd.to_numeric, errors="coerce")
    ).dropna()
    n = len(df)
    cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    yv = zscore(df["y"]).to_numpy(float)
    xv = zscore(df["x"]).to_numpy(float)
    X = np.column_stack([np.ones(n), xv, df[cols].to_numpy(float)]) if cols else np.column_stack([np.ones(n), xv])
    b_obs = float(np.linalg.lstsq(X, yv, rcond=None)[0][1])
    bs = np.empty(n_boot, dtype=float)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bs[bi] = np.linalg.lstsq(X[idx], yv[idx], rcond=None)[0][1]
    return b_obs, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def resid_pair(y, x, cov_df):
    df = pd.DataFrame({"y": y, "x": x}).join(cov_df).dropna()
    cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    Z = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((len(df), 1))
    ey = zscore(pd.Series(df["y"].to_numpy(float) - Z @ np.linalg.lstsq(Z, df["y"].to_numpy(float), rcond=None)[0]))
    ex = zscore(pd.Series(df["x"].to_numpy(float) - Z @ np.linalg.lstsq(Z, df["x"].to_numpy(float), rcond=None)[0]))
    return ex.to_numpy(), ey.to_numpy()

def plot_reg_ci_styled(ax, xv, yv, color, ls="-", lw=2.3, ci_alpha=0.14):
    x_arr, y_arr = np.asarray(xv, float), np.asarray(yv, float)
    sl, ic = np.polyfit(x_arr, y_arr, 1)
    xg = np.linspace(x_arr.min() - 0.08, x_arr.max() + 0.08, 160)
    yg = sl * xg + ic
    n = len(x_arr)
    s_err = np.sqrt(np.sum((y_arr - (sl * x_arr + ic))**2) / (n - 2))
    ci = stats.t.ppf(0.975, df=n - 2) * s_err * np.sqrt(
        1.0 / n + (xg - x_arr.mean())**2 / np.sum((x_arr - x_arr.mean())**2)
    )
    ax.fill_between(xg, yg - ci, yg + ci, color=color, alpha=ci_alpha, lw=0, zorder=2)
    ax.plot(xg, yg, color=color, ls=ls, lw=lw, zorder=5)

def sp_pair(a, b, min_n=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n: return np.nan, np.nan
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p)

# ==============================================================================
# 1. LOAD CANONICAL step5a DATA & COVARIATES (ZERO DRIFT, ZERO MISSING DRIVERS)
# ==============================================================================
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
c2_ids, c3_ids = ax2.index.tolist(), ax3.index.tolist()
x2_v = ax2["Axis1c_InvT2_minus_PureStem"]
x3_v = ax3["Axis1c_InvT2_minus_PureStem"]
corum_res = pd.read_csv(OUT_DIR / "step8b_stage1_5_corum_final_audit.csv")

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

with zipfile.ZipFile(SANGER_FIT_ZIP, "r") as zf:
    c3_lfc = load_sanger_tsv(zf, "Organoids_fitness_scores_fold_change_values_20260723.tsv").reindex(c3_ids)
    c3_sbf = -1.0 * load_sanger_tsv(zf, "Organoids_fitness_scores_scaled_bayesian_factors_20260723.tsv").reindex(c3_ids).reindex(columns=c3_lfc.columns)
    c3_bin = load_sanger_tsv(zf, "Organoids_fitness_scores_binary_matrix_20260723.tsv").reindex(c3_ids).reindex(columns=c3_lfc.columns)

ov_genes = sorted(set(c2.columns) & set(c3_lfc.columns))
c2, c3_sbf, c3_bin = c2[ov_genes], c3_sbf[ov_genes], c3_bin[ov_genes]
frac05_2 = (c2 <= -0.5).sum(axis=0) / np.maximum(c2.notna().sum(axis=0), 1)
frac_bin_3 = (c3_bin == 1).sum(axis=0) / np.maximum(c3_bin.notna().sum(axis=0), 1)
pan_genes = [g for g in ov_genes if (frac05_2[g] >= 0.90) or (frac_bin_3[g] >= 0.90)]

# Canonical 2D covariates (step5a: VepImpact HIGH/MODERATE)
cov2 = pd.DataFrame({"Prolif": ax2["Prolif_RankZ"], "PanEss": c2[pan_genes].mean(axis=1)}, index=c2_ids)
mut_fp = DEPMAP_DIR / "OmicsSomaticMutations.csv"
mut_hdr = pd.read_csv(mut_fp, nrows=0).columns.tolist()
mod_c = "ModelID" if "ModelID" in mut_hdr else "DepMap_ID"
gene_c = "HugoSymbol" if "HugoSymbol" in mut_hdr else "Gene"
use_c = [c for c in [mod_c, gene_c, "VepImpact"] if c in mut_hdr]
mut_hits = {g: set() for g in DRIVERS}
set_2d = set(c2_ids)
for chunk in pd.read_csv(mut_fp, usecols=use_c, chunksize=200000, low_memory=False):
    sub = chunk[chunk[mod_c].isin(set_2d) & chunk[gene_c].isin(DRIVERS)]
    if "VepImpact" in sub.columns:
        sub = sub[sub["VepImpact"].astype(str).str.upper().isin(["HIGH", "MODERATE"])]
    for g, grp in sub.groupby(gene_c):
        mut_hits[g].update(grp[mod_c].dropna().astype(str))
for g in DRIVERS:
    cov2[f"mut_{g}"] = [1.0 if m in mut_hits[g] else 0.0 for m in c2_ids]
cov2["MSI_H"] = (c2["WRN"] <= -0.5).astype(float)
cov2_m1 = cov2[["Prolif", "PanEss"]]
cov2_m2 = cov2[["Prolif", "PanEss", "mut_KRAS", "mut_BRAF", "mut_APC", "mut_TP53", "mut_SMAD4", "MSI_H"]]

# Canonical 3D covariates (step5a: exact WGS msStatus 68 MSS/15 MSI + s3_drv 83/83 + s3_cms)
pdo_meta = pd.read_csv(PDO_META_FP)
pdo_meta["Organoid_ID"] = pdo_meta["Organoid_ID"].astype(str).str.strip()
pdo_meta["Sanger_ID"] = pdo_meta["Sanger_ID"].astype(str).str.strip()
m3 = pdo_meta[pdo_meta["Sanger_ID"].isin(c3_ids)].drop_duplicates("Sanger_ID").set_index("Sanger_ID").reindex(c3_ids)
org_to_sanger = m3.reset_index().set_index("Organoid_ID")["Sanger_ID"].to_dict()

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
cov3_m3 = cov3_m2.join(cov3[["is_CMS1", "is_CMS2", "is_CMS3", "is_CMS4"]])

sw2_raw = zscore(c2[MED_ALL].mean(axis=1)) - zscore(c2[TSNARE].mean(axis=1))
sw3_raw = zscore(c3_sbf[MED_ALL].mean(axis=1)) - zscore(c3_sbf[TSNARE].mean(axis=1))
swnp2_raw = zscore(c2[MED_NONPAN].mean(axis=1)) - zscore(c2[TSNARE].mean(axis=1))
swnp3_raw = zscore(c3_sbf[MED_NONPAN].mean(axis=1)) - zscore(c3_sbf[TSNARE].mean(axis=1))

# ==============================================================================
# 2. SYNC FIGURE 2 (IDENTICAL FROZEN LAYOUT + CANONICAL MED7 + CANONICAL M2)
# ==============================================================================
fig2 = plt.figure(figsize=(11.4, 8.9), dpi=300)
gs2 = gridspec.GridSpec(2, 2, left=0.095, right=0.978, top=0.945, bottom=0.06, hspace=0.46, wspace=0.26)

# Panel 2A
ax2A = fig2.add_subplot(gs2[0, 0])
hits_mask = (np.sign(corum_res["r2"]) == np.sign(corum_res["r3s"])) & (corum_res["p2"] < 0.05) & (corum_res["p3s"] < 0.05)
inv_hits = corum_res[hits_mask & (corum_res["r2"] < 0)]
stm_hits = corum_res[hits_mask & (corum_res["r2"] > 0)]
bg_c = corum_res[~hits_mask]

ax2A.fill_between([-0.52, 0.0], -0.50, 0.0, color="#FEF2F2", alpha=0.80, zorder=0)
ax2A.fill_between([0.0, 0.52], 0.0, 0.65, color="#EFF6FF", alpha=0.80, zorder=0)
ax2A.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax2A.axhline(0, color=INK, lw=0.85, ls="--", alpha=0.55, zorder=1)
ax2A.axvline(0, color=INK, lw=0.85, ls="--", alpha=0.55, zorder=1)
ax2A.scatter(bg_c["r2"], bg_c["r3s"], s=12, color=BG_GRAY, alpha=0.55, edgecolors="none", zorder=2)
ax2A.scatter(inv_hits[inv_hits["id"] != 910]["r2"], inv_hits[inv_hits["id"] != 910]["r3s"], s=58, color=MED_RED, edgecolors="white", lw=0.9, zorder=4)
ax2A.scatter(stm_hits[stm_hits["id"] != 731]["r2"], stm_hits[stm_hits["id"] != 731]["r3s"], s=52, color=SNARE_BLUE, edgecolors="white", lw=0.85, zorder=4)
lead_med = corum_res[corum_res["id"] == 910]
lead_snr = corum_res[corum_res["id"] == 731]
ax2A.scatter(lead_med["r2"], lead_med["r3s"], s=270, color=MED_RED, alpha=0.22, edgecolors="none", zorder=4)
ax2A.scatter(lead_med["r2"], lead_med["r3s"], s=88, color=MED_RED, edgecolors=INK, lw=1.1, zorder=6)
ax2A.scatter(lead_snr["r2"], lead_snr["r3s"], s=270, color=SNARE_BLUE, alpha=0.22, edgecolors="none", zorder=4)
ax2A.scatter(lead_snr["r2"], lead_snr["r3s"], s=88, color=SNARE_BLUE, edgecolors=INK, lw=1.1, zorder=6)

for cid, (lbl, (tx, ty), ha, col, bold) in {
    910: ("CRSP-Mediator 2 (ID 910)\nr_pool = \u22120.314, I\u00b2 = 0%, p = 0.0002", (-0.49, -0.435), "left", MED_DEEP, True),
    232: ("ARC complex (ID 232)", (-0.49, -0.115), "left", MED_RED, False),
    731: ("SNARE (SNAP23\u2013STX4\u2013VAMP2, ID 731)\nr_pool = +0.327, I\u00b2 = 0%, p = 0.0001", (0.49, 0.435), "right", SNARE_DEEP, True),
    730: ("SNARE (VAMP1, ID 730)", (0.18, 0.125), "left", SNARE_BLUE, False),
    162: ("COG complex (ID 162)", (0.04, 0.285), "left", SNARE_BLUE, False),
}.items():
    r = corum_res[corum_res["id"] == cid].iloc[0]
    ax2A.annotate(lbl, (r["r2"], r["r3s"]), xytext=(tx, ty), fontsize=7.0 if bold else 6.8,
                  fontweight="bold" if bold else "normal", color=col, ha=ha, va="center",
                  arrowprops=dict(arrowstyle="-", lw=0.85 if bold else 0.7, color=col if bold else SLATE, shrinkA=1, shrinkB=5))

ax2A.text(0.025, 0.97,
          "Independent Dual-Platform Meta-Screen (N = 747)\n"
          "No shared models: 2D n = 58 | 3D n = 83\n"
          "Leads: q_BH-FZ = 0.069, q_BH-Stouffer = 0.074\n"
          "(< 10% FDR; 10,000\u00d7 perm p = 0.0001\u20130.0002)",
          transform=ax2A.transAxes, va="top", ha="left", fontsize=6.2, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#D5D8DC", alpha=0.96))
ax2A.set_xlim(-0.51, 0.51); ax2A.set_ylim(-0.50, 0.65)
ax2A.set_xlabel("2D DepMap Chronos Partial \u03c1 (Drift-Cleaned M1)")
ax2A.set_ylabel("3D Sanger PDO sBF Partial \u03c1 (Drift/QC-Cleaned M1)")
ax2A.set_title("A   Systematic Screen of 747 CORUM 5.3 Protein Complexes", loc="left", pad=10)
ax2A.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor=MED_RED, markeredgecolor=INK, markersize=6.8, label="InvFront-associated (Mediator pole, n = 2)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=SNARE_BLUE, markeredgecolor=INK, markersize=6.8, label="StemCore-associated (SNARE pole, n = 7)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BG_GRAY, markeredgecolor="none", markersize=5.4, label="Background CORUM 5.3 (n = 738)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=6.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.175))

# Panel 2B (MED7 dagger fixed!)
ax2B = fig2.add_subplot(gs2[0, 1])
nonpan_set = set(MED_NONPAN)
med_order = ["MED16", "MED18", "MED14", "MED23", "MED17", "MED24", "MED15", "MED4", "MED6", "MED7"]
rows_b = []
for g in med_order:
    r2_g, p2_g = partial_sp_raw(c2[g], x2_v, cov2_m1)
    r3_g, p3_g = partial_sp_raw(c3_sbf[g], x3_v, cov3_m1)
    rows_b.append((f"{g}\u2020" if g in nonpan_set else g, "MED", r2_g, p2_g, r3_g, p3_g))
for g in SNARE_731:
    r2_g, p2_g = partial_sp_raw(c2[g], x2_v, cov2_m1)
    r3_g, p3_g = partial_sp_raw(c3_sbf[g], x3_v, cov3_m1)
    rows_b.append((g, "SNARE", r2_g, p2_g, r3_g, p3_g))

y_med = list(range(len(med_order)))
y_snr = [len(med_order) + 0.75 + k for k in range(len(SNARE_731))]
y_all = y_med + y_snr
ax2B.axvspan(-0.50, 0.0, color="#FEF5F5", alpha=0.75, zorder=0)
ax2B.axvspan(0.0, 0.52, color="#F2F8FD", alpha=0.75, zorder=0)
ax2B.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
ax2B.axvline(0, color=INK, lw=1.0, ls="--", alpha=0.75, zorder=1)
ax2B.axhline(len(med_order) - 0.12, color="#95A5A6", lw=0.95, ls=":", zorder=1)
ax2B.text(-0.24, -0.95, "\u2190 InvFront-associated (CRSP-Mediator)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=MED_DEEP)
ax2B.text(0.25, -0.95, "StemCore-associated (SNARE) \u2192", ha="center", va="center", fontsize=7.8, fontweight="bold", color=SNARE_DEEP)

for yi, (lbl, grp, r2_g, p2_g, r3_g, p3_g) in zip(y_all, rows_b):
    is_med = (grp == "MED")
    col, deep, lgt = (MED_RED, MED_DEEP, MED_LIGHT) if is_med else (SNARE_BLUE, SNARE_DEEP, SNARE_LIGHT)
    ax2B.plot([0, 0.5 * (r2_g + r3_g)], [yi, yi], color=lgt, lw=1.6, alpha=0.75, zorder=2)
    ax2B.plot([r2_g, r3_g], [yi, yi], color=lgt, lw=4.8, solid_capstyle="round", zorder=2)
    ax2B.plot([r2_g, r3_g], [yi, yi], color=col, lw=1.5, zorder=3)
    ax2B.scatter([r2_g], [yi], s=62, marker="o", facecolor=col, edgecolor=INK, lw=0.9, zorder=5)
    ax2B.scatter([r3_g], [yi], s=58, marker="s", facecolor="white", edgecolor=deep, lw=1.8, zorder=6)

ax2B.text(0.49, 0.25, "CRSP-Mediator 2\n(10 subunits)", ha="right", va="top", fontsize=7.5, fontweight="bold", color=MED_DEEP,
          bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=MED_LIGHT, lw=0.85, alpha=0.92))
ax2B.text(-0.47, y_snr[0] - 0.15, "SNARE Complex\n(ID 731; VAMP2-containing)", ha="left", va="top", fontsize=7.5, fontweight="bold", color=SNARE_DEEP,
          bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=SNARE_LIGHT, lw=0.85, alpha=0.92))
ax2B.set_yticks(y_all); ax2B.set_yticklabels([r[0] for r in rows_b], fontweight="bold", fontsize=7.6)
for tlbl, r_item in zip(ax2B.get_yticklabels(), rows_b):
    tlbl.set_color(MED_DEEP if r_item[1] == "MED" else SNARE_DEEP)
ax2B.invert_yaxis(); ax2B.set_xlim(-0.49, 0.51); ax2B.set_ylim(y_all[-1] + 2.85, -1.50)
ax2B.set_xlabel("Drift-Cleaned Partial Spearman \u03c1 (\u2020 = Non-Pan-Essential)")
ax2B.set_title("B   Opposite Subunit Dependencies: Mediator (Red) vs. SNARE (Blue)", loc="left", pad=10)
ax2B.legend(handles=[
    Patch(facecolor=MED_RED, edgecolor=MED_DEEP, label="Mediator subunits"),
    Patch(facecolor=SNARE_BLUE, edgecolor=SNARE_DEEP, label="SNARE subunits"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, markeredgecolor=INK, markersize=6.6, label="2D DepMap (n=58)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.6, markersize=6.2, label="3D PDO (n=83)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.6, ncol=2, loc="lower center", columnspacing=1.4, handletextpad=0.5, borderpad=0.42)

# Panel 2C (Canonical step5a M2 Forest Plot)
ax2C = fig2.add_subplot(gs2[1, 0])
poles_c = [
    ("CRSP-Mediator 2\n(All 10, ID 910)", c2[MED_ALL].mean(axis=1), c3_sbf[MED_ALL].mean(axis=1), MED_RED),
    ("CRSP-Mediator 2\n(6 Non-Pan-Essential\nSubunits)", c2[MED_NONPAN].mean(axis=1), c3_sbf[MED_NONPAN].mean(axis=1), MED_RED),
    ("TEAD1\n(Orthogonal)", c2["TEAD1"], c3_sbf["TEAD1"], TEAD_ORANGE),
    ("STX4\u2013SNAP23\n(t-SNARE, ID 805)", c2[TSNARE].mean(axis=1), c3_sbf[TSNARE].mean(axis=1), SNARE_BLUE),
    ("Switch Index\n(MED \u2212 t-SNARE)", sw2_raw, sw3_raw, MED_DEEP),
]
yc = np.arange(len(poles_c))
ax2C.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(poles_c)):
    if i == len(poles_c) - 1: ax2C.axhspan(i - 0.45, i + 0.45, color="#FDEDEC", alpha=0.55, zorder=0)
    elif i % 2 == 0: ax2C.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax2C.axvline(0.0, color=INK, lw=1.0, ls="--", alpha=0.75, zorder=1)
ax2C.axhline(len(poles_c) - 1.5, color="#95A5A6", lw=0.85, ls=":", zorder=1)

print("=== CANONICAL M2 SYNC (Figure 2C/D == Figure 3A/B == step5a) ===")
sw_stats_d = {}
for i, (name_p, y2v, y3v, col) in enumerate(poles_c):
    b2, lo2, hi2, p2, _ = ols_std_ci(y2v, x2_v, cov2_m2)
    b3, lo3, hi3, p3, _ = ols_std_ci(y3v, x3_v, cov3_m2)
    if "Switch" in name_p:
        sw_stats_d["2D"] = (b2, p2); sw_stats_d["3D"] = (b3, p3)
    print(f"  {name_p.replace(chr(10),' '):42s} | 2D M2: b={b2:+.3f} [{lo2:+.2f},{hi2:+.2f}] p={p2:.2e} | 3D M2: b={b3:+.3f} [{lo3:+.2f},{hi3:+.2f}] p={p3:.2e}")

    y_u = i - 0.16
    ax2C.plot([lo2, hi2], [y_u, y_u], color=col, lw=1.9, zorder=3)
    ax2C.plot([lo2, lo2], [y_u - 0.075, y_u + 0.075], color=col, lw=1.35, zorder=3)
    ax2C.plot([hi2, hi2], [y_u - 0.075, y_u + 0.075], color=col, lw=1.35, zorder=3)
    ax2C.scatter([b2], [y_u], s=54, marker="o", facecolor=col, edgecolor=INK, lw=0.85, zorder=5)
    ax2C.text(0.84, y_u, f"2D: {b2:+.2f} [{lo2:+.2f}, {hi2:+.2f}]  p={fmt_p(p2)}{star_str(p2)}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)

    y_d = i + 0.16
    ax2C.plot([lo3, hi3], [y_d, y_d], color=col, lw=1.65, alpha=0.80, zorder=3)
    ax2C.plot([lo3, lo3], [y_d - 0.075, y_d + 0.075], color=col, lw=1.25, alpha=0.80, zorder=3)
    ax2C.plot([hi3, hi3], [y_d - 0.075, y_d + 0.075], color=col, lw=1.25, alpha=0.80, zorder=3)
    ax2C.scatter([b3], [y_d], s=50, marker="s", facecolor="white", edgecolor=col, lw=1.7, zorder=5)
    ax2C.text(0.84, y_d, f"3D: {b3:+.2f} [{lo3:+.2f}, {hi3:+.2f}]  p={fmt_p(p3)}{star_str(p3)}", va="center", ha="left", fontsize=7.4, fontweight="normal", color=SLATE)

ax2C.text(0.84, -0.78, "Platform: \u03b2 [95% CI]          P-value", va="center", ha="left", fontsize=7.7, fontweight="bold", color=INK)
ax2C.set_yticks(yc); ax2C.set_yticklabels([p[0] for p in poles_c], fontweight="bold", fontsize=7.5)
for tlbl, (_, _, _, col) in zip(ax2C.get_yticklabels(), poles_c): tlbl.set_color(col)
ax2C.invert_yaxis(); ax2C.set_xlim(-0.88, 2.15); ax2C.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8]); ax2C.set_ylim(len(poles_c) + 0.56, -1.05)
ax2C.set_xlabel("Multivariate Standardized \u03b2 (95% CI, Model M2)")
ax2C.set_title("C   Reciprocal Dependency Effect-Size Forest Plot (Model M2)", loc="left", pad=10)
ax2C.legend(handles=[
    Line2D([0], [0], marker="o", color=SLATE, markerfacecolor=SLATE, markeredgecolor=INK, lw=1.8, markersize=6.4, label="2D DepMap M2 (n = 58)"),
    Line2D([0], [0], marker="s", color=SLATE, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.6, lw=1.6, markersize=6.0, label="3D Sanger PDO M2 (n = 83)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.5, ncol=2, loc="lower left")

# Panel 2D
ax2D = fig2.add_subplot(gs2[1, 1])
ex2_r, ey2_r = resid_pair(sw2_raw, x2_v, cov2_m2)
ex3_r, ey3_r = resid_pair(sw3_raw, x3_v, cov3_m2)
ax2D.axvspan(0.0, 3.0, ymin=0.0, ymax=0.5, color="#FEF2F2", alpha=0.65, zorder=0)
ax2D.axvspan(-3.0, 0.0, ymin=0.5, ymax=1.0, color="#EFF6FF", alpha=0.65, zorder=0)
ax2D.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax2D.axhline(0, color=SLATE, lw=0.85, ls=":", zorder=1)
ax2D.axvline(0, color=SLATE, lw=0.85, ls=":", zorder=1)
plot_reg_ci_styled(ax2D, ex2_r, ey2_r, MED_RED, ls="-", lw=2.4, ci_alpha=0.14)
plot_reg_ci_styled(ax2D, ex3_r, ey3_r, MED_DEEP, ls="--", lw=2.3, ci_alpha=0.09)
ax2D.scatter(ex2_r, ey2_r, s=40, marker="o", facecolor=MED_RED, edgecolor=INK, lw=0.65, alpha=0.88, zorder=4)
ax2D.scatter(ex3_r, ey3_r, s=36, marker="s", facecolor="white", edgecolor=MED_DEEP, lw=1.35, alpha=0.92, zorder=3)
ax2D.text(-2.45, 3.12, "StemCore State\n\u2191 t-SNARE Dependent", ha="left", va="top", fontsize=7.8, fontweight="bold", color=SNARE_DEEP,
          bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=SNARE_LIGHT, lw=0.85, alpha=0.92))
ax2D.text(2.65, -2.72, "InvFront State\n\u2191 Mediator Dependent", ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=MED_DEEP,
          bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=MED_LIGHT, lw=0.85, alpha=0.92))
ax2D.set_xlim(-2.6, 2.8); ax2D.set_ylim(-2.9, 3.35)
ax2D.set_xlabel("Residualized Frozen Axis1c (Standardized SD)")
ax2D.set_ylabel("Residualized Switch: z(CRSP-MED 2) \u2212 z(t-SNARE)")
ax2D.set_title("D   Composite Dependency Switch Across Both Platforms", loc="left", pad=10)
b2_sw, p2_sw = sw_stats_d["2D"]; b3_sw, p3_sw = sw_stats_d["3D"]
ax2D.legend(handles=[
    Line2D([0], [0], color=MED_RED, ls="-", lw=2.3, marker="o", markerfacecolor=MED_RED, markeredgecolor=INK, markersize=6.4,
           label=f"2D DepMap M2 (\u03b2 = {b2_sw:+.2f}, p = {fmt_p(p2_sw)})"),
    Line2D([0], [0], color=MED_DEEP, ls="--", lw=2.3, marker="s", markerfacecolor="white", markeredgecolor=MED_DEEP, markeredgewidth=1.4, markersize=6.0,
           label=f"3D Sanger PDO M2 (\u03b2 = {b3_sw:+.2f}, p = {fmt_p(p3_sw)})"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.8, loc="upper right")

safe_save(fig2, "Figure2_DualPlatform_CORUM_Switch")
plt.close(fig2)

# ==============================================================================
# 3. RENDER FINAL POLISHED FIGURE 3 (CANONICAL step5a + APPROVED LAYOUT)
# ==============================================================================
fig3 = plt.figure(figsize=(11.4, 8.4), dpi=300)
gs3 = gridspec.GridSpec(2, 2, left=0.10, right=0.975, top=0.945, bottom=0.065, hspace=0.38, wspace=0.48)

mod_rows = [
    ("CRSP-Mediator 2\n(All 10)", c2[MED_ALL].mean(axis=1), c3_sbf[MED_ALL].mean(axis=1), MED_ALL),
    ("CRSP-Mediator 2\n(6 Non-Pan)", c2[MED_NONPAN].mean(axis=1), c3_sbf[MED_NONPAN].mean(axis=1), MED_NONPAN),
    ("TEAD1", c2["TEAD1"], c3_sbf["TEAD1"], ["TEAD1"]),
    ("STX4\u2013SNAP23\n(t-SNARE)", c2[TSNARE].mean(axis=1), c3_sbf[TSNARE].mean(axis=1), TSNARE),
    ("Switch Index\n(MED \u2212 t-SNARE)", sw2_raw, sw3_raw, MED_ALL + TSNARE),
    ("Switch Index\n(NonPan \u2212 t-SNARE)", swnp2_raw, swnp3_raw, MED_NONPAN + TSNARE),
]

# Panel 3A: Stepwise Confounder Stress-Testing
ax3A = fig3.add_subplot(gs3[0, 0])
hm_rows = mod_rows[:5]
col_lbls_3a = ["2D M0\nRaw", "2D M1\n+Drift", "2D M2\n+Drv/MSI", "2D M2\n+CNV", "3D M0\nRaw", "3D M1\n+QC/Drift", "3D M2\n+Drv/MSI", "3D M3\n+CMS"]
b_mat = np.zeros((len(hm_rows), 8)); p_mat = np.ones((len(hm_rows), 8))
for i, (_, y2v, y3v, gl) in enumerate(hm_rows):
    b_mat[i, 0], _, _, p_mat[i, 0], _ = ols_std_ci(y2v, x2_v, None)
    b_mat[i, 1], _, _, p_mat[i, 1], _ = ols_std_ci(y2v, x2_v, cov2_m1)
    b_mat[i, 2], _, _, p_mat[i, 2], _ = ols_std_ci(y2v, x2_v, cov2_m2)
    cn_cov = cov2_m2.loc[cnv_ov].copy(); cn_cov["CNV"] = cnv2.loc[cnv_ov, [g for g in gl if g in cnv2.columns]].mean(axis=1)
    b_mat[i, 3], _, _, p_mat[i, 3], _ = ols_std_ci(y2v.loc[cnv_ov], x2_v.loc[cnv_ov], cn_cov)
    b_mat[i, 4], _, _, p_mat[i, 4], _ = ols_std_ci(y3v, x3_v, None)
    b_mat[i, 5], _, _, p_mat[i, 5], _ = ols_std_ci(y3v, x3_v, cov3_m1)
    b_mat[i, 6], _, _, p_mat[i, 6], _ = ols_std_ci(y3v, x3_v, cov3_m2)
    b_mat[i, 7], _, _, p_mat[i, 7], _ = ols_std_ci(y3v, x3_v, cov3_m3)

im3a = ax3A.imshow(b_mat, cmap=DIV_CMAP.reversed(), vmin=-0.62, vmax=0.62, aspect="auto")
for i in range(len(hm_rows)):
    for j in range(8):
        v, pv = b_mat[i, j], p_mat[i, j]
        tcol = "white" if abs(v) > 0.44 else INK
        ax3A.text(j, i, f"{v:+.2f}\n{star_str(pv)}" if pv < 0.05 else f"{v:+.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color=tcol)
ax3A.set_xticks(np.arange(8)); ax3A.set_xticklabels(col_lbls_3a, fontsize=6.9, fontweight="bold")
ax3A.set_yticks(np.arange(len(hm_rows))); ax3A.set_yticklabels([r[0] for r in hm_rows], fontsize=7.6, fontweight="bold")
ax3A.set_xticks(np.arange(-0.5, 8, 1), minor=True); ax3A.set_yticks(np.arange(-0.5, len(hm_rows), 1), minor=True)
ax3A.grid(which="minor", color="white", lw=1.6); ax3A.tick_params(which="minor", bottom=False, left=False)
ax3A.axvline(3.5, color=INK, lw=1.8)
cb3a = plt.colorbar(im3a, ax=ax3A, fraction=0.036, pad=0.03)
cb3a.set_label("Standardized \u03b2 (Red = InvFront-Associated)", fontsize=7.4, fontweight="bold")
ax3A.set_title("A   Stepwise Confounder Stress-Testing (2D & 3D)", loc="left", pad=10)

# Panel 3B: Non-Parametric 2,000x Bootstrap Stability
ax3B = fig3.add_subplot(gs3[0, 1])
yb3 = np.arange(len(mod_rows))
ax3B.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(mod_rows)):
    if i % 2 == 0: ax3B.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax3B.axvline(0, color=INK, lw=0.95, ls="--", alpha=0.75, zorder=1)

print("\n=== FIGURE 3B CANONICAL 2,000x BOOTSTRAP 95% CI ===")
for i, (nm, y2v, y3v, _) in enumerate(mod_rows):
    nm_c = nm.replace("\n", " ")
    for off, (tag, ys, xs, cv, col, mk) in zip([-0.20, 0.0, 0.20], [
        ("2D_M2", y2v, x2_v, cov2_m2, MED_RED, "o"),
        ("3D_M2", y3v, x3_v, cov3_m2, SNARE_BLUE, "s"),
        ("3D_M3", y3v, x3_v, cov3_m3, VIRIDIAN, "^"),
    ]):
        est, lo, hi = ols_boot_ci(ys, xs, cv, 2000)
        cross = "CROSSES 0" if (lo <= 0 <= hi) else "non-zero"
        print(f"  {nm_c:34s} | {tag}: b={est:+.3f} 95%CI=[{lo:+.3f}, {hi:+.3f}] ({cross})")
        ax3B.plot([lo, hi], [i + off, i + off], color=col, lw=1.65, zorder=3)
        ax3B.plot([lo, lo], [i + off - 0.06, i + off + 0.06], color=col, lw=1.25, zorder=3)
        ax3B.plot([hi, hi], [i + off - 0.06, i + off + 0.06], color=col, lw=1.25, zorder=3)
        ax3B.scatter([est], [i + off], color=col, edgecolor="white", lw=0.6, marker=mk, s=38, zorder=4)

ax3B.set_yticks(yb3); ax3B.set_yticklabels([r[0] for r in mod_rows], fontsize=7.6, fontweight="bold")
ax3B.invert_yaxis(); ax3B.set_xlim(-0.88, 0.72); ax3B.set_ylim(len(mod_rows) + 0.60, -0.55)
ax3B.set_xlabel("Standardized \u03b2 (95% Bootstrap CI, 2,000 Resamples)")
ax3B.set_title("B   Non-Parametric 2,000\u00d7 Bootstrap Stability", loc="left", pad=10)
ax3B.legend(handles=[
    Line2D([0], [0], marker="o", color=MED_RED, markeredgecolor="white", markersize=6.4, label="2D M2 (n=58)"),
    Line2D([0], [0], marker="s", color=SNARE_BLUE, markeredgecolor="white", markersize=6.4, label="3D M2 (n=83)"),
    Line2D([0], [0], marker="^", color=VIRIDIAN, markeredgecolor="white", markersize=6.8, label="3D M3+CMS (n=83)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.2, ncol=3, loc="lower center")

# Panel 3C: 3D Subgroup Consistency (MSS = 68!)
ax3C = fig3.add_subplot(gs3[1, 0])
m_minlib = cov3["is_minLib"] == 1
m_prim   = cov3["is_Meta"] == 0
m_met    = cov3["is_Meta"] == 1
m_mss    = cov3["MSI_H"] == 0
m_cms    = cms_ser.isin(["CMS1", "CMS2", "CMS3", "CMS4"])

strata = [
    (f"All 3D PDOs (n = {len(c3_ids)})", pd.Series(True, index=c3_ids)),
    (f"minLib Library (n = {int(m_minlib.sum())})", m_minlib),
    (f"v1_1 Library (n = {int((~m_minlib).sum())})", ~m_minlib),
    (f"Primary Tumor (n = {int(m_prim.sum())})", m_prim),
    (f"Metastasis (n = {int(m_met.sum())})", m_met),
    (f"MSS Only (n = {int(m_mss.sum())})", m_mss),
    (f"CMS-Classified (n = {int(m_cms.sum())})", m_cms),
]
yc3 = np.arange(len(strata))
ax3C.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(strata)):
    if i % 2 == 0: ax3C.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax3C.axvline(0, color=INK, lw=0.95, ls="--", alpha=0.75, zorder=1)
for i, (_, mask_s) in enumerate(strata):
    ids_s = mask_s[mask_s].index
    for off, (vec, col, mk) in zip([-0.17, 0.0, 0.17], [
        (sw3_raw, MED_RED, "o"),
        (c3_sbf["TEAD1"], TEAD_ORANGE, "D"),
        (c3_sbf[TSNARE].mean(axis=1), SNARE_BLUE, "s"),
    ]):
        rs, ps = sp_pair(x3_v.loc[ids_s], vec.loc[ids_s], min_n=6)
        ax3C.plot([0, rs], [i + off, i + off], color=col, lw=1.55, alpha=0.85, zorder=2)
        ax3C.scatter([rs], [i + off], facecolor=col if ps < 0.05 else "white", edgecolor=INK if ps < 0.05 else col,
                     lw=1.2, marker=mk, s=48 if ps < 0.05 else 38, zorder=4)

ax3C.set_yticks(yc3); ax3C.set_yticklabels([s[0] for s in strata], fontsize=7.6, fontweight="bold")
ax3C.invert_yaxis(); ax3C.set_xlim(-0.72, 0.72); ax3C.set_ylim(len(strata) + 0.65, -0.55)
ax3C.set_xlabel("3D PDO sBF Spearman \u03c1 with Axis1c (Filled = nominal p < 0.05)")
ax3C.set_title("C   3D Subgroup Consistency Across Libraries & Clinical Strata", loc="left", pad=10)
ax3C.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor=MED_RED, markeredgecolor=INK, markersize=6.6, label="Switch (MED\u2212t-SNARE)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAD_ORANGE, markeredgecolor=INK, markersize=6.1, label="TEAD1"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=SNARE_BLUE, markeredgecolor=INK, markersize=6.3, label="STX4\u2013SNAP23"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.2, ncol=3, loc="lower center", columnspacing=0.9, handletextpad=0.35)

# Panel 3D: Residual Co-Dependency Between Front-Pole Modules (Canonical step5a raw-resid Spearman)
ax3D = fig3.add_subplot(gs3[1, 1])
orth_names = ["CRSP-MED\n(All 10)", "CRSP-MED\n(6 Non-Pan)", "TEAD1", "STX4\u2013\nSNAP23"]
def resid_raw_spearman(df_sc, cov_df):
    cols = [c for c in cov_df.columns if cov_df[c].nunique(dropna=True) > 1]
    res_map = {}
    for k, s in df_sc.items():
        sub = pd.DataFrame({"y": pd.to_numeric(s, errors="coerce")}).join(
            cov_df[cols].apply(pd.to_numeric, errors="coerce")
        ).dropna()
        Z = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in cols])
        y = sub["y"].to_numpy(float)
        r_vec = pd.Series(y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0], index=sub.index)
        res_map[k] = r_vec.reindex(df_sc.index)
    return pd.DataFrame(res_map, index=df_sc.index).corr(method="spearman")

res2_o = resid_raw_spearman(pd.DataFrame({"m10": c2[MED_ALL].mean(axis=1), "m6": c2[MED_NONPAN].mean(axis=1), "td": c2["TEAD1"], "sn": c2[TSNARE].mean(axis=1)}, index=c2_ids), cov2_m1)
res3_o = resid_raw_spearman(pd.DataFrame({"m10": c3_sbf[MED_ALL].mean(axis=1), "m6": c3_sbf[MED_NONPAN].mean(axis=1), "td": c3_sbf["TEAD1"], "sn": c3_sbf[TSNARE].mean(axis=1)}, index=c3_ids), cov3_m1)

mat_tri = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        if i > j: mat_tri[i, j] = res2_o.iloc[i, j]
        elif i < j: mat_tri[i, j] = res3_o.iloc[i, j]
im3d = ax3D.imshow(mat_tri, cmap=DIV_CMAP, vmin=-0.90, vmax=0.90)
for i in range(4):
    for j in range(4):
        if i == j:
            ax3D.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F2F4F4", edgecolor="white", lw=2.0, zorder=3))
            ax3D.text(j, i, orth_names[i], ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=4)
        else:
            v = mat_tri[i, j]; tag = "(2D)" if i > j else "(3D)"
            tcol = "white" if abs(v) > 0.55 else INK
            ax3D.text(j, i, f"{v:+.2f}\n{tag}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=tcol)
ax3D.set_xticks(np.arange(4)); ax3D.set_xticklabels(orth_names, fontsize=7.4, fontweight="bold")
ax3D.set_yticks(np.arange(4)); ax3D.set_yticklabels(orth_names, fontsize=7.4, fontweight="bold")
ax3D.set_xticks(np.arange(-0.5, 4, 1), minor=True); ax3D.set_yticks(np.arange(-0.5, 4, 1), minor=True)
ax3D.grid(which="minor", color="white", lw=2.0); ax3D.tick_params(which="minor", bottom=False, left=False)
cb3d = plt.colorbar(im3d, ax=ax3D, fraction=0.046, pad=0.04)
cb3d.set_label("Residual Co-Dependency \u03c1", fontsize=7.5, fontweight="bold")
ax3D.set_title("D   Residual Co-Dependency Between Front-Pole Modules (2D | 3D)", loc="left", pad=10)

safe_save(fig3, "Figure3_Confound_Robustness_Subgroups")
plt.close(fig3)
print(f"\nSynced Figure 2 & Rendered Canonical Figure 3 cleanly in {time.time()-t0:.1f}s.")
