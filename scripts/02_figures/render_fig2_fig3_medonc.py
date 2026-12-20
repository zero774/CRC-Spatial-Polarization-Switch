"""Render Figures 2 & 3 (Medical Oncology v2) with lowercase labels, FWL Fig 2d, zero OOB, and readable 174mm fonts."""
import io, json, sys, time, zipfile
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

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.8,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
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
REV_DIR = BASE / "09_Medical_Oncology_Revision"
SCR_DIR = REV_DIR / "scripts"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"

MED_ALL = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]
MED_NONPAN = ["MED15", "MED16", "MED18", "MED23", "MED24", "MED7"]
TSNARE = ["STX4", "SNAP23"]
SNARE_731 = ["STX4", "SNAP23", "VAMP2"]
DRIVERS = ["KRAS", "BRAF", "APC", "TP53", "SMAD4"]

zscore = lambda s: (s - s.mean()) / s.std()
star_str = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))

def fmt_p(p):
    if p < 1e-4: return f"{p:.1e}"
    if p < 0.001: return f"{p:.4f}"
    return f"{p:.3f}"

def partial_sp_raw(y, x, cov_df):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(
        cov_df.apply(pd.to_numeric, errors="coerce")
    ).dropna()
    n = len(df)
    cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    ry, rx = stats.rankdata(df["y"].to_numpy(float)), stats.rankdata(df["x"].to_numpy(float))
    Z = np.column_stack([np.ones(n)] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((n, 1))
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(n - len(cols) - 2, 1)
    return float(r), float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r**2, 1e-15))), df=dof))

def ols_std_ci(y, x, cov_df=None):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")})
    cols = []
    if cov_df is not None and not cov_df.empty:
        df = df.join(cov_df.apply(pd.to_numeric, errors="coerce")).dropna()
        cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    else:
        df = df.dropna()
    n = len(df)
    yv, xv = zscore(df["y"]).to_numpy(float), zscore(df["x"]).to_numpy(float)
    X = np.column_stack([np.ones(n), xv, df[cols].to_numpy(float)]) if cols else np.column_stack([np.ones(n), xv])
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    res = yv - X @ b; dof = max(n - X.shape[1], 1)
    se = np.sqrt(max(float(((res @ res) / dof) * np.linalg.pinv(X.T @ X)[1, 1]), 1e-18))
    tcrit = float(stats.t.ppf(0.975, df=dof))
    b1 = float(b[1]); p1 = float(2.0 * stats.t.sf(abs(b1 / se), df=dof))
    return b1, b1 - tcrit * se, b1 + tcrit * se, p1, n

def ols_boot_ci(y, x, cov_df, n_boot=2000):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(
        cov_df.apply(pd.to_numeric, errors="coerce")
    ).dropna()
    n = len(df)
    cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    yv, xv = zscore(df["y"]).to_numpy(float), zscore(df["x"]).to_numpy(float)
    X = np.column_stack([np.ones(n), xv, df[cols].to_numpy(float)]) if cols else np.column_stack([np.ones(n), xv])
    b_obs = float(np.linalg.lstsq(X, yv, rcond=None)[0][1])
    bs = np.empty(n_boot, dtype=float)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bs[bi] = np.linalg.lstsq(X[idx], yv[idx], rcond=None)[0][1]
    return b_obs, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def fwl_resid_pair(y, x, cov_df):
    """Frisch-Waugh-Lovell residuals of standardized y and x so OLS slope == exact M2 beta."""
    df = pd.DataFrame({"y": y, "x": x}).join(cov_df).dropna()
    cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    Z = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((len(df), 1))
    ys = zscore(df["y"]).to_numpy(float)
    xs = zscore(df["x"]).to_numpy(float)
    ey = ys - Z @ np.linalg.lstsq(Z, ys, rcond=None)[0]
    ex = xs - Z @ np.linalg.lstsq(Z, xs, rcond=None)[0]
    return ex, ey

def plot_reg_ci_styled(ax, xv, yv, color, ls="-", lw=2.3, ci_alpha=0.14):
    x_arr, y_arr = np.asarray(xv, float), np.asarray(yv, float)
    sl, ic = np.polyfit(x_arr, y_arr, 1)
    xg = np.linspace(x_arr.min() - 0.05, x_arr.max() + 0.05, 160)
    yg = sl * xg + ic
    n = len(x_arr)
    s_err = np.sqrt(np.sum((y_arr - (sl * x_arr + ic))**2) / (n - 2))
    ci = stats.t.ppf(0.975, df=n - 2) * s_err * np.sqrt(1.0 / n + (xg - x_arr.mean())**2 / np.sum((x_arr - x_arr.mean())**2))
    ax.fill_between(xg, yg - ci, yg + ci, color=color, alpha=ci_alpha, lw=0, zorder=2)
    ax.plot(xg, yg, color=color, ls=ls, lw=lw, zorder=5)
    return float(sl)

def sp_pair(a, b, min_n=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n: return np.nan, np.nan
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p)

# 1. Load canonical data
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
c2_ids, c3_ids = ax2.index.tolist(), ax3.index.tolist()
x2_v, x3_v = ax2["Axis1c_InvT2_minus_PureStem"], ax3["Axis1c_InvT2_minus_PureStem"]
corum_res = pd.read_csv(OUT_DIR / "step8b_stage1_5_corum_final_audit.csv")

c2_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in c2_raw.columns else c2_raw.columns[0]
c2 = c2_raw[c2_raw[id_c].isin(c2_ids)].set_index(id_c).reindex(c2_ids)
c2.columns = [c.split(" (")[0].strip() for c in c2.columns]; c2 = c2.loc[:, ~c2.columns.duplicated()]

cnv_raw = pd.read_csv(DEPMAP_DIR / "PortalOmicsCNGeneLog2.csv", low_memory=False)
id_cn = "ModelID" if "ModelID" in cnv_raw.columns else cnv_raw.columns[0]
cnv2 = cnv_raw[cnv_raw[id_cn].isin(c2_ids)].set_index(id_cn)
cnv2.columns = [c.split(" (")[0].strip() for c in cnv2.columns]; cnv2 = cnv2.loc[:, ~cnv2.columns.duplicated()]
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

pdo_meta = pd.read_csv(PDO_META_FP)
pdo_meta["Organoid_ID"] = pdo_meta["Organoid_ID"].astype(str).str.strip()
pdo_meta["Sanger_ID"] = pdo_meta["Sanger_ID"].astype(str).str.strip()
m3 = pdo_meta[pdo_meta["Sanger_ID"].isin(c3_ids)].drop_duplicates("Sanger_ID").set_index("Sanger_ID").reindex(c3_ids)
org_to_sanger = m3.reset_index().set_index("Organoid_ID")["Sanger_ID"].to_dict()

def read_zip_excel(zf, xlsx_name, sheet_name):
    wb = openpyxl.load_workbook(io.BytesIO(zf.read(xlsx_name)), read_only=True, data_only=True)
    ws = wb[sheet_name]; it = ws.iter_rows(values_only=True)
    hdr = [str(x).strip() if x is not None else "" for x in next(it)]
    rows = [r for r in it if any(v is not None for v in r)]
    wb.close(); return pd.DataFrame(rows, columns=hdr)

with zipfile.ZipFile(NATURE_ZIP_FP, "r") as zf:
    s3_drv = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "genomic_driver_events")
    s3_cms = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "CMS_CRIS_subtypes")
    s3_wgs = read_zip_excel(zf, "supplementary_table_3_revision.xlsx", "data_obtained_from_WGS")

cov3 = pd.DataFrame(index=c3_ids)
cov3["Prolif"] = ax3["Prolif_RankZ"]; cov3["PanEss_sBF"] = c3_sbf[pan_genes].mean(axis=1)
cov3["AUC_ROC"] = pd.to_numeric(m3["QC_AUROC_min"], errors="coerce")
cov3["is_minLib"] = m3["Screen_libraries"].astype(str).str.contains("minLib", case=False, na=False).astype(float)
cov3["is_Meta"] = m3["Source_type"].astype(str).str.contains("Meta", case=False, na=False).astype(float)
wgs_tmp = s3_wgs[s3_wgs["model"].astype(str).str.contains("organoid", case=False, na=False)].copy()
wgs_tmp["SID"] = wgs_tmp["sanger_ID"].astype(str).str.strip()
cov3["MSI_H"] = wgs_tmp.drop_duplicates("SID").set_index("SID").reindex(c3_ids)["msStatus"].astype(str).str.contains("MSI|High|Instab", case=False, na=False).astype(float)
d_tmp = s3_drv.copy(); d_tmp["SID"] = d_tmp["sanger_ID"].astype(str).str.strip()
for g in DRIVERS:
    hits = set(d_tmp.loc[d_tmp["gene"].astype(str).str.strip() == g, "SID"])
    cov3[f"mut_{g}"] = [1.0 if s in hits else 0.0 for s in c3_ids]
cms_tmp = s3_cms.copy(); cms_tmp["SID"] = cms_tmp["sample_ID"].astype(str).str.strip().map(lambda x: org_to_sanger.get(x, x))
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

ONLY_FIG = sys.argv[sys.argv.index("--only") + 1].lower() if "--only" in sys.argv and sys.argv.index("--only") + 1 < len(sys.argv) else "all"
audit_rows = []

# ==============================================================================
# FIGURE 2 (v2: 9.6 in wide, lowercase a-d, Fig 2a x->0.63, Fig 2d FWL zero OOB)
# ==============================================================================
fig2 = plt.figure(figsize=(9.6, 8.2), dpi=300)
gs2 = gridspec.GridSpec(2, 2, left=0.095, right=0.98, top=0.945, bottom=0.06, hspace=0.48, wspace=0.28)

ax2a = fig2.add_subplot(gs2[0, 0])
hits_mask = (np.sign(corum_res["r2"]) == np.sign(corum_res["r3s"])) & (corum_res["p2"] < 0.05) & (corum_res["p3s"] < 0.05)
inv_hits = corum_res[hits_mask & (corum_res["r2"] < 0)]
stm_hits = corum_res[hits_mask & (corum_res["r2"] > 0)]
bg_c = corum_res[~hits_mask]

xlim_2a = (-0.46, 0.63); ylim_2a = (-0.48, 0.62)
oob_2a = int(((corum_res["r2"] < xlim_2a[0]) | (corum_res["r2"] > xlim_2a[1]) | (corum_res["r3s"] < ylim_2a[0]) | (corum_res["r3s"] > ylim_2a[1])).sum())
audit_rows.append({"panel": "Fig. 2a (747 CORUM)", "source_n": len(corum_res), "plotted_n": len(corum_res), "visible_n": len(corum_res) - oob_2a, "oob_n": oob_2a})

ax2a.fill_between([xlim_2a[0], 0.0], ylim_2a[0], 0.0, color="#FEF2F2", alpha=0.80, zorder=0)
ax2a.fill_between([0.0, xlim_2a[1]], 0.0, ylim_2a[1], color="#EFF6FF", alpha=0.80, zorder=0)
ax2a.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax2a.axhline(0, color=INK, lw=0.85, ls="--", alpha=0.55, zorder=1)
ax2a.axvline(0, color=INK, lw=0.85, ls="--", alpha=0.55, zorder=1)
ax2a.scatter(bg_c["r2"], bg_c["r3s"], s=13, color=BG_GRAY, alpha=0.60, edgecolors="none", zorder=2)
ax2a.scatter(inv_hits[inv_hits["id"] != 910]["r2"], inv_hits[inv_hits["id"] != 910]["r3s"], s=58, color=MED_RED, edgecolors="white", lw=0.9, zorder=4)
ax2a.scatter(stm_hits[stm_hits["id"] != 731]["r2"], stm_hits[stm_hits["id"] != 731]["r3s"], s=52, color=SNARE_BLUE, edgecolors="white", lw=0.85, zorder=4)
lead_med = corum_res[corum_res["id"] == 910]; lead_snr = corum_res[corum_res["id"] == 731]
ax2a.scatter(lead_med["r2"], lead_med["r3s"], s=250, color=MED_RED, alpha=0.22, edgecolors="none", zorder=4)
ax2a.scatter(lead_med["r2"], lead_med["r3s"], s=84, color=MED_RED, edgecolors=INK, lw=1.1, zorder=6)
ax2a.scatter(lead_snr["r2"], lead_snr["r3s"], s=250, color=SNARE_BLUE, alpha=0.22, edgecolors="none", zorder=4)
ax2a.scatter(lead_snr["r2"], lead_snr["r3s"], s=84, color=SNARE_BLUE, edgecolors=INK, lw=1.1, zorder=6)

for cid, (lbl, (tx, ty), ha, col, bold) in {
    910: ("CRSP-Mediator 2 (ID 910)\nr_pool = \u22120.314, q_BH-FZ = 0.069", (-0.44, -0.41), "left", MED_DEEP, True),
    232: ("ARC (ID 232)", (-0.44, -0.10), "left", MED_RED, False),
    731: ("SNARE (ID 731)\nr_pool = +0.327, q_BH-FZ = 0.069", (0.61, 0.44), "right", SNARE_DEEP, True),
    730: ("SNARE (ID 730)", (0.20, 0.14), "left", SNARE_BLUE, False),
    162: ("COG (ID 162)", (0.03, 0.34), "left", SNARE_BLUE, False),
}.items():
    r = corum_res[corum_res["id"] == cid].iloc[0]
    ax2a.annotate(lbl, (r["r2"], r["r3s"]), xytext=(tx, ty), fontsize=7.6 if bold else 7.4,
                  fontweight="bold" if bold else "normal", color=col, ha=ha, va="center",
                  arrowprops=dict(arrowstyle="-", lw=0.85 if bold else 0.7, color=col if bold else SLATE, shrinkA=1, shrinkB=5))

ax2a.text(0.025, 0.97, "N = 747 CORUM 5.3\n2D n = 58 | 3D n = 83\nq_BH-FZ = 0.069\nq_BH-Stouffer = 0.074",
          transform=ax2a.transAxes, va="top", ha="left", fontsize=7.0, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D5D8DC", alpha=0.96))
ax2a.set_xlim(*xlim_2a); ax2a.set_ylim(*ylim_2a)
ax2a.set_xlabel("2D DepMap Chronos Partial \u03c1 (Model M1)")
ax2a.set_ylabel("3D Sanger PDO \u2212sBF Partial \u03c1 (Model M1)")
ax2a.set_title("a   Systematic Screen of 747 CORUM 5.3 Complexes", loc="left", pad=10)
ax2a.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor=MED_RED, markeredgecolor=INK, markersize=6.8, label="Both platforms P < 0.05, negative (n = 2)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=SNARE_BLUE, markeredgecolor=INK, markersize=6.8, label="Both platforms P < 0.05, positive (n = 7)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BG_GRAY, markeredgecolor="none", markersize=5.4, label="Other CORUM 5.3 complexes (n = 738)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.3, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))

# Panel b
ax2b = fig2.add_subplot(gs2[0, 1])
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
ax2b.axvspan(-0.50, 0.0, color="#FEF5F5", alpha=0.75, zorder=0)
ax2b.axvspan(0.0, 0.52, color="#F2F8FD", alpha=0.75, zorder=0)
ax2b.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
ax2b.axvline(0, color=INK, lw=1.0, ls="--", alpha=0.75, zorder=1)
ax2b.axhline(len(med_order) - 0.12, color="#95A5A6", lw=0.95, ls=":", zorder=1)
ax2b.text(-0.24, -0.95, "\u2190 InvFront-associated", ha="center", va="center", fontsize=8.0, fontweight="bold", color=MED_DEEP)
ax2b.text(0.25, -0.95, "StemCore-associated \u2192", ha="center", va="center", fontsize=8.0, fontweight="bold", color=SNARE_DEEP)

for yi, (lbl, grp, r2_g, p2_g, r3_g, p3_g) in zip(y_all, rows_b):
    is_med = (grp == "MED")
    col, deep, lgt = (MED_RED, MED_DEEP, MED_LIGHT) if is_med else (SNARE_BLUE, SNARE_DEEP, SNARE_LIGHT)
    ax2b.plot([0, 0.5 * (r2_g + r3_g)], [yi, yi], color=lgt, lw=1.6, alpha=0.75, zorder=2)
    ax2b.plot([r2_g, r3_g], [yi, yi], color=lgt, lw=4.8, solid_capstyle="round", zorder=2)
    ax2b.plot([r2_g, r3_g], [yi, yi], color=col, lw=1.5, zorder=3)
    ax2b.scatter([r2_g], [yi], s=60, marker="o", facecolor=col, edgecolor=INK, lw=0.9, zorder=5)
    ax2b.scatter([r3_g], [yi], s=56, marker="s", facecolor="white", edgecolor=deep, lw=1.8, zorder=6)

ax2b.text(0.49, 0.25, "CRSP-Mediator 2\n(10 subunits)", ha="right", va="top", fontsize=7.8, fontweight="bold", color=MED_DEEP,
          bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=MED_LIGHT, lw=0.85, alpha=0.92))
ax2b.text(-0.47, y_snr[0] - 0.15, "SNARE (ID 731)\n(VAMP2-containing)", ha="left", va="top", fontsize=7.8, fontweight="bold", color=SNARE_DEEP,
          bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=SNARE_LIGHT, lw=0.85, alpha=0.92))
ax2b.set_yticks(y_all); ax2b.set_yticklabels([r[0] for r in rows_b], fontweight="bold", fontsize=8.0)
for tlbl, r_item in zip(ax2b.get_yticklabels(), rows_b):
    tlbl.set_color(MED_DEEP if r_item[1] == "MED" else SNARE_DEEP)
ax2b.invert_yaxis(); ax2b.set_xlim(-0.49, 0.51); ax2b.set_ylim(y_all[-1] + 2.85, -1.50)
ax2b.set_xlabel("Model M1 Partial Spearman \u03c1 (2D Chronos / 3D \u2212sBF; \u2020 = Non-Pan)")
ax2b.set_title("b   Subunit-Level Dependencies: Mediator vs. SNARE", loc="left", pad=10)
ax2b.legend(handles=[
    Patch(facecolor=MED_RED, edgecolor=MED_DEEP, label="Mediator subunits"),
    Patch(facecolor=SNARE_BLUE, edgecolor=SNARE_DEEP, label="SNARE subunits"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, markeredgecolor=INK, markersize=6.6, label="2D DepMap (n=58)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.6, markersize=6.2, label="3D PDO \u2212sBF (n=83)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.6, ncol=2, loc="lower center", columnspacing=1.2, handletextpad=0.5, borderpad=0.4)

# Panel c
ax2c = fig2.add_subplot(gs2[1, 0])
poles_c = [
    ("CRSP-Mediator 2\n(All 10, ID 910)", c2[MED_ALL].mean(axis=1), c3_sbf[MED_ALL].mean(axis=1), MED_RED),
    ("CRSP-Mediator 2\n(6 Non-Pan)", c2[MED_NONPAN].mean(axis=1), c3_sbf[MED_NONPAN].mean(axis=1), MED_RED),
    ("TEAD1\n(Orthogonal)", c2["TEAD1"], c3_sbf["TEAD1"], TEAD_ORANGE),
    ("STX4\u2013SNAP23\n(t-SNARE, ID 805)", c2[TSNARE].mean(axis=1), c3_sbf[TSNARE].mean(axis=1), SNARE_BLUE),
    ("Switch Index\n(MED \u2212 t-SNARE)", sw2_raw, sw3_raw, MED_DEEP),
]
yc = np.arange(len(poles_c))
ax2c.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(poles_c)):
    if i == len(poles_c) - 1: ax2c.axhspan(i - 0.45, i + 0.45, color="#FDEDEC", alpha=0.55, zorder=0)
    elif i % 2 == 0: ax2c.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax2c.axvline(0.0, color=INK, lw=1.0, ls="--", alpha=0.75, zorder=1)
ax2c.axhline(len(poles_c) - 1.5, color="#95A5A6", lw=0.85, ls=":", zorder=1)

sw_stats_d = {}
for i, (name_p, y2v, y3v, col) in enumerate(poles_c):
    b2, lo2, hi2, p2, _ = ols_std_ci(y2v, x2_v, cov2_m2)
    b3, lo3, hi3, p3, _ = ols_std_ci(y3v, x3_v, cov3_m2)
    if "Switch" in name_p:
        sw_stats_d["2D"] = (b2, p2); sw_stats_d["3D"] = (b3, p3)
    y_u, y_d = i - 0.16, i + 0.16
    ax2c.plot([lo2, hi2], [y_u, y_u], color=col, lw=1.9, zorder=3)
    ax2c.scatter([b2], [y_u], s=52, marker="o", facecolor=col, edgecolor=INK, lw=0.85, zorder=5)
    ax2c.text(0.84, y_u, f"2D: {b2:+.2f} [{lo2:+.2f}, {hi2:+.2f}] P={fmt_p(p2)}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)
    ax2c.plot([lo3, hi3], [y_d, y_d], color=col, lw=1.65, alpha=0.80, zorder=3)
    ax2c.scatter([b3], [y_d], s=48, marker="s", facecolor="white", edgecolor=col, lw=1.7, zorder=5)
    ax2c.text(0.84, y_d, f"3D: {b3:+.2f} [{lo3:+.2f}, {hi3:+.2f}] P={fmt_p(p3)}", va="center", ha="left", fontsize=7.5, fontweight="normal", color=SLATE)

ax2c.text(0.84, -0.78, "Platform: \u03b2 [95% CI]       P-value", va="center", ha="left", fontsize=7.8, fontweight="bold", color=INK)
ax2c.set_yticks(yc); ax2c.set_yticklabels([p[0] for p in poles_c], fontweight="bold", fontsize=7.9)
for tlbl, (_, _, _, col) in zip(ax2c.get_yticklabels(), poles_c): tlbl.set_color(col)
ax2c.invert_yaxis(); ax2c.set_xlim(-0.88, 2.38); ax2c.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8]); ax2c.set_ylim(len(poles_c) + 0.56, -1.05)
ax2c.set_xlabel("Multivariable Standardized \u03b2 (95% CI, Model M2)")
ax2c.set_title("c   Multivariable Effect-Size Forest Plot (Model M2)", loc="left", pad=10)
ax2c.legend(handles=[
    Line2D([0], [0], marker="o", color=SLATE, markerfacecolor=SLATE, markeredgecolor=INK, lw=1.8, markersize=6.4, label="2D M2 (n = 58)"),
    Line2D([0], [0], marker="s", color=SLATE, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.6, lw=1.6, markersize=6.0, label="3D M2 (n = 83)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.6, ncol=2, loc="lower left")

# Panel d (FWL residuals -> exact M2 beta slopes + ZERO OOB!)
ax2d = fig2.add_subplot(gs2[1, 1])
ex2_r, ey2_r = fwl_resid_pair(sw2_raw, x2_v, cov2_m2)
ex3_r, ey3_r = fwl_resid_pair(sw3_raw, x3_v, cov3_m2)
xmin_d = min(ex2_r.min(), ex3_r.min()) - 0.25
xmax_d = max(ex2_r.max(), ex3_r.max()) + 0.25
ymin_d = min(ey2_r.min(), ey3_r.min()) - 0.35
ymax_d = max(ey2_r.max(), ey3_r.max()) + 0.65

oob_2d_2 = int(((ex2_r < xmin_d) | (ex2_r > xmax_d) | (ey2_r < ymin_d) | (ey2_r > ymax_d)).sum())
oob_2d_3 = int(((ex3_r < xmin_d) | (ex3_r > xmax_d) | (ey3_r < ymin_d) | (ey3_r > ymax_d)).sum())
audit_rows.append({"panel": "Fig. 2d (2D Switch)", "source_n": len(ex2_r), "plotted_n": len(ex2_r), "visible_n": len(ex2_r) - oob_2d_2, "oob_n": oob_2d_2})
audit_rows.append({"panel": "Fig. 2d (3D Switch)", "source_n": len(ex3_r), "plotted_n": len(ex3_r), "visible_n": len(ex3_r) - oob_2d_3, "oob_n": oob_2d_3})

ax2d.fill_between([0.0, xmax_d], ymin_d, 0.0, color="#FEF2F2", alpha=0.65, zorder=0)
ax2d.fill_between([xmin_d, 0.0], 0.0, ymax_d, color="#EFF6FF", alpha=0.65, zorder=0)
ax2d.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax2d.axhline(0, color=SLATE, lw=0.85, ls=":", zorder=1); ax2d.axvline(0, color=SLATE, lw=0.85, ls=":", zorder=1)
sl2_chk = plot_reg_ci_styled(ax2d, ex2_r, ey2_r, MED_RED, ls="-", lw=2.3, ci_alpha=0.14)
sl3_chk = plot_reg_ci_styled(ax2d, ex3_r, ey3_r, MED_DEEP, ls="--", lw=2.2, ci_alpha=0.09)
ax2d.scatter(ex2_r, ey2_r, s=38, marker="o", facecolor=MED_RED, edgecolor=INK, lw=0.65, alpha=0.88, zorder=4)
ax2d.scatter(ex3_r, ey3_r, s=34, marker="s", facecolor="white", edgecolor=MED_DEEP, lw=1.35, alpha=0.92, zorder=3)
ax2d.set_xlim(xmin_d, xmax_d); ax2d.set_ylim(ymin_d, ymax_d)
ax2d.text(0.03, 0.04, "StemCore State\n\u2191 t-SNARE dependency", transform=ax2d.transAxes, ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=SNARE_DEEP,
          bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=SNARE_LIGHT, lw=0.85, alpha=0.92))
ax2d.text(0.97, 0.04, "InvFront State\n\u2191 Mediator dependency", transform=ax2d.transAxes, ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=MED_DEEP,
          bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=MED_LIGHT, lw=0.85, alpha=0.92))
ax2d.set_xlabel("M2-Residualized Standardized Axis1c (FWL)")
ax2d.set_ylabel("M2-Residualized Switch Index (FWL)")
ax2d.set_title("d   Added-Variable Plot of Composite Switch (M2)", loc="left", pad=10)
b2_sw, p2_sw = sw_stats_d["2D"]; b3_sw, p3_sw = sw_stats_d["3D"]
ax2d.legend(handles=[
    Line2D([0], [0], color=MED_RED, ls="-", lw=2.2, marker="o", markerfacecolor=MED_RED, markeredgecolor=INK, markersize=6.2,
           label=f"2D M2 (n=58, \u03b2={b2_sw:+.2f}, P={fmt_p(p2_sw)})"),
    Line2D([0], [0], color=MED_DEEP, ls="--", lw=2.2, marker="s", markerfacecolor="white", markeredgecolor=MED_DEEP, markeredgewidth=1.4, markersize=5.8,
           label=f"3D M2 (n=83, \u03b2={b3_sw:+.2f}, P={fmt_p(p3_sw)})"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.6, loc="upper right")
print(f"  [Fig 2d FWL Slope Verification] 2D slope={sl2_chk:+.4f} (M2 beta={b2_sw:+.4f}) | 3D slope={sl3_chk:+.4f} (M2 beta={b3_sw:+.4f})")

if ONLY_FIG in ("all", "fig2"):
    for ext in ["pdf", "png"]:
        fig2.savefig(REV_DIR / f"Figure2_DualPlatform_CORUM_Switch_v2.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig2)

# ==============================================================================
# FIGURE 3 (v2: 9.6 in wide, lowercase a-d, Fig 3b OLS label fixed)
# ==============================================================================
fig3 = plt.figure(figsize=(9.6, 8.0), dpi=300)
gs3 = gridspec.GridSpec(2, 2, left=0.11, right=0.975, top=0.945, bottom=0.065, hspace=0.50, wspace=0.46, width_ratios=[1.14, 1.0])

mod_rows = [
    ("CRSP-Mediator 2\n(All 10)", c2[MED_ALL].mean(axis=1), c3_sbf[MED_ALL].mean(axis=1), MED_ALL),
    ("CRSP-Mediator 2\n(6 Non-Pan)", c2[MED_NONPAN].mean(axis=1), c3_sbf[MED_NONPAN].mean(axis=1), MED_NONPAN),
    ("TEAD1", c2["TEAD1"], c3_sbf["TEAD1"], ["TEAD1"]),
    ("STX4\u2013SNAP23\n(t-SNARE)", c2[TSNARE].mean(axis=1), c3_sbf[TSNARE].mean(axis=1), TSNARE),
    ("Switch Index\n(MED \u2212 t-SNARE)", sw2_raw, sw3_raw, MED_ALL + TSNARE),
    ("Switch Index\n(NonPan \u2212 t-SNARE)", swnp2_raw, swnp3_raw, MED_NONPAN + TSNARE),
]

ax3a = fig3.add_subplot(gs3[0, 0])
hm_rows = mod_rows[:5]
col_lbls_3a = ["2D M0\nRaw", "2D M1\n+Drift", "2D M2\n+Drv/MSI", "2D M2\n+CNV", "3D M0\nRaw", "3D M1\n+QC/Drf", "3D M2\n+Drv/MSI", "3D M3\n+CMS"]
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

im3a = ax3a.imshow(b_mat, cmap=DIV_CMAP.reversed(), vmin=-0.62, vmax=0.62, aspect="auto")
for i in range(len(hm_rows)):
    for j in range(8):
        v, pv = b_mat[i, j], p_mat[i, j]
        ax3a.text(j, i, f"{v:+.2f}\n{star_str(pv)}" if pv < 0.05 else f"{v:+.2f}", ha="center", va="center",
                  fontsize=7.3, fontweight="bold", color="white" if abs(v) > 0.44 else INK)
ax3a.set_xticks(np.arange(8)); ax3a.set_xticklabels(col_lbls_3a, fontsize=7.2, fontweight="bold", rotation=28, ha="right", rotation_mode="anchor")
ax3a.set_yticks(np.arange(len(hm_rows))); ax3a.set_yticklabels([r[0] for r in hm_rows], fontsize=8.0, fontweight="bold")
ax3a.set_xticks(np.arange(-0.5, 8, 1), minor=True); ax3a.set_yticks(np.arange(-0.5, len(hm_rows), 1), minor=True)
ax3a.grid(which="minor", color="white", lw=1.6); ax3a.tick_params(which="minor", bottom=False, left=False)
ax3a.axvline(3.5, color=INK, lw=1.8)
cb3a = plt.colorbar(im3a, ax=ax3a, fraction=0.040, pad=0.03)
cb3a.set_label("Standardized \u03b2", fontsize=8.0, fontweight="bold")
ax3a.set_title("a   Stepwise Confounder Stress-Testing (2D & 3D)", loc="left", pad=10)

# Load exact Table S3a bootstrap CIs from ESM_1.xlsx (zero live bootstrap re-runs)
_wb_esm = openpyxl.load_workbook(REV_DIR / "ESM_1.xlsx", data_only=True)
_ws_s3 = _wb_esm["Table_S3_Confounders_Robust"]
_s3_hdr = [str(_ws_s3.cell(4, c).value).strip() for c in range(1, _ws_s3.max_column + 1)]
_s3_idx = {h: i + 1 for i, h in enumerate(_s3_hdr)}
s3a_lookup = {}
for _r in range(5, 60):
    _mod = _ws_s3.cell(_r, _s3_idx["Module"]).value
    _mdl = _ws_s3.cell(_r, _s3_idx["Model"]).value
    if _mod is None or _mdl is None:
        continue
    _b = _ws_s3.cell(_r, _s3_idx["beta"]).value
    _lo = _ws_s3.cell(_r, _s3_idx["Boot2000_95CI_Lo"]).value
    _hi = _ws_s3.cell(_r, _s3_idx["Boot2000_95CI_Hi"]).value
    if _b is not None and _lo is not None and _hi is not None:
        s3a_lookup[(str(_mod).strip(), str(_mdl).strip())] = (float(_b), float(_lo), float(_hi))
_wb_esm.close()

_s3a_mod_names = [
    "CRSP-Mediator 2 (All 10)",
    "CRSP-Mediator 2 (6 Non-Pan: MED15/16/18/23/24/7)",
    "TEAD1 (Orthogonal)",
    "STX4-SNAP23 (t-SNARE, ID 805)",
    "Switch Index (MED All10 - t-SNARE)",
    "Switch Index (MED NonPan6 - t-SNARE)",
]
_s3a_mdl_keys = [
    ("2D M2 (+5 Drivers, WRN-MSI)", MED_RED, "o"),
    ("3D M2 (+Meta, WGS 5 Drivers, WGS MSI)", SNARE_BLUE, "s"),
    ("3D M3+CMS Primary (n=83; Unclassified Ref)", VIRIDIAN, "^"),
]

ax3b = fig3.add_subplot(gs3[0, 1])
yb3 = np.arange(len(mod_rows))
ax3b.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(mod_rows)):
    if i % 2 == 0: ax3b.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax3b.axvline(0, color=INK, lw=0.95, ls="--", alpha=0.75, zorder=1)
for i, mod_key in enumerate(_s3a_mod_names):
    for off, (mdl_key, col, mk) in zip([-0.20, 0.0, 0.20], _s3a_mdl_keys):
        est, lo, hi = s3a_lookup[(mod_key, mdl_key)]
        ax3b.plot([lo, hi], [i + off, i + off], color=col, lw=1.65, zorder=3)
        ax3b.scatter([est], [i + off], color=col, edgecolor="white", lw=0.6, marker=mk, s=40, zorder=4)
ax3b.set_yticks(yb3); ax3b.set_yticklabels([r[0] for r in mod_rows], fontsize=8.0, fontweight="bold")
ax3b.invert_yaxis(); ax3b.set_xlim(-0.88, 0.72); ax3b.set_ylim(len(mod_rows) + 0.60, -0.55)
ax3b.set_xlabel("OLS Standardized \u03b2 (2,000\u00d7 Bootstrap 95% CI)")
ax3b.set_title("b   OLS Estimates & 2,000\u00d7 Bootstrap 95% CI", loc="left", pad=10)
ax3b.legend(handles=[
    Line2D([0], [0], marker="o", color=MED_RED, markeredgecolor="white", markersize=6.4, label="2D M2 (n=58)"),
    Line2D([0], [0], marker="s", color=SNARE_BLUE, markeredgecolor="white", markersize=6.4, label="3D M2 (n=83)"),
    Line2D([0], [0], marker="^", color=VIRIDIAN, markeredgecolor="white", markersize=6.8, label="3D M3+CMS (n=83)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.5, ncol=3, loc="lower center", columnspacing=0.8)

ax3c = fig3.add_subplot(gs3[1, 0])
m_minlib = cov3["is_minLib"] == 1; m_prim = cov3["is_Meta"] == 0; m_met = cov3["is_Meta"] == 1
m_mss = cov3["MSI_H"] == 0; m_cms = cms_ser.isin(["CMS1", "CMS2", "CMS3", "CMS4"])
strata = [
    (f"All 3D PDOs (n = {len(c3_ids)})", pd.Series(True, index=c3_ids)),
    (f"minLib (n = {int(m_minlib.sum())})", m_minlib),
    (f"v1_1 Library (n = {int((~m_minlib).sum())})", ~m_minlib),
    (f"Primary (n = {int(m_prim.sum())})", m_prim),
    (f"Metastasis (n = {int(m_met.sum())})", m_met),
    (f"MSS Only (n = {int(m_mss.sum())})", m_mss),
    (f"CMS-Classified (n = {int(m_cms.sum())})", m_cms),
]
yc3 = np.arange(len(strata))
ax3c.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(strata)):
    if i % 2 == 0: ax3c.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax3c.axvline(0, color=INK, lw=0.95, ls="--", alpha=0.75, zorder=1)
for i, (_, mask_s) in enumerate(strata):
    ids_s = mask_s[mask_s].index
    for off, (vec, col, mk) in zip([-0.17, 0.0, 0.17], [(sw3_raw, MED_RED, "o"), (c3_sbf["TEAD1"], TEAD_ORANGE, "D"), (c3_sbf[TSNARE].mean(axis=1), SNARE_BLUE, "s")]):
        rs, ps = sp_pair(x3_v.loc[ids_s], vec.loc[ids_s], min_n=6)
        ax3c.plot([0, rs], [i + off, i + off], color=col, lw=1.55, alpha=0.85, zorder=2)
        ax3c.scatter([rs], [i + off], facecolor=col if ps < 0.05 else "white", edgecolor=INK if ps < 0.05 else col, lw=1.2, marker=mk, s=48 if ps < 0.05 else 38, zorder=4)
ax3c.set_yticks(yc3); ax3c.set_yticklabels([s[0] for s in strata], fontsize=8.0, fontweight="bold")
ax3c.invert_yaxis(); ax3c.set_xlim(-0.72, 0.72); ax3c.set_ylim(len(strata) + 0.65, -0.55)
ax3c.set_xlabel("3D PDO \u2212sBF Spearman \u03c1 (Filled = nominal P < 0.05)")
ax3c.set_title("c   3D Subgroup Consistency Across Strata", loc="left", pad=10)
ax3c.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor=MED_RED, markeredgecolor=INK, markersize=6.6, label="Switch"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAD_ORANGE, markeredgecolor=INK, markersize=6.1, label="TEAD1"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=SNARE_BLUE, markeredgecolor=INK, markersize=6.3, label="STX4\u2013SNAP23"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.6, ncol=3, loc="lower center", columnspacing=0.9)

ax3d = fig3.add_subplot(gs3[1, 1])
orth_names = ["CRSP-MED\n(All 10)", "CRSP-MED\n(6 Non-Pan)", "TEAD1", "STX4\u2013\nSNAP23"]
def resid_raw_spearman(df_sc, cov_df):
    cols = [c for c in cov_df.columns if cov_df[c].nunique(dropna=True) > 1]
    res_map = {}
    for k, s in df_sc.items():
        sub = pd.DataFrame({"y": pd.to_numeric(s, errors="coerce")}).join(cov_df[cols].apply(pd.to_numeric, errors="coerce")).dropna()
        Z = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in cols])
        y = sub["y"].to_numpy(float)
        res_map[k] = pd.Series(y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0], index=sub.index).reindex(df_sc.index)
    return pd.DataFrame(res_map, index=df_sc.index).corr(method="spearman")

res2_o = resid_raw_spearman(pd.DataFrame({"m10": c2[MED_ALL].mean(axis=1), "m6": c2[MED_NONPAN].mean(axis=1), "td": c2["TEAD1"], "sn": c2[TSNARE].mean(axis=1)}, index=c2_ids), cov2_m1)
res3_o = resid_raw_spearman(pd.DataFrame({"m10": c3_sbf[MED_ALL].mean(axis=1), "m6": c3_sbf[MED_NONPAN].mean(axis=1), "td": c3_sbf["TEAD1"], "sn": c3_sbf[TSNARE].mean(axis=1)}, index=c3_ids), cov3_m1)
mat_tri = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        if i > j: mat_tri[i, j] = res2_o.iloc[i, j]
        elif i < j: mat_tri[i, j] = res3_o.iloc[i, j]
im3d = ax3d.imshow(mat_tri, cmap=DIV_CMAP, vmin=-0.90, vmax=0.90)
for i in range(4):
    for j in range(4):
        if i == j:
            ax3d.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F2F4F4", edgecolor="white", lw=2.0, zorder=3))
            ax3d.text(j, i, orth_names[i], ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)
        else:
            v = mat_tri[i, j]; tag = "(2D)" if i > j else "(3D)"
            ax3d.text(j, i, f"{v:+.2f}\n{tag}", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white" if abs(v) > 0.55 else INK)
ax3d.set_xticks(np.arange(4)); ax3d.set_xticklabels(orth_names, fontsize=7.8, fontweight="bold")
ax3d.set_yticks(np.arange(4)); ax3d.set_yticklabels(orth_names, fontsize=7.8, fontweight="bold")
ax3d.set_xticks(np.arange(-0.5, 4, 1), minor=True); ax3d.set_yticks(np.arange(-0.5, 4, 1), minor=True)
ax3d.grid(which="minor", color="white", lw=2.0); ax3d.tick_params(which="minor", bottom=False, left=False)
cb3d = plt.colorbar(im3d, ax=ax3d, fraction=0.046, pad=0.04)
cb3d.set_label("Residual Co-Dependency \u03c1", fontsize=8.0, fontweight="bold")
ax3d.set_title("d   Residual Co-Dependency Matrix (2D | 3D)", loc="left", pad=10)

for ext in ["pdf", "png"]:
    fig3.savefig(REV_DIR / f"Figure3_Confound_Robustness_Subgroups_v2.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig3)
(SCR_DIR / "_fig_audit_23.json").write_text(json.dumps(audit_rows, indent=2), encoding="utf-8")
print(f"Rendered Figures 2 & 3 v2 in {time.time()-t0:.1f}s | Audit: {audit_rows}")
