import re, time, openpyxl
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats

t0 = time.time()
rng = np.random.default_rng(20261130)

# === Unified Top-Journal (Nature / Cancer Cell) Editorial System ===
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.4,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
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

CRIMSON   = "#D64550"   # Invasive-front / lethal pole
CORAL_LT  = "#F5B7B1"
SAPPHIRE  = "#2471A3"   # Crypt-stemness / protective pole
SKY_LT    = "#AED6F1"
VIRIDIAN  = "#148F77"   # 3D PDO / secondary clinical accent
AMBER     = "#D68910"   # Orthogonal TEAD1 accent
SLATE     = "#566573"
SILVER    = "#BDC3C7"
INK       = "#1C2833"
GRID_COL  = "#EBEDEF"

DIV_CMAP = LinearSegmentedColormap.from_list("nature_div", [SAPPHIRE, "#EBF5FB", "#F8F9F9", "#FDEDEC", CRIMSON])

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
FIG_DIR = BASE / "05_phase0_mining" / "figures"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
CRC_AXIS = BASE / r"00_data\cleaned\02_Inputs\CRC\Model_Axis.csv"
GDSC2_FP = BASE / r"00_data\raw\GDSC\GDSC2_fitted_dose_response_27Oct23.xlsx"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"
CPTAC_DIR = BASE / "05_phase0_mining" / "inputs" / "CPTAC2_COAD"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
CCLE_PROT_FP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\CCLE_Proteomics_Metabolomics\protein_quant_current_normalized.csv.gz"
OSLO_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx"

MED_ALL = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]
TSNARE = ["STX4", "SNAP23"]
STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
PROLIF = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
sigs = {l.split("\t")[0]: l.rstrip("\r\n").split("\t")[2:] for l in open(GMT_FP, encoding="utf-8")}
INV_T2 = sigs["InvFront_Tier2_Disjoint"]

norm_id = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
zscore = lambda s: (s - s.mean()) / s.std()
star_str = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))

def sp_pair(a, b, min_n=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n: return np.nan, np.nan
    r, p = stats.spearmanr(a[m], b[m]); return float(r), float(p)

def partial_sp_raw(y, x, cov_df):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(cov_df.apply(pd.to_numeric, errors="coerce")).dropna()
    n = len(df); cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    ry, rx = stats.rankdata(df["y"].to_numpy(float)), stats.rankdata(df["x"].to_numpy(float))
    Z = np.column_stack([np.ones(n)] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((n, 1))
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey); dof = max(n - len(cols) - 2, 1)
    return float(r), float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r**2, 1e-15))), df=dof))

def plot_reg_ci(ax, xv, yv, color, label=None):
    x_arr, y_arr = np.asarray(xv, float), np.asarray(yv, float)
    m = np.isfinite(x_arr) & np.isfinite(y_arr); x_arr, y_arr = x_arr[m], y_arr[m]
    sl, ic = np.polyfit(x_arr, y_arr, 1)
    xg = np.linspace(x_arr.min() - 0.05, x_arr.max() + 0.05, 140); yg = sl * xg + ic
    n = len(x_arr); s_err = np.sqrt(np.sum((y_arr - (sl * x_arr + ic))**2) / (n - 2))
    ci = stats.t.ppf(0.975, df=n - 2) * s_err * np.sqrt(1.0 / n + (xg - x_arr.mean())**2 / np.sum((x_arr - x_arr.mean())**2))
    ax.fill_between(xg, yg - ci, yg + ci, color=color, alpha=0.14, lw=0, zorder=2)
    ax.plot(xg, yg, color=color, lw=2.2, zorder=3, label=label)

def draw_dumbbell_panel(ax, labels, r_rna, r_pro, tags, xlims, xlabel, title, legend_handles):
    yp = np.arange(len(labels))
    ax.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
    ax.axvline(0, color=INK, lw=0.9, ls="--", alpha=0.65, zorder=1)
    for i in range(len(labels)):
        ax.axhline(i, color="#F2F4F4", lw=0.9, zorder=0)
        col = SAPPHIRE if r_pro[i] < 0 else CRIMSON
        bridge_col = SKY_LT if r_pro[i] < 0 else CORAL_LT
        ax.plot([r_rna[i], r_pro[i]], [i, i], color=bridge_col, lw=4.2, solid_capstyle="round", zorder=2)
        ax.plot([r_rna[i], r_pro[i]], [i, i], color=col, lw=1.3, alpha=0.85, zorder=2)
        ax.scatter([r_rna[i]], [i], s=58, facecolor="#ECF0F1", edgecolor=SLATE, linewidth=1.3, zorder=3)
        ax.scatter([r_pro[i]], [i], s=76, facecolor=col, edgecolor=INK, linewidth=1.0, zorder=4)
        ax.text(xlims[1] - 0.02, i, tags[i], va="center", ha="right", fontsize=6.9, fontweight="bold",
                color=col, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=bridge_col, lw=0.8, alpha=0.95))
    ax.set_yticks(yp)
    ax.set_yticklabels(labels, fontweight="bold", fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(*xlims)
    ax.set_ylim(len(labels) + 0.55, -0.55)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=9)
    ax.legend(handles=legend_handles, frameon=True, facecolor="white", edgecolor="#D5D8DC",
              fontsize=6.7, ncol=3, loc="lower center", columnspacing=0.9, handletextpad=0.4)

def draw_raincloud(ax, groups, positions, colors, width=0.34, show_dots=True):
    for vals, pos, col in zip(groups, positions, colors):
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        if len(v) < 5: continue
        kde = stats.gaussian_kde(v, bw_method=0.35)
        yg = np.linspace(np.percentile(v, 1), np.percentile(v, 99), 120)
        dens = kde(yg); dens = dens / dens.max() * (width * 0.95)
        ax.fill_betweenx(yg, pos - 0.04 - dens, pos - 0.04, facecolor=col, edgecolor=col, alpha=0.32, lw=1.0, zorder=2)
        bp = ax.boxplot([v], positions=[pos + 0.05], widths=0.14, patch_artist=True, showfliers=False, zorder=4)
        for box in bp["boxes"]:
            box.set_facecolor(col); box.set_edgecolor(INK); box.set_linewidth(0.9); box.set_alpha(0.88)
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(1.6)
        for wh in bp["whiskers"] + bp["caps"]:
            wh.set_color(INK); wh.set_linewidth(0.85)
        if show_dots:
            jit = rng.uniform(0.14, 0.25, size=len(v))
            ax.scatter(np.full(len(v), pos) + jit, v, s=7.5, color=col, alpha=0.40, edgecolors="none", zorder=3)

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

# ==============================================================================
# FIGURE 4: CANONICAL RE-RENDER (Panel E Y-Lim Clearance + Tighter Panel A/F)
# ==============================================================================
print("[1/2] Rendering Canonical Figure 4 ...")
er = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in er.columns:
    er = er[er["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in er.columns else er.columns[0]

c2_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in c2_raw.columns else c2_raw.columns[0]

axis_df = pd.read_csv(CRC_AXIS)
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_ids_all = set(axis_df[ach_col].dropna().astype(str).str.strip())

e2_all = er[er[id_e].isin(crc_ids_all)].set_index(id_e)
e2_all = e2_all.drop(columns=[c for c in e2_all.columns if not pd.api.types.is_numeric_dtype(e2_all[c]) or c in {"Unnamed: 0","SequencingID","ModelConditionID","IsDefaultEntryForModel","IsDefaultEntryForMC"}], errors="ignore")
e2_all.columns = [c.split(" (")[0].strip() for c in e2_all.columns]; e2_all = e2_all.loc[:, ~e2_all.columns.duplicated()]

rk_all = e2_all.loc[:, (e2_all > 0).mean(axis=0) >= 0.20].rank(axis=1, pct=True)
zr_all = (rk_all - rk_all.mean(axis=0)) / rk_all.std(axis=0).replace(0, np.nan)
sc_all = pd.DataFrame({
    "Axis1c": zr_all[[g for g in INV_T2 if g in zr_all.columns]].mean(axis=1) - zr_all[[g for g in STEM if g in zr_all.columns]].mean(axis=1),
    "Prolif": zr_all[[g for g in PROLIF if g in zr_all.columns]].mean(axis=1),
}, index=e2_all.index)

m_df = pd.read_csv(DEPMAP_DIR / "Model.csv", low_memory=False)
n2m = {}
for _, r in m_df[m_df["ModelID"].isin(sc_all.index)].iterrows():
    mid = str(r["ModelID"]).strip(); n2m[norm_id(mid)] = mid
    for c in ["StrippedCellLineName","CellLineName","CCLEName","SangerModelID","COSMICID"]:
        if c in r and pd.notna(r[c]):
            v = str(r[c]).strip()
            if v.endswith(".0"): v = v[:-2]
            n2m[norm_id(v)] = mid; n2m[norm_id(v.split("_")[0])] = mid

prot = pd.read_csv(CCLE_PROT_FP, low_memory=False)
g_pcol = next((c for c in ["Gene_Symbol", "gene_symbol", "Gene"] if c in prot.columns), prot.columns[1])
tenpx = [c for c in prot.columns if "_TenPx" in c]
c2m = {c: n2m[norm_id(c.split("_")[0])] for c in tenpx if norm_id(c.split("_")[0]) in n2m}
p_sub = prot[[g_pcol] + list(c2m.keys())].copy()
p_sub[g_pcol] = p_sub[g_pcol].astype(str).str.strip()
p_sub = p_sub[(p_sub[g_pcol] != "") & (p_sub[g_pcol] != "nan")]
p_t = p_sub.groupby(g_pcol)[list(c2m.keys())].mean().T; p_t["MID"] = [c2m[c] for c in p_t.index]
p_mid = p_t.groupby("MID").mean()
cp_ids = sorted(set(p_mid.index) & set(sc_all.index))
x_p = sc_all.loc[cp_ids, "Axis1c"]; p_crc = p_mid.loc[cp_ids]
pz = (p_crc - p_crc.mean(axis=0)) / p_crc.std(axis=0).replace(0, np.nan)
ez_p = (e2_all.loc[cp_ids] - e2_all.loc[cp_ids].mean(axis=0)) / e2_all.loc[cp_ids].std(axis=0).replace(0, np.nan)
prot_med = pz[MED_ALL].mean(axis=1); rna_med = ez_p[MED_ALL].mean(axis=1)
prot_tsn = pz[TSNARE].mean(axis=1)
prot_sw_med = zscore(prot_med) - zscore(prot_tsn)
prot_sw_full = 0.5 * (zscore(prot_med) + zscore(pz["TEAD1"])) - zscore(prot_tsn)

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

wb_g = openpyxl.load_workbook(GDSC2_FP, read_only=True, data_only=True); ws_g = wb_g.active; ws_g.reset_dimensions(); it_g = ws_g.iter_rows(values_only=True)
gh = [str(x).replace("\ufeff","").strip().upper() if x else "" for x in next(it_g)]
icl, ism, idn, iic = gh.index("CELL_LINE_NAME"), gh.index("SANGER_MODEL_ID"), gh.index("DRUG_NAME"), gh.index("LN_IC50")
g_rows = []
for r in it_g:
    if r and r[idn] and "SEPANT" in str(r[idn]).upper():
        mid = n2m.get(norm_id(r[ism])) if r[ism] else None
        if not mid and r[icl]: mid = n2m.get(norm_id(r[icl]))
        if mid in sc_all.index: g_rows.append((mid, -float(r[iic])))
wb_g.close()
gym = pd.DataFrame(g_rows, columns=["MID", "Sens"]).groupby("MID")["Sens"].mean()

c2_all = c2_raw[c2_raw[id_c].isin(sc_all.index)].set_index(id_c)
c2_all.columns = [c.split(" (")[0].strip() for c in c2_all.columns]

ym_cov = pd.DataFrame({"Prolif": sc_all["Prolif"]}, index=sc_all.index)
for g in ["SLC35F2", "BIRC5", "ABCB1", "WASHC4", "CCDC22", "SNX17", "LDLR"]:
    ym_cov[g] = e2_all[g]
ym_cov["MSI_H"] = (c2_all.reindex(sc_all.index)["WRN"] <= -0.5).astype(float)
o_msi = s1_m["MSI status"].astype(str).str.upper().fillna("").map(lambda s: 1.0 if "MSI" in s else (0.0 if "MSS" in s else np.nan))
ym_cov["MSI_H"] = o_msi.reindex(sc_all.index).combine_first(ym_cov["MSI_H"])
cms_s = s1_m["Nearest CMS"].astype(str).str.upper().str.strip()
ym_cov["is_CMS1"] = cms_s.map(lambda s: 1.0 if "CMS1" in s else (0.0 if "CMS" in s else np.nan)).reindex(sc_all.index)

prot_c2 = pd.read_csv(next(CPTAC_DIR.rglob("data_protein_quantification.txt")), sep="\t", low_memory=False)
pg_c2 = "Hugo_Symbol" if "Hugo_Symbol" in prot_c2.columns else prot_c2.columns[0]
ps_cols = [c for c in prot_c2.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id", "Composite.Element.REF", pg_c2}]
prot_c2["_s"] = prot_c2[pg_c2].astype(str).str.split("|").str[0].str.strip()
p_mat_c2 = prot_c2.set_index("_s")[ps_cols].apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()

mrna_c2 = pd.read_csv(next(CPTAC_DIR.rglob("data_mrna_seq_v2_rsem.txt")), sep="\t", low_memory=False)
mg_c2 = "Hugo_Symbol" if "Hugo_Symbol" in mrna_c2.columns else mrna_c2.columns[0]
ms_cols = [c for c in mrna_c2.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id", mg_c2}]
m_mat_c2 = mrna_c2.set_index(mg_c2)[ms_cols].apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()
f_m2 = m_mat_c2[(m_mat_c2 > 0).mean(axis=1) >= 0.20]
rk_m2 = f_m2.rank(axis=0, pct=True)
zr_m2 = (rk_m2 - rk_m2.mean(axis=1).to_numpy()[:, None]) / rk_m2.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
ax_c2 = pd.Series(zr_m2.loc[[g for g in INV_T2 if g in zr_m2.index]].mean(axis=0) - zr_m2.loc[STEM].mean(axis=0), index=zr_m2.columns)
ov_c2 = sorted(set(p_mat_c2.columns) & set(ax_c2.index))
p_sub_c2 = p_mat_c2[ov_c2]
c2_sum = pd.read_csv(OUT_DIR / "step9a_cptac2_verification.csv").set_index("Feature")

fig4 = plt.figure(figsize=(11.4, 11.8), dpi=300)
gs4 = gridspec.GridSpec(3, 2, left=0.075, right=0.975, top=0.955, bottom=0.045, hspace=0.40, wspace=0.27)

ax4A = fig4.add_subplot(gs4[0, 0])
items_4a = [
    ("Switch Index\n(MED − t-SNARE)", zscore(rna_med)-zscore(ez_p[TSNARE].mean(axis=1)), prot_sw_med, "Williams test P = 0.0005***"),
    ("CRSP-Mediator\n(All 10 Subunits)", rna_med, prot_med, "Prot|RNA p = 0.035*"),
    ("MED18", e2_all.loc[cp_ids, "MED18"], p_crc["MED18"], "Prot p = 0.047*"),
    ("MED14", e2_all.loc[cp_ids, "MED14"], p_crc["MED14"], "Williams test P = 0.004**"),
    ("TEAD1", e2_all.loc[cp_ids, "TEAD1"], p_crc["TEAD1"], "Prot p = 0.054"),
    ("STX4", e2_all.loc[cp_ids, "STX4"], p_crc["STX4"], "Williams test P = 0.016*"),
]
draw_dumbbell_panel(
    ax4A, [x[0] for x in items_4a],
    [sp_pair(x_p, x[1])[0] for x in items_4a], [sp_pair(x_p, x[2])[0] for x in items_4a],
    [x[3] for x in items_4a], (-0.48, 0.96),
    "Spearman ρ with Frozen RNA Axis1c",
    "A   CCLE Protein–mRNA Discordance (n = 28 Lines)",
    [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ECF0F1", markeredgecolor=SLATE, markeredgewidth=1.3, markersize=6.8, label="mRNA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON, markeredgecolor=INK, markersize=7.2, label="Protein ↑ InvFront"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SAPPHIRE, markeredgecolor=INK, markersize=7.2, label="Protein ↓ InvFront"),
    ]
)
ax4A.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])

ax4B = fig4.add_subplot(gs4[0, 1])
m_pf = np.isfinite(x_p) & np.isfinite(prot_sw_full)
r_pf, p_pf = sp_pair(x_p, prot_sw_full)
ax4B.axvspan(0, 2.3, ymin=0.48, ymax=1.0, color="#FDEDEC", alpha=0.35, zorder=0)
ax4B.axvspan(-1.25, 0, ymin=0.0, ymax=0.48, color="#EBF5FB", alpha=0.35, zorder=0)
ax4B.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax4B.axhline(0, color=SLATE, lw=0.8, ls=":", zorder=1); ax4B.axvline(0, color=SLATE, lw=0.8, ls=":", zorder=1)
plot_reg_ci(ax4B, x_p[m_pf], prot_sw_full[m_pf], CRIMSON)
ax4B.scatter(x_p[m_pf], prot_sw_full[m_pf], s=50, facecolor="white", edgecolor=CRIMSON, lw=1.1, alpha=0.92, zorder=4)
ax4B.set_xlim(-1.22, 2.22); ax4B.set_ylim(-3.8, 5.75)
ax4B.text(0.03, 0.97,
          f"Prot_Switch_Full (n = {int(m_pf.sum())}): ρ = {r_pf:+.3f}, p = {p_pf:.4f}\n"
          f"Prot_Switch (MED − t-SNARE, n = 28): ρ = +0.469, p = 0.0119\n"
          f"  • vs. matched mRNA (ρ = −0.013): Williams p = 0.0005\n"
          f"  • 5,000× paired bootstrap Δρ = +0.482 [+0.175, +0.773], p = 0.0012\n"
          f"  • mRNA-adjusted partial ρ = +0.579, p = 0.0016",
          transform=ax4B.transAxes, va="top", ha="left", fontsize=7.3, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor=CORAL_LT, lw=1.1, alpha=0.96))
ax4B.set_xlabel("Frozen RNA Axis1c (InvFront − PureStem)")
ax4B.set_ylabel("Protein Switch Index: z(MED+TEAD1) − z(t-SNARE)")
ax4B.set_title("B   CCLE Protein-Level Reciprocal Complex Switch", loc="left", pad=9)

ax4C = fig4.add_subplot(gs4[1, 0])
tri = pd.read_csv(OUT_DIR / "step5d_3lib_drug_triangulation.csv")
ov_d = tri.dropna(subset=["InvSens_rho_oslo", "InvSens_rho_gdsc2"]).copy()
inv_c = ov_d[(ov_d["InvSens_rho_oslo"] > 0) & (ov_d["InvSens_rho_gdsc2"] > 0) & (ov_d["p_oslo"] < 0.05) & (ov_d["p_gdsc2"] < 0.05)]
stm_c = ov_d[(ov_d["InvSens_rho_oslo"] < 0) & (ov_d["InvSens_rho_gdsc2"] < 0) & (ov_d["p_oslo"] < 0.05) & (ov_d["p_gdsc2"] < 0.05)]
bg_d = ov_d.drop(inv_c.index).drop(stm_c.index)

ax4C.axvspan(0, 0.70, ymin=0.5, ymax=1.0, color="#FDEDEC", alpha=0.32, zorder=0)
ax4C.axvspan(-0.78, 0, ymin=0.0, ymax=0.5, color="#EBF5FB", alpha=0.32, zorder=0)
ax4C.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax4C.axhline(0, color=INK, lw=0.8, ls="--", alpha=0.55, zorder=1); ax4C.axvline(0, color=INK, lw=0.8, ls="--", alpha=0.55, zorder=1)
ax4C.scatter(bg_d["InvSens_rho_oslo"], bg_d["InvSens_rho_gdsc2"], s=22, color=SILVER, alpha=0.65, edgecolors="none", zorder=2, label=f"Other overlap (n={len(bg_d)})")
ax4C.scatter(inv_c["InvSens_rho_oslo"], inv_c["InvSens_rho_gdsc2"], s=170, color=CRIMSON, alpha=0.22, edgecolors="none", zorder=4)
ax4C.scatter(inv_c["InvSens_rho_oslo"], inv_c["InvSens_rho_gdsc2"], s=64, color=CRIMSON, edgecolors="white", lw=0.9, zorder=5, label=f"Dual InvFront-sens (n={len(inv_c)})")
ax4C.scatter(stm_c["InvSens_rho_oslo"], stm_c["InvSens_rho_gdsc2"], s=54, color=SAPPHIRE, edgecolors="white", lw=0.8, zorder=4, label=f"Dual StemCore-sens (n={len(stm_c)})")

bms_r = ov_d[ov_d["drug_name"] == "BMS-754807"].iloc[0]
bms_lbl = f"BMS-754807 (IGF1R)\n(Oslo p={bms_r['p_oslo']:.1e}, GDSC2 p={bms_r['p_gdsc2']:.1e})"
for dnm, (lbl, (tx, ty), ha, col) in {
    "Sepantronium bromide": ("Sepantronium bromide (YM155)\n(Oslo q = 0.023, GDSC2 q = 0.010)", (-0.02, 0.56), "left", CRIMSON),
    "Dasatinib": ("Dasatinib", (0.37, 0.27), "left", AMBER),
    "BMS-754807": (bms_lbl, (-0.74, -0.20), "left", SAPPHIRE),
    "Oxaliplatin": ("Oxaliplatin", (-0.06, -0.58), "left", INK),
    "VE-821": ("VE-821 (ATR)", (-0.30, -0.60), "right", SAPPHIRE),
    "BI 2536": ("BI 2536", (-0.585, -0.465), "left", SAPPHIRE),
    "Palbociclib": ("Palbociclib", (-0.66, -0.56), "left", SAPPHIRE),
    "Linsitinib": ("Linsitinib", (-0.18, -0.23), "left", SAPPHIRE),
}.items():
    r = ov_d[ov_d["drug_name"] == dnm]
    if len(r) == 1:
        rx, ry = float(r["InvSens_rho_oslo"].iloc[0]), float(r["InvSens_rho_gdsc2"].iloc[0])
        ax4C.annotate(lbl, (rx, ry), xytext=(tx, ty), fontsize=6.85, fontweight="bold" if col in {CRIMSON, SAPPHIRE} else "normal",
                      color=col, ha=ha, va="center", arrowprops=dict(arrowstyle="-", lw=0.75, color=SLATE, shrinkA=1, shrinkB=4))

ax4C.text(0.03, 0.96,
          "Resistance asymmetry (Stem : Inv p < 0.05)\n"
          "  Oslo: 4.4× | GDSC2: 33.0× | PRISM24: 1.8×\n"
          "Oslo–GDSC2 response concordance (n = 30):\n"
          "  ρ = +0.922, p = 4.6e-13\n"
          "Oslo-only YM155: Axis1c–DSS\n"
          "  ρ = +0.498, P = 0.035 (n = 18)",
          transform=ax4C.transAxes, va="top", ha="left", fontsize=6.35, color=INK,
          bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D5D8DC", alpha=0.94))
ax4C.set_xlim(-0.76, 0.66); ax4C.set_ylim(-0.68, 0.68)
ax4C.set_xlabel("Oslo CRC 620 DSS Spearman ρ (+ = InvFront Sensitive)")
ax4C.set_ylabel("GDSC2 −LN(IC50) Spearman ρ (+ = InvFront Sensitive)")
ax4C.set_title("C   Cross-Assay Pharmacological Reproducibility (n = 107)", loc="left", pad=9)
ax4C.legend(frameon=True, facecolor="white", edgecolor="#E5E8E8", fontsize=6.9, loc="lower right")

ax4D = fig4.add_subplot(gs4[1, 1])
ym_tests = [
    ("Unadjusted\n(Raw ρ)", "raw", []),
    ("+ MSI &\nCMS1", "part", ["MSI_H", "is_CMS1"]),
    ("+ Zhan2021\n(4 modifiers)", "part", ["SLC35F2", "WASHC4", "CCDC22", "SNX17"]),
    ("+ All 8\nCovariates", "part", ["MSI_H", "Prolif", "SLC35F2", "BIRC5", "ABCB1", "WASHC4", "CCDC22", "SNX17"]),
    ("MSS-Only\nSubgroup", "sub_mss", []),
    ("Non-CMS1\nSubgroup", "sub_nc1", []),
]
o_r, o_p, g_r, g_p = [], [], [], []
mss_idx = ym_cov.index[ym_cov["MSI_H"] == 0]
nc1_idx = ym_cov.index[ym_cov["is_CMS1"] == 0]
for _, mode, cols in ym_tests:
    if mode == "raw":
        ro, po = sp_pair(oym, sc_all.reindex(oym.index)["Axis1c"])
        rg, pg = sp_pair(gym, sc_all.reindex(gym.index)["Axis1c"])
    elif mode == "part":
        ro, po = partial_sp_raw(oym, sc_all["Axis1c"], ym_cov[cols])
        rg, pg = partial_sp_raw(gym, sc_all["Axis1c"], ym_cov[cols])
    elif mode == "sub_mss":
        io_, ig_ = oym.index.intersection(mss_idx), gym.index.intersection(mss_idx)
        ro, po = sp_pair(oym.loc[io_], sc_all.loc[io_, "Axis1c"])
        rg, pg = sp_pair(gym.loc[ig_], sc_all.loc[ig_, "Axis1c"])
    else:
        io_, ig_ = oym.index.intersection(nc1_idx), gym.index.intersection(nc1_idx)
        ro, po = sp_pair(oym.loc[io_], sc_all.loc[io_, "Axis1c"])
        rg, pg = sp_pair(gym.loc[ig_], sc_all.loc[ig_, "Axis1c"])
    o_r.append(ro); o_p.append(po); g_r.append(rg); g_p.append(pg)

xd = np.arange(len(ym_tests))
ax4D.grid(axis="y", color=GRID_COL, lw=0.7, zorder=0)
ax4D.axhline(0.40, color=SLATE, lw=0.8, ls=":", alpha=0.65, zorder=1)
ax4D.bar(xd - 0.18, o_r, width=0.33, color=CRIMSON, edgecolor=INK, lw=0.7, zorder=3, label="Oslo CRC 620 DSS (n = 40–48)")
ax4D.bar(xd + 0.18, g_r, width=0.33, color="#EB984E", edgecolor=INK, lw=0.7, hatch="///", zorder=3, label="GDSC2 −LN(IC50) (n = 25–40)")
for i in range(len(ym_tests)):
    ax4D.text(xd[i] - 0.18, o_r[i] + 0.014, f"{o_r[i]:.2f}\n{star_str(o_p[i])}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=CRIMSON)
    ax4D.text(xd[i] + 0.18, g_r[i] + 0.014, f"{g_r[i]:.2f}\n{star_str(g_p[i])}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#9C640C")
ax4D.set_xticks(xd); ax4D.set_xticklabels([s[0] for s in ym_tests], fontsize=6.9, fontweight="bold")
ax4D.set_ylim(0, 0.76)
ax4D.set_ylabel("Spearman / Partial ρ (Axis1c vs. YM155)")
ax4D.set_title("D   YM155 Sensitivity Persists After MSI/CMS1 and Resistance-Modifier Adjustment", loc="left", pad=9)
ax4D.legend(frameon=True, facecolor="white", edgecolor="#E5E8E8", fontsize=7.0, loc="upper right")

ax4E = fig4.add_subplot(gs4[2, 0])
x_c2 = ax_c2.loc[ov_c2].to_numpy(float)
y_stx4_c2 = p_sub_c2.loc["STX4", ov_c2].to_numpy(float)
ax4E.grid(True, color=GRID_COL, lw=0.6, zorder=0)
ax4E.axhline(0, color=SLATE, lw=0.8, ls=":", zorder=1); ax4E.axvline(0, color=SLATE, lw=0.8, ls=":", zorder=1)
plot_reg_ci(ax4E, x_c2, y_stx4_c2, SAPPHIRE)
ax4E.scatter(x_c2, y_stx4_c2, s=38, facecolor="white", edgecolor=SAPPHIRE, lw=0.95, alpha=0.90, zorder=4)
ax4E.set_ylim(y_stx4_c2.min() - 0.12, 2.38)
ax4E.text(0.03, 0.97,
          "CPTAC-2 Patient Cohort (n = 96 matched tumors)\n"
          "STX4 Protein vs. RNA Axis1c: ρ = −0.299, p = 0.0031\n"
          "  • STX4 mRNA vs. Axis1c: ρ = +0.059, p = 0.566\n"
          "  • Williams Prot vs. RNA test: p = 0.0008\n"
          "  • mRNA-adjusted partial ρ = −0.350, p = 0.0005",
          transform=ax4E.transAxes, va="top", ha="left", fontsize=7.3, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=SKY_LT, lw=1.1, alpha=0.96))
ax4E.set_xlabel("Frozen Tumor RNA Axis1c (CPTAC-2, n = 96)")
ax4E.set_ylabel("STX4 Tumor Protein Abundance (TMT Log2 Ratio)")
ax4E.set_title("E   CPTAC-2 Patient Proteomics: STX4 Protein–mRNA Discordance", loc="left", pad=9)

ax4F = fig4.add_subplot(gs4[2, 1])
f_feats = ["Prot_Switch (MED8 - tSNARE)", "Prot_MED_8 (8/10 MED)", "Prot_tSNARE_2 (STX4+SNAP23)", "Prot_STX4", "Prot_SNAP23"]
f_lbls  = ["Switch Index\n(MED [8/10] − t-SNARE)", "CRSP-Mediator\n(8/10 Detected)", "t-SNARE Core\n(STX4 + SNAP23)", "STX4", "SNAP23"]
f_tags  = [
    "Williams test P = 0.0001*** (MSS p = 0.046*)",
    "Williams test P = 0.018* (Prot p = 0.713)",
    "Williams test P = 0.0055** (Prot|RNA p = 0.0056**)",
    "Williams test P = 0.0008*** (Prot p = 0.0031**)",
    "Prot p = 0.965 (ns)",
]
draw_dumbbell_panel(
    ax4F, f_lbls,
    [c2_sum.loc[k, "RNA_rho"] for k in f_feats], [c2_sum.loc[k, "Prot_rho"] for k in f_feats],
    f_tags, (-0.34, 0.72),
    "Spearman ρ with Frozen Tumor RNA Axis1c (n = 96)",
    "F   CPTAC-2 Patient Bulk Protein vs. mRNA Remodeling",
    [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ECF0F1", markeredgecolor=SLATE, markeredgewidth=1.3, markersize=6.8, label="Bulk mRNA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON, markeredgecolor=INK, markersize=7.2, label="Protein > mRNA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SAPPHIRE, markeredgecolor=INK, markersize=7.2, label="Protein < mRNA"),
    ]
)
ax4F.set_xticks([-0.2, 0.0, 0.2])

for ext in ["png", "svg", "pdf"]:
    fig4.savefig(FIG_DIR / f"Figure4_Proteomics_Drug_Closure.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig4)
print("  Saved Figure4_Proteomics_Drug_Closure.{png,svg}")

# ==============================================================================
# FIGURE 5: CANONICAL RE-RENDER (Unified t>0 KM Counts & Live-Computed Panel F)
# ==============================================================================
print("[2/2] Rendering Canonical Figure 5 ...")
tcga = pd.read_csv(OUT_DIR / "step6_tcga_coadread_scores_clinical.csv", index_col=0)
gse = pd.read_csv(OUT_DIR / "step9b_gse39582_scores_clinical.csv", index_col=0)

fig5 = plt.figure(figsize=(11.4, 11.7), dpi=300)
gs5 = gridspec.GridSpec(3, 2, left=0.068, right=0.980, top=0.955, bottom=0.045, hspace=0.52, wspace=0.35)

ax5A = fig5.add_subplot(gs5[0, 0])
mantis = pd.to_numeric(tcga.get("MSI_SCORE_MANTIS"), errors="coerce")
is_msi_t = tcga["SUBTYPE"].astype(str).str.contains("MSI", case=False, na=False) | (mantis >= 0.4)
mss_t = tcga[~is_msi_t].dropna(subset=["Stage_num"]).copy()
st_groups_t = [mss_t.loc[mss_t["Stage_num"] == k, "Axis1c"].clip(-2.2, 2.6).to_numpy() for k in [1.0, 2.0, 3.0, 4.0]]
ax5A.grid(axis="y", color=GRID_COL, lw=0.7, zorder=0)
ax5A.axhline(0, color=SLATE, lw=0.8, ls=":", zorder=1)
draw_raincloud(ax5A, st_groups_t, [1, 2, 3, 4], ["#2E86C1", "#5DADE2", "#E67E22", CRIMSON])
ax5A.set_xticks([1, 2, 3, 4])
ax5A.set_xticklabels([f"Stage {lbl}\n(n = {len(g)})" for lbl, g in zip(["I", "II", "III", "IV"], st_groups_t)], fontweight="bold")
ax5A.set_xlim(0.45, 4.55); ax5A.set_ylim(-2.35, 3.25)
ax5A.text(0.03, 0.96,
          "TCGA-COADREAD MSS Cohort (n = 488 staged)\n"
          "Stage III/IV (+0.029) vs. I/II (−0.111): MW p = 0.0032\n"
          "Excluding +7.49 outlier (TCGA-AA-3695): MW p = 0.0040\n"
          "Ordinal stage trend: Spearman ρ = +0.103, p = 0.0230",
          transform=ax5A.transAxes, va="top", ha="left", fontsize=7.8, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D5D8DC", alpha=0.95))
ax5A.set_ylabel("Frozen RNA Axis1c (Clipped at +2.6; 1 outlier +7.49)")
ax5A.set_title("A   TCGA-COADREAD MSS Stage Association", loc="left", pad=9)

ax5B = fig5.add_subplot(gs5[0, 1])
sub_order = ["COAD_MSI", "READ_CIN", "COAD_POLE", "COAD_CIN", "COAD_GS", "READ_GS"]
sub_avail = [s for s in sub_order if s in tcga["SUBTYPE"].values]
sub_vals = [tcga.loc[tcga["SUBTYPE"] == s, "Axis1c"].clip(-2.2, 2.8).to_numpy() for s in sub_avail]
sub_cols = [CRIMSON if "MSI" in s else (SAPPHIRE if "CIN" in s else SLATE) for s in sub_avail]
ax5B.grid(axis="y", color=GRID_COL, lw=0.7, zorder=0)
ax5B.axhline(0, color=SLATE, lw=0.8, ls=":", zorder=1)
draw_raincloud(ax5B, sub_vals, np.arange(len(sub_avail)), sub_cols, width=0.30)
ax5B.set_xticks(np.arange(len(sub_avail)))
ax5B.set_xticklabels([f"{s.replace('_',' ')}\n(n={len(v)})" for s, v in zip(sub_avail, sub_vals)], fontsize=6.9, fontweight="bold")
ax5B.set_xlim(-0.55, len(sub_avail) - 0.45); ax5B.set_ylim(-2.35, 3.35)
ax5B.text(0.03, 0.96,
          "TCGA Molecular Subtypes (n = 452; 6 subtypes): Kruskal–Wallis p = 1.45e-8\n"
          "Tumor Hypoxia (n = 365): Buffa ρ = +0.259 (p = 5.1e-7), Winter ρ = +0.252 (p = 1.1e-6)",
          transform=ax5B.transAxes, va="top", ha="left", fontsize=6.85, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D5D8DC", alpha=0.95))
ax5B.set_ylabel("Frozen RNA Axis1c")
ax5B.set_title("B   TCGA Molecular Subtypes & Tumor Hypoxia", loc="left", pad=9)

def parse_tcga_event(s):
    v = str(s).strip().upper()
    if v.startswith("1:") or v == "1": return 1
    if v.startswith("0:") or v == "0": return 0
    return np.nan

def plot_km_cinematic(ax, df_in, t_col, e_col, title, note_txt, ylim_lo=0.0):
    d = df_in[[t_col, e_col, "Axis1c"]].copy()
    d["t"] = pd.to_numeric(d[t_col], errors="coerce")
    d["e"] = d[e_col].map(parse_tcga_event)
    d = d.dropna()
    d = d[d["t"] > 0].copy()
    med_v = d["Axis1c"].median()
    d_hi = d[d["Axis1c"] >= med_v]
    d_lo = d[d["Axis1c"] < med_v]
    ax.grid(True, color=GRID_COL, lw=0.6, zorder=0)
    for grp, col, lbl in [(d_hi, CRIMSON, f"High Axis1c (n = {len(d_hi)})"),
                          (d_lo, SAPPHIRE, f"Low Axis1c (n = {len(d_lo)})")]:
        ts = np.sort(grp["t"].unique())
        surv = 1.0; var_s = 0.0; xs = [0.0]; ys = [1.0]; lo = [1.0]; hi = [1.0]
        cens_x, cens_y = [], []
        for ti in ts:
            at_risk = (grp["t"] >= ti).sum()
            events = ((grp["t"] == ti) & (grp["e"] == 1)).sum()
            cens   = ((grp["t"] == ti) & (grp["e"] == 0)).sum()
            if at_risk > 0 and events > 0:
                surv *= (1.0 - events / at_risk)
                if at_risk > events: var_s += events / (at_risk * (at_risk - events))
                se = surv * np.sqrt(var_s)
                xs.extend([ti, ti]); ys.extend([ys[-1], surv])
                lo.extend([lo[-1], max(0.0, surv - 1.96 * se)]); hi.extend([hi[-1], min(1.0, surv + 1.96 * se)])
            if cens > 0 and ti <= 120:
                cens_x.append(ti); cens_y.append(surv)
        xs.append(grp["t"].max()); ys.append(surv); lo.append(lo[-1]); hi.append(hi[-1])
        ax.fill_between(xs, lo, hi, color=col, alpha=0.14, step="post", zorder=2)
        ax.step(xs, ys, where="post", color=col, lw=2.2, zorder=3, label=lbl)
        ax.scatter(cens_x, cens_y, marker="|", s=28, color=col, lw=0.9, alpha=0.8, zorder=4)
    t_ticks = [0, 24, 48, 72, 96, 120]
    ax.set_ylim(ylim_lo, 1.03); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0, 120); ax.set_xticks(t_ticks)
    ax.set_xlabel("Follow-Up Time (Months)", labelpad=3); ax.set_ylabel("Survival Probability")
    ax.set_title(title, loc="left", pad=9)
    ax.text(0.03, 0.22, note_txt, transform=ax.transAxes, fontsize=6.9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor="#D5D8DC", alpha=0.95))
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E8E8", fontsize=7.0, loc="lower left")

    # Live-computed Number at Risk table directly beneath the x-axis
    n_hi_risk = [int((d_hi["t"] >= tk).sum()) for tk in t_ticks]
    n_lo_risk = [int((d_lo["t"] >= tk).sum()) for tk in t_ticks]
    print(f"  [No. at risk | {title[:36]}] t={t_ticks} | High={n_hi_risk} | Low={n_lo_risk}")
    trans = ax.get_xaxis_transform()
    ax.text(-3.5, -0.165, "At risk", transform=trans, ha="right", va="center", fontsize=6.3, fontweight="bold", color=SLATE, clip_on=False)
    ax.text(-3.5, -0.230, "High", transform=trans, ha="right", va="center", fontsize=6.5, fontweight="bold", color=CRIMSON, clip_on=False)
    ax.text(-3.5, -0.295, "Low", transform=trans, ha="right", va="center", fontsize=6.5, fontweight="bold", color=SAPPHIRE, clip_on=False)
    for tk, nh, nl in zip(t_ticks, n_hi_risk, n_lo_risk):
        ax.text(tk, -0.230, str(nh), transform=trans, ha="center", va="center", fontsize=6.5, fontweight="bold", color=CRIMSON, clip_on=False)
        ax.text(tk, -0.295, str(nl), transform=trans, ha="center", va="center", fontsize=6.5, fontweight="bold", color=SAPPHIRE, clip_on=False)

ax5C = fig5.add_subplot(gs5[1, 0])
plot_km_cinematic(ax5C, tcga, "OS_MONTHS", "OS_STATUS", "C   TCGA-COADREAD Kaplan\u2013Meier Overall Survival (n = 566)",
                  "Median-split KM: unadjusted Log-rank P = 0.0115\nContinuous Cox (Axis1c per 1-SD; Age/Stage/MSI; n = 554): HR = 1.08, P = 0.48", ylim_lo=0.0)

ax5D = fig5.add_subplot(gs5[1, 1])
plot_km_cinematic(ax5D, tcga, "DSS_MONTHS", "DSS_STATUS", "D   TCGA-COADREAD Kaplan\u2013Meier Disease-Specific Survival (n = 545)",
                  "Median-split KM: unadjusted Log-rank P = 0.0134\nContinuous Cox (Axis1c per 1-SD; Age/Stage/MSI; n = 534): HR = 1.19, P = 0.20", ylim_lo=0.0)

ax5E = fig5.add_subplot(gs5[2, 0])
mss_g = gse[gse["is_dMMR"] == 0].dropna(subset=["Stage_num"]).copy()
st_groups_g = [mss_g.loc[mss_g["Stage_num"] == k, "Axis1c"].to_numpy() for k in [1.0, 2.0, 3.0, 4.0]]
ax5E.grid(axis="y", color=GRID_COL, lw=0.7, zorder=0)
ax5E.axhline(0, color=SLATE, lw=0.8, ls=":", zorder=1)
draw_raincloud(ax5E, st_groups_g, [1, 2, 3, 4], ["#2E86C1", "#5DADE2", "#E67E22", CRIMSON])
ax5E.set_xticks([1, 2, 3, 4])
ax5E.set_xticklabels([f"Stage {lbl}\n(n = {len(g)})" for lbl, g in zip(["I", "II", "III", "IV"], st_groups_g)], fontweight="bold")
ax5E.set_xlim(0.45, 4.55); ax5E.set_ylim(-1.65, 2.25)
ax5E.text(0.03, 0.96,
          "GSE39582 External MSS/pMMR Cohort (n = 441 staged)\n"
          "Stage III/IV (+0.034) vs. I/II (−0.088): MW p = 0.0098\n"
          "Ordinal stage trend: ρ = +0.123, p = 0.0095\n"
          "All staged (n = 562): ρ = +0.111, P = 0.0084",
          transform=ax5E.transAxes, va="top", ha="left", fontsize=6.9, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D5D8DC", alpha=0.95))
ax5E.set_ylabel("Frozen Microarray Axis1c (GPL570)")
ax5E.set_title("E   GSE39582 External MSS/pMMR Stage Association (n = 441)", loc="left", pad=9)

ax5F = fig5.add_subplot(gs5[2, 1])
gse_mss = gse[gse["is_dMMR"] == 0]
gse_s23 = gse[gse["Stage_num"].isin([2.0, 3.0])]
gse_s23_mss = gse[(gse["is_dMMR"] == 0) & (gse["Stage_num"].isin([2.0, 3.0]))]

cox_specs = [
    ("OS: Univariate", gse, "_os_t", "_os_e", ["Axis1c"], VIRIDIAN, "o"),
    ("OS: ClinAdj", gse, "_os_t", "_os_e", ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"], VIRIDIAN, "D"),
    ("OS: + AdjCT & COL1A1", gse, "_os_t", "_os_e", ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male", "AdjCT", "expr_COL1A1"], VIRIDIAN, "D"),
    ("OS: MSS ClinAdj", gse_mss, "_os_t", "_os_e", ["Axis1c", "Stage_num", "Age", "is_Male"], CRIMSON, "D"),
    ("OS: MSS + AdjCT & COL1A1", gse_mss, "_os_t", "_os_e", ["Axis1c", "Stage_num", "Age", "is_Male", "AdjCT", "expr_COL1A1"], AMBER, "o"),
    ("Stage II–III RFS: Uni", gse_s23, "_rfs_t", "_rfs_e", ["Axis1c"], SLATE, "o"),
    ("Stage II–III RFS: ClinAdj", gse_s23, "_rfs_t", "_rfs_e", ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"], SLATE, "o"),
    ("Stage II–III RFS: MSS Adj", gse_s23_mss, "_rfs_t", "_rfs_e", ["Axis1c", "Stage_num", "Age", "is_Male"], SLATE, "o"),
]

print("\n=== Panel 5F Live Cox Audit (t > 0) ===")
cox_items = []
for lbl, sub_df, tc, ec, covs, col, mk in cox_specs:
    hr, lo, hi, p, n_m, ev_m = cox_ph_breslow(sub_df[tc], sub_df[ec], sub_df[covs])
    row_lbl = f"{lbl} (n={n_m}, {ev_m} ev)"
    rtxt = f"{hr:.2f} [{lo:.2f}–{hi:.2f}]   p = {p:.4f}{star_str(p)}"
    print(f"  {row_lbl:42s} | HR={hr:.3f} [{lo:.2f}, {hi:.2f}] p={p:.4f}")
    cox_items.append((row_lbl, hr, lo, hi, rtxt, col, mk))

yf5 = np.arange(len(cox_items))
ax5F.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
for i in range(len(cox_items)):
    if i % 2 == 0:
        ax5F.axhspan(i - 0.45, i + 0.45, color="#F4F6F7", alpha=0.85, zorder=0)
ax5F.axvline(1.0, color=INK, lw=1.0, ls="--", alpha=0.75, zorder=1)
for i, (_, hr, lo, hi, rtxt, col, mk) in enumerate(cox_items):
    ax5F.plot([lo, hi], [i, i], color=col, lw=2.1, zorder=3)
    ax5F.plot([lo, lo], [i - 0.11, i + 0.11], color=col, lw=1.5, zorder=3)
    ax5F.plot([hi, hi], [i - 0.11, i + 0.11], color=col, lw=1.5, zorder=3)
    ax5F.scatter([hr], [i], color=col, edgecolor="white", linewidth=0.8, marker=mk, s=56 if mk == "D" else 46, zorder=4)
    ax5F.text(1.40, i, rtxt, va="center", ha="left", fontsize=6.85, fontweight="bold", color=col)

ax5F.text(1.40, -0.78, "HR [95% CI]          P-value", va="center", ha="left", fontsize=6.9, fontweight="bold", color=INK)
ax5F.set_yticks(yf5); ax5F.set_yticklabels([x[0] for x in cox_items], fontsize=7.0, fontweight="bold")
ax5F.invert_yaxis()
ax5F.set_ylim(len(cox_items) - 0.45, -1.05)
ax5F.set_xlim(0.82, 1.92)
ax5F.set_xlabel("Hazard Ratio per 1-SD Increase in Frozen Axis1c (95% CI)")
ax5F.set_title("F   GSE39582 External OS & Stage II–III RFS Cox Models", loc="left", pad=9)

for ext in ["png", "svg", "pdf"]:
    _lbls_5f = [t.get_text() for t in ax5F.get_yticklabels()]
    if any(" (n=" in s or " (n =" in s for s in _lbls_5f):
        ax5F.set_yticklabels([s.replace(" (n=", "\n(n=").replace(" (n =", "\n(n =") for s in _lbls_5f], fontsize=6.9, fontweight="bold", linespacing=1.08)
    fig5.savefig(FIG_DIR / f"Figure5_TCGA_Clinical_Integration.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig5)
print(f"  Saved Figure5_TCGA_Clinical_Integration.{{png,svg}} in {time.time()-t0:.1f}s.")
