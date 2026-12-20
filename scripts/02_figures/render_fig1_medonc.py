"""Render Figure 1 (Medical Oncology v2) with member-gene markers, lowercase labels, and zero OOB clipping."""
import gzip, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from scipy import stats
from scipy.io import mmread
from scipy.spatial import cKDTree

t0 = time.time()
rng = np.random.default_rng(20261130)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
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

CRIMSON  = "#D64550"
CORAL_LT = "#F5B7B1"
SAPPHIRE = "#2471A3"
SKY_LT   = "#AED6F1"
NEUTRAL  = "#4A5568"
SLATE    = "#566573"
INK      = "#1C2833"
GRID_COL = "#EBEDEF"

HM_CMAP = LinearSegmentedColormap.from_list(
    "nature_hm", ["#154360", "#2471A3", "#AED6F1", "#F8F9F9", "#F5B7B1", "#D64550", "#7B241C"]
)

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
REV_DIR = BASE / "09_Medical_Oncology_Revision"
SCR_DIR = REV_DIR / "scripts"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"

STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
sigs = {l.split("\t")[0]: l.rstrip("\r\n").split("\t")[2:] for l in open(GMT_FP, encoding="utf-8")}
INV_T2 = sigs["InvFront_Tier2_Disjoint"]
AXIS1C_MEMBERS = set(INV_T2) | set(STEM)
ANCHORS = ["EMP1", "LAMC2", "ANXA1", "MMP7", "TACSTD2", "KRT17", "LGR5", "ASCL2", "MKI67"]
ANCHOR_SET = set(ANCHORS)

star_q = lambda q: "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else ""))

def bh_fdr(pvals):
    p = np.asarray(pvals, float).ravel()
    m = len(p)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m, float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out

def sp_pair(a, b, min_n=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p), int(m.sum())

def draw_raincloud(ax, groups, positions, colors, width=0.32):
    for vals, pos, col in zip(groups, positions, colors):
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        if len(v) < 5: continue
        kde = stats.gaussian_kde(v, bw_method=0.35)
        yg = np.linspace(np.percentile(v, 1), np.percentile(v, 99), 120)
        dens = kde(yg); dens = dens / dens.max() * (width * 0.95)
        ax.fill_betweenx(yg, pos - 0.04 - dens, pos - 0.04, facecolor=col, edgecolor=col, alpha=0.32, lw=1.0, zorder=2)
        bp = ax.boxplot([v], positions=[pos + 0.05], widths=0.14, patch_artist=True, showfliers=False, zorder=4)
        for box in bp["boxes"]:
            box.set_facecolor(col); box.set_edgecolor(INK); box.set_linewidth(0.95); box.set_alpha(0.88)
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(1.65)
        for wh in bp["whiskers"] + bp["caps"]:
            wh.set_color(INK); wh.set_linewidth(0.85)
        jit = rng.uniform(0.14, 0.25, size=len(v))
        ax.scatter(np.full(len(v), pos) + jit, v, s=7.5, color=col, alpha=0.40, edgecolors="none", zorder=3)

# 1. Load 2D & 3D anchor expression
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
c2_ids, c3_ids = ax2.index.tolist(), ax3.index.tolist()
x2_v, x3_v = ax2["Axis1c_InvT2_minus_PureStem"], ax3["Axis1c_InvT2_minus_PureStem"]

e2_fp = DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
e2_hdr = pd.read_csv(e2_fp, nrows=0).columns.tolist()
keep_e2 = [c for c in e2_hdr if c in {"ModelID", "IsDefaultEntryForModel", e2_hdr[0]} or c.split(" (")[0].strip() in ANCHOR_SET]
er = pd.read_csv(e2_fp, usecols=keep_e2, low_memory=False)
if "IsDefaultEntryForModel" in er.columns:
    er = er[er["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in er.columns else er.columns[0]
e2 = er[er[id_e].isin(c2_ids)].set_index(id_e).reindex(c2_ids).drop(columns=["IsDefaultEntryForModel"], errors="ignore")
e2.columns = [c.split(" (")[0].strip() for c in e2.columns]
e2 = e2.loc[:, ~e2.columns.duplicated()]

e3_full = pd.read_pickle(OUT_DIR / "cache_pdo3d_log2tpm.pkl")
if len(set(c3_ids) & set(e3_full.columns)) > len(set(c3_ids) & set(e3_full.index)):
    e3_full = e3_full.T
e3 = e3_full.reindex(c3_ids)[[g for g in ANCHORS if g in e3_full.columns]]

mat_1a = np.zeros((len(ANCHORS), 2)); pmat_1a = np.ones((len(ANCHORS), 2))
for i, g in enumerate(ANCHORS):
    mat_1a[i, 0], pmat_1a[i, 0], _ = sp_pair(x2_v, e2[g])
    mat_1a[i, 1], pmat_1a[i, 1], _ = sp_pair(x3_v, e3[g])
qmat_1a = bh_fdr(pmat_1a).reshape(len(ANCHORS), 2)

# 2. Load Visium C1 & C4
vis_data = {}
for cname, folder, mode in [("C1", BASE / r"01_raw_geo\GSM7058756", "C1"), ("C4", BASE / r"01_raw_geo\GSM7058759", "C4")]:
    find1 = lambda pats: next((m[0] for p in pats if (m := list(folder.rglob(p)))), None)
    mtx_fp, bc_fp, ft_fp = find1(["*matrix.mtx.gz"]), find1(["*barcodes.tsv.gz"]), find1(["*features.tsv.gz"])
    pos_fp = find1(["*tissue_positions_list.csv*"])
    img_fp = find1(["*tissue_hires_image.png*", "*tissue_lowres_image.png*"])
    sf_fp  = find1(["*scalefactors_json.json*"])
    with gzip.open(mtx_fp, "rb") as f: mat = mmread(f).tocsr()
    bcs = pd.read_csv(bc_fp, header=None, sep="\t")[0].astype(str).tolist()
    genes = pd.read_csv(ft_fp, header=None, sep="\t")[1].astype(str).tolist()
    op = gzip.open if str(pos_fp).endswith(".gz") else open
    with op(pos_fp, "rt", encoding="utf-8", errors="ignore") as f: has_hdr = "barcode" in f.readline().lower()
    pos = pd.read_csv(pos_fp, header=0 if has_hdr else None)
    pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"][:pos.shape[1]]
    pos = pos[pd.to_numeric(pos["in_tissue"], errors="coerce") == 1].set_index("barcode")
    bc2i = {b: i for i, b in enumerate(bcs)}
    vbcs = [b for b in pos.index if b in bc2i]
    smat = mat[:, [bc2i[b] for b in vbcs]].tocsr()
    lib = np.asarray(smat.sum(axis=0)).ravel().astype(float)
    g2r = {}
    for idx_g, g in enumerate(genes):
        if g not in g2r: g2r[g] = idx_g
    get_lcp = lambda g: np.log1p(smat[g2r[g], :].toarray().ravel().astype(float) / np.maximum(lib, 1.0) * 10000.0) if g in g2r else np.zeros(len(vbcs))
    def sc_sp(gl):
        pr = [g for g in gl if g in g2r]
        a = np.vstack([get_lcp(g) for g in pr])
        sd = np.where(a.std(axis=1, keepdims=True) > 0, a.std(axis=1, keepdims=True), 1.0)
        return ((a - a.mean(axis=1, keepdims=True)) / sd).mean(axis=0)
    sp_df = pd.DataFrame({
        "Axis1c": sc_sp(INV_T2) - sc_sp(STEM),
        "EPCAM": get_lcp("EPCAM"), "MUC2": get_lcp("MUC2"),
        "COL1A1": get_lcp("COL1A1"), "DES": get_lcp("DES"), "LAMC2": get_lcp("LAMC2"), "LGR5": get_lcp("LGR5"),
        "pxl_row": pos.loc[vbcs, "pxl_row"].to_numpy(float),
        "pxl_col": pos.loc[vbcs, "pxl_col"].to_numpy(float),
    }, index=vbcs)
    tum = sp_df[(sp_df["EPCAM"] >= sp_df["EPCAM"].median()) & (sp_df["MUC2"] < sp_df["MUC2"].quantile(0.75))].copy()
    if mode == "C1":
        tum["is_Front"] = np.where(tum["COL1A1"] >= tum["COL1A1"].quantile(0.75), 1, np.where(tum["COL1A1"] <= tum["COL1A1"].quantile(0.50), 0, np.nan))
    else:
        tum["is_Front"] = np.where((tum["DES"] >= tum["DES"].quantile(0.75)) | (tum["COL1A1"] >= tum["COL1A1"].quantile(0.75)), 1,
                                   np.where((tum["DES"] <= tum["DES"].quantile(0.50)) & (tum["COL1A1"] <= tum["COL1A1"].quantile(0.50)), 0, np.nan))
    sf = json.load(gzip.open(sf_fp, "rt", encoding="utf-8") if str(sf_fp).endswith(".gz") else open(sf_fp, "r", encoding="utf-8")) if sf_fp else {}
    scale = sf.get("tissue_hires_scalef", sf.get("tissue_lowres_scalef", 1.0)) if (img_fp and "hires" in img_fp.name) else sf.get("tissue_lowres_scalef", 1.0)
    with (gzip.open(img_fp, "rb") if str(img_fp).endswith(".gz") else open(img_fp, "rb")) as f_im:
        img_arr = np.array(Image.open(f_im).convert("RGB"))
    coords_full = np.column_stack([sp_df["pxl_col"].to_numpy(float), sp_df["pxl_row"].to_numpy(float)])
    dists_nn, _ = cKDTree(coords_full).query(coords_full, k=2)
    px_per_mm = (float(np.median(dists_nn[:, 1])) * scale) * 10.0
    vis_data[cname] = {"all": sp_df, "tum": tum, "img": img_arr, "scale": scale, "px_per_mm": px_per_mm}

sp_marks = ["LAMC2", "COL1A1", "DES", "LGR5"]
b_r = np.zeros((len(sp_marks), 2)); b_p = np.ones((len(sp_marks), 2))
for i, mk in enumerate(sp_marks):
    b_r[i, 0], b_p[i, 0], _ = sp_pair(vis_data["C1"]["tum"]["Axis1c"], vis_data["C1"]["tum"][mk])
    b_r[i, 1], b_p[i, 1], _ = sp_pair(vis_data["C4"]["tum"]["Axis1c"], vis_data["C4"]["tum"][mk])
b_q = bh_fdr(b_p).reshape(len(sp_marks), 2)

# 3. Render Figure 1 (v2: 9.6 in wide, lowercase labels, member daggers, zero OOB)
fig1 = plt.figure(figsize=(9.6, 10.2), dpi=300)
gs1 = gridspec.GridSpec(3, 24, left=0.075, right=0.98, top=0.945, bottom=0.045, hspace=0.46, wspace=0.45)

# Panel a
ax1a = fig1.add_subplot(gs1[0, 0:10])
im1a = ax1a.imshow(mat_1a, cmap=HM_CMAP, vmin=-0.75, vmax=0.75, aspect="auto")
ax1a.set_xticks([0, 1])
ax1a.set_xticklabels(["2D DepMap\n(n = 58)", "3D Sanger PDO\n(n = 83)"], fontweight="bold", fontsize=8.8)
anchor_lbls = [f"{g}\u2020" if g in AXIS1C_MEMBERS else g for g in ANCHORS]
ax1a.set_yticks(np.arange(len(ANCHORS)))
ax1a.set_yticklabels(anchor_lbls, fontweight="bold", fontstyle="italic", fontsize=8.8)
for i in range(len(ANCHORS)):
    for j in range(2):
        v, qv = mat_1a[i, j], qmat_1a[i, j]
        ax1a.text(j, i, f"{v:+.2f}{star_q(qv)}", ha="center", va="center", fontsize=8.4, fontweight="bold",
                  color="white" if abs(v) >= 0.44 else INK)
ax1a.set_xticks(np.arange(-0.5, 2, 1), minor=True); ax1a.set_yticks(np.arange(-0.5, len(ANCHORS), 1), minor=True)
ax1a.grid(which="minor", color="white", lw=1.8); ax1a.tick_params(which="minor", bottom=False, left=False)
ax1a.axhline(5.5, color=INK, lw=1.1, alpha=0.55); ax1a.axhline(7.5, color=INK, lw=1.1, alpha=0.55)
cb1a = plt.colorbar(im1a, ax=ax1a, fraction=0.048, pad=0.04)
cb1a.outline.set_linewidth(0.6); cb1a.ax.tick_params(labelsize=8.0)
cb1a.set_label("Spearman \u03c1", fontsize=8.6, fontweight="bold")
ax1a.set_xlabel("\u2020Axis1c member gene | BH-FDR (18 tests)", fontsize=8.0, fontweight="normal", color=SLATE, labelpad=6)
ax1a.set_title("a   Cross-Platform Epithelial Anchor Associations", loc="left", pad=10)

# Panel b
ax1b = fig1.add_subplot(gs1[0, 13:24])
yb = np.arange(len(sp_marks))
ax1b.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
ax1b.axvline(0, color=INK, lw=0.95, ls="--", alpha=0.65, zorder=1)
for i, mk in enumerate(sp_marks):
    ax1b.axhline(i, color="#F2F4F4", lw=0.9, zorder=0)
    rc1, qc1, rc4, qc4 = b_r[i, 0], b_q[i, 0], b_r[i, 1], b_q[i, 1]
    col, bcol = (SAPPHIRE, SKY_LT) if mk == "LGR5" else (CRIMSON, CORAL_LT)
    ax1b.plot([rc1, rc4], [i, i], color=bcol, lw=4.8, solid_capstyle="round", zorder=2)
    ax1b.plot([rc1, rc4], [i, i], color=col, lw=1.4, alpha=0.88, zorder=2)
    ax1b.scatter([rc1], [i], s=72, facecolor="white", edgecolor=col, lw=1.75, zorder=3)
    ax1b.scatter([rc4], [i], s=84, facecolor=col, edgecolor=INK, lw=1.0, zorder=4)
    ax1b.text(0.84, i, f"C1: {rc1:+.2f}{star_q(qc1)} | C4: {rc4:+.2f}{star_q(qc4)}", va="center", ha="right",
              fontsize=7.9, fontweight="bold", color=col,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=bcol, lw=0.9))
sp_lbls = [f"{mk}\u2020" if mk in AXIS1C_MEMBERS else mk for mk in sp_marks]
ax1b.set_yticks(yb); ax1b.set_yticklabels(sp_lbls, fontweight="bold", fontstyle="italic", fontsize=8.8)
ax1b.invert_yaxis(); ax1b.set_xlim(-0.46, 0.86); ax1b.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4]); ax1b.set_ylim(3.98, -0.58)
ax1b.set_xlabel("Tumor-Spot Spearman \u03c1 (\u2020Axis1c member; 8-test BH-FDR)", fontsize=8.4)
ax1b.set_title("b   In Situ Tumor-Spot Marker Concordance (GSE225857)", loc="left", pad=10)
ax1b.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=NEUTRAL, markeredgewidth=1.7, markersize=7.4, label="Case C1 (n = 811)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=NEUTRAL, markeredgecolor=INK, markersize=7.8, label="Case C4 (n = 1,404)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=8.0, ncol=2, loc="lower center", columnspacing=1.1)

UNIFIED_AXIS_LIM = 0.65
UNIFIED_DF_YLIM  = (-1.85, 1.65)
audit_rows = []

def draw_spatial_row(gs_row, vobj, str_col, str_title, spot_sz, panel_map_title, panel_rc_title, rc_note, core_lbl, front_lbl, panel_key):
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs1[gs_row, 0:15], wspace=0.22)
    df_all = vobj["all"]; img = vobj["img"]; sc = vobj["scale"]; px_mm = vobj["px_per_mm"]
    xs = df_all["pxl_col"] * sc; ys = df_all["pxl_row"] * sc
    pad = 24
    xmin, xmax = max(0, xs.min() - pad), xs.max() + pad
    ymin, ymax = max(0, ys.min() - pad), ys.max() + pad

    def style_frameless(ax, subtitle):
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymax, ymin)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(subtitle, fontsize=8.6, fontweight="bold", color=SLATE, pad=6)

    ax_he = fig1.add_subplot(sub_gs[0, 0])
    ax_he.imshow(img)
    style_frameless(ax_he, "H&E Histology")
    ax_he.text(0.0, 1.12, panel_map_title, transform=ax_he.transAxes, fontsize=10.2, fontweight="bold", color=INK, ha="left", va="bottom")
    span_x = xmax - xmin; span_y = ymax - ymin
    bar_x2 = xmax - 0.045 * span_x; bar_x1 = bar_x2 - px_mm; bar_y = ymax - 0.055 * span_y
    box_pad_x = 0.022 * span_x; box_h = 0.078 * span_y
    ax_he.add_patch(FancyBboxPatch((bar_x1 - box_pad_x, bar_y - 0.052 * span_y), px_mm + 2 * box_pad_x, box_h,
                                   boxstyle="round,pad=0.0,rounding_size=6", facecolor="white", edgecolor="#D5D8DC", lw=0.6, alpha=0.88, zorder=5))
    ax_he.plot([bar_x1, bar_x2], [bar_y, bar_y], color=INK, lw=2.3, solid_capstyle="butt", zorder=6)
    ax_he.text(0.5 * (bar_x1 + bar_x2), bar_y - 0.012 * span_y, "1 mm", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK, zorder=6)

    ax_ax = fig1.add_subplot(sub_gs[0, 1])
    ax_ax.imshow(img, alpha=0.35)
    sc_a = ax_ax.scatter(xs, ys, c=np.clip(df_all["Axis1c"], -UNIFIED_AXIS_LIM, UNIFIED_AXIS_LIM), cmap="RdBu_r",
                         vmin=-UNIFIED_AXIS_LIM, vmax=UNIFIED_AXIS_LIM, s=spot_sz, marker="o", edgecolors="none", zorder=3)
    style_frameless(ax_ax, "Axis1c")
    cb1 = plt.colorbar(sc_a, ax=ax_ax, fraction=0.045, pad=0.03, aspect=20)
    cb1.set_ticks([-0.6, -0.3, 0.0, 0.3, 0.6]); cb1.outline.set_linewidth(0.55); cb1.ax.tick_params(labelsize=7.8, length=2.4)

    ax_st = fig1.add_subplot(sub_gs[0, 2])
    ax_st.imshow(img, alpha=0.25)
    v_st = df_all[str_col]
    sc_s = ax_st.scatter(xs, ys, c=v_st, cmap="inferno", vmin=np.percentile(v_st, 2), vmax=np.percentile(v_st, 98.5),
                         s=spot_sz, marker="o", edgecolors="none", zorder=3)
    style_frameless(ax_st, str_title)
    cb2 = plt.colorbar(sc_s, ax=ax_st, fraction=0.045, pad=0.03, aspect=20)
    cb2.outline.set_linewidth(0.55); cb2.ax.tick_params(labelsize=7.8, length=2.4)

    ax_rc = fig1.add_subplot(gs1[gs_row, 18:24])
    tum = vobj["tum"].dropna(subset=["is_Front"])
    g_core = tum.loc[tum["is_Front"] == 0, "Axis1c"].to_numpy()
    g_frnt = tum.loc[tum["is_Front"] == 1, "Axis1c"].to_numpy()
    all_v = np.concatenate([g_core, g_frnt])
    oob = int(((all_v < UNIFIED_DF_YLIM[0]) | (all_v > UNIFIED_DF_YLIM[1])).sum())
    audit_rows.append({"panel": panel_key, "source_n": len(all_v), "plotted_n": len(all_v), "visible_n": len(all_v) - oob, "oob_n": oob})

    ax_rc.grid(axis="y", color=GRID_COL, lw=0.7, zorder=0)
    ax_rc.axhline(0, color=SLATE, lw=0.85, ls=":", zorder=1)
    draw_raincloud(ax_rc, [g_core, g_frnt], [1, 2], [SAPPHIRE, CRIMSON], width=0.32)
    ax_rc.set_xticks([1, 2])
    ax_rc.set_xticklabels([f"{core_lbl}\n(n = {len(g_core)})", f"{front_lbl}\n(n = {len(g_frnt)})"], fontweight="bold", fontsize=8.4)
    ax_rc.set_xlim(0.45, 2.55); ax_rc.set_ylim(*UNIFIED_DF_YLIM); ax_rc.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax_rc.text(0.04, 0.96, rc_note, transform=ax_rc.transAxes, va="top", ha="left", fontsize=7.9, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D5D8DC", alpha=0.96))
    ax_rc.set_ylabel("Spatial Axis1c", fontsize=8.8)
    ax_rc.set_title(panel_rc_title, loc="left", pad=10)

draw_spatial_row(
    1, vis_data["C1"], "COL1A1", "COL1A1 (log1p)", 3.5,
    "c   Case C1 Visium (GSM7058756)", "d   C1 Stromal Interface",
    "\u0394 = +0.17 (95% CI [+0.10, +0.23])\nNo-EPCAM adj. \u0394 = +0.16\nMW P = 1.21e-11",
    "Tumor Core", "Stromal Interface", "Fig. 1d (C1 Core+Intf)"
)
draw_spatial_row(
    2, vis_data["C4"], "DES", "DES (log1p)", 2.0,
    "e   Case C4 Visium (GSM7058759)", "f   C4 Invasive Interface",
    "\u0394 = +0.27 (95% CI [+0.19, +0.33])\nNo-EPCAM adj. \u0394 = +0.26\nMW P = 3.16e-29",
    "Tumor Core", "Invasive Interface", "Fig. 1f (C4 Core+Intf)"
)

for ext in ["pdf", "png"]:
    fig1.savefig(REV_DIR / f"Figure1_Spatial_Epithelial_Validation_v2.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig1)
(SCR_DIR / "_fig_audit_1.json").write_text(json.dumps(audit_rows, indent=2), encoding="utf-8")
print(f"Rendered Figure 1 v2 in {time.time()-t0:.1f}s | Audit: {audit_rows}")
