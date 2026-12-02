import gzip, io, json, re, time, zipfile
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
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from scipy import stats
from scipy.io import mmread
from scipy.spatial import cKDTree

t0 = time.time()
rng = np.random.default_rng(20261130)

# === Unified Editorial Typography & Palette (Enhanced Readability) ===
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
FIG_DIR = BASE / "05_phase0_mining" / "figures"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
NATURE_ZIP_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_Tables.zip"

STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
sigs = {l.split("\t")[0]: l.rstrip("\r\n").split("\t")[2:] for l in open(GMT_FP, encoding="utf-8")}
INV_T2 = sigs["InvFront_Tier2_Disjoint"]
ANCHORS = ["EMP1", "LAMC2", "ANXA1", "MMP7", "TACSTD2", "KRT17", "LGR5", "ASCL2", "MKI67"]
ANCHOR_SET = set(ANCHORS)

norm_id = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
star_q  = lambda q: "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else ""))

def bh_fdr(pvals):
    p = np.asarray(pvals, float).ravel()
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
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

def draw_raincloud(ax, groups, positions, colors, width=0.33):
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

# ==============================================================================
# 1. FAST LOAD 2D & 3D ANCHOR EXPRESSION (9 GENES ONLY -> ~4s)
# ==============================================================================
ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
c2_ids, c3_ids = ax2.index.tolist(), ax3.index.tolist()
x2_v = ax2["Axis1c_InvT2_minus_PureStem"]
x3_v = ax3["Axis1c_InvT2_minus_PureStem"]

e2_fp = DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
e2_hdr = pd.read_csv(e2_fp, nrows=0).columns.tolist()
keep_e2 = [c for c in e2_hdr if c in {"ModelID", "IsDefaultEntryForModel", e2_hdr[0]} or c.split(" (")[0].strip() in ANCHOR_SET]
er = pd.read_csv(e2_fp, usecols=keep_e2, low_memory=False)
if "IsDefaultEntryForModel" in er.columns:
    er = er[er["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in er.columns else er.columns[0]
e2 = er[er[id_e].isin(c2_ids)].set_index(id_e).reindex(c2_ids)
e2 = e2.drop(columns=["IsDefaultEntryForModel"], errors="ignore")
e2.columns = [c.split(" (")[0].strip() for c in e2.columns]
e2 = e2.loc[:, ~e2.columns.duplicated()]

# Build 3D PDO alias map (83/83 exact alignment)
pdo_meta = pd.read_csv(PDO_META_FP)
pdo_meta["Sanger_ID"] = pdo_meta["Sanger_ID"].astype(str).str.strip()
m3_sub = pdo_meta[pdo_meta["Sanger_ID"].isin(c3_ids)].drop_duplicates("Sanger_ID").set_index("Sanger_ID").reindex(c3_ids)

alias2sid, norm2sid = {}, {}
for sid in c3_ids:
    alias2sid[str(sid).strip()] = sid
    norm2sid[norm_id(sid)] = sid
for col in m3_sub.columns:
    if m3_sub[col].nunique(dropna=True) >= 35:
        for sid, val in m3_sub[col].dropna().items():
            sv = str(val).strip()
            if sv and sv.lower() != "nan":
                alias2sid.setdefault(sv, sid)
                nv = norm_id(sv)
                if len(nv) >= 4:
                    norm2sid.setdefault(nv, sid)

e3_dict = {g: {} for g in ANCHORS}
with zipfile.ZipFile(NATURE_ZIP_FP, "r") as zf:
    xlsx_list = [m for m in zf.namelist() if m.lower().endswith(".xlsx") and not m.startswith("__") and "/~$" not in m]
    for m_name in xlsx_list:
        raw_b = zf.read(m_name)
        wb_m = openpyxl.load_workbook(io.BytesIO(raw_b), read_only=True, data_only=True)
        for sh in wb_m.sheetnames:
            if any(k in sh.lower() for k in ["rnaseq", "tpm", "count", "crispr", "fitness", "lfc", "sbf", "drug", "gsea"]):
                continue
            ws = wb_m[sh]
            for _, r in zip(range(220), ws.iter_rows(values_only=True)):
                vals = [str(x).strip() for x in r if x is not None and str(x).strip() != ""]
                hit_sid = next((alias2sid[v] for v in vals if v in alias2sid), None)
                if hit_sid is None:
                    hit_sid = next((norm2sid[norm_id(v)] for v in vals if norm_id(v) in norm2sid), None)
                if hit_sid is not None:
                    for v in vals:
                        if 4 <= len(v) <= 28 and " " not in v:
                            alias2sid.setdefault(v, hit_sid)
                            nv = norm_id(v)
                            if len(nv) >= 4:
                                norm2sid.setdefault(nv, hit_sid)
        wb_m.close()

    # Stream RNAseq_TPM once and extract only the 9 anchor genes
    for m_name in xlsx_list:
        raw_b = zf.read(m_name)
        wb_m = openpyxl.load_workbook(io.BytesIO(raw_b), read_only=True, data_only=True)
        hit_sh = next((s for s in wb_m.sheetnames if "rnaseq" in s.lower() and "tpm" in s.lower()), None)
        if hit_sh:
            ws = wb_m[hit_sh]
            it = ws.iter_rows(values_only=True)
            top_rows = [next(it) for _ in range(4)]
            best_hr, best_map = 0, {}
            for ir, r in enumerate(top_rows):
                cmap = {}
                for ic, x in enumerate(r):
                    if x is None: continue
                    xs = str(x).strip()
                    sid = alias2sid.get(xs) or norm2sid.get(norm_id(xs))
                    if sid is not None:
                        cmap[ic] = sid
                if len(cmap) > len(best_map):
                    best_hr, best_map = ir, cmap
            # Scan remaining rows (plus any top_rows after best_hr)
            all_stream = list(top_rows[best_hr + 1:])
            def row_iter():
                for r in all_stream: yield r
                for r in it: yield r
            for r in row_iter():
                if not r: continue
                g_hit = None
                for ic in range(min(4, len(r))):
                    v = str(r[ic]).strip() if r[ic] is not None else ""
                    if v in ANCHOR_SET:
                        g_hit = v
                        break
                if g_hit is not None:
                    for ic, sid in best_map.items():
                        if ic < len(r) and r[ic] is not None:
                            try:
                                e3_dict[g_hit].setdefault(sid, []).append(float(r[ic]))
                            except Exception:
                                pass
            wb_m.close()
            break
        wb_m.close()

e3 = pd.DataFrame({g: {sid: float(np.mean(vs)) for sid, vs in d.items()} for g, d in e3_dict.items()}).reindex(c3_ids)

# Compute Panel A correlations & unified 18-test BH-FDR
mat_1a = np.zeros((len(ANCHORS), 2))
pmat_1a = np.ones((len(ANCHORS), 2))
for i, g in enumerate(ANCHORS):
    r2, p2, n2v = sp_pair(x2_v, e2[g])
    r3, p3, n3v = sp_pair(x3_v, e3[g])
    mat_1a[i, 0], pmat_1a[i, 0] = r2, p2
    mat_1a[i, 1], pmat_1a[i, 1] = r3, p3
qmat_1a = bh_fdr(pmat_1a).reshape(len(ANCHORS), 2)

print(f"=== Panel 1A Audit (Matched 3D PDO: {int(e3.notna().any(axis=1).sum())}/83 | 18-Test BH-FDR) ===")
for i, g in enumerate(ANCHORS):
    print(f"  {g:8s} | 2D: rho={mat_1a[i,0]:+.3f}, p={pmat_1a[i,0]:.2e}, q={qmat_1a[i,0]:.2e} ({star_q(qmat_1a[i,0]):3s}) "
          f"| 3D: rho={mat_1a[i,1]:+.3f}, p={pmat_1a[i,1]:.2e}, q={qmat_1a[i,1]:.2e} ({star_q(qmat_1a[i,1]):3s})")

# ==============================================================================
# 2. LOAD VISIUM SPATIAL DATA + EXACT PHYSICAL SCALE CALIBRATION (100 um pitch)
# ==============================================================================
vis_data = {}
print("\n=== Panel 1C-F Visium Spot Audit & Physical Scale Calibration ===")
for cname, folder, mode in [("C1", BASE / r"01_raw_geo\GSM7058756", "C1"), ("C4", BASE / r"01_raw_geo\GSM7058759", "C4")]:
    find1 = lambda pats: next((m[0] for p in pats if (m := list(folder.rglob(p)))), None)
    mtx_fp, bc_fp, ft_fp = find1(["*matrix.mtx.gz"]), find1(["*barcodes.tsv.gz"]), find1(["*features.tsv.gz"])
    pos_fp = find1(["*tissue_positions_list.csv*"])
    img_fp = find1(["*tissue_hires_image.png*", "*tissue_lowres_image.png*"])
    sf_fp  = find1(["*scalefactors_json.json*"])

    with gzip.open(mtx_fp, "rb") as f:
        mat = mmread(f).tocsr()
    bcs = pd.read_csv(bc_fp, header=None, sep="\t")[0].astype(str).tolist()
    genes = pd.read_csv(ft_fp, header=None, sep="\t")[1].astype(str).tolist()
    opener_pos = gzip.open if str(pos_fp).endswith(".gz") else open
    with opener_pos(pos_fp, "rt", encoding="utf-8", errors="ignore") as f:
        has_hdr = "barcode" in f.readline().lower()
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
        tum["is_Front"] = np.where(tum["COL1A1"] >= tum["COL1A1"].quantile(0.75), 1,
                                   np.where(tum["COL1A1"] <= tum["COL1A1"].quantile(0.50), 0, np.nan))
    else:
        tum["is_Front"] = np.where((tum["DES"] >= tum["DES"].quantile(0.75)) | (tum["COL1A1"] >= tum["COL1A1"].quantile(0.75)), 1,
                                   np.where((tum["DES"] <= tum["DES"].quantile(0.50)) & (tum["COL1A1"] <= tum["COL1A1"].quantile(0.50)), 0, np.nan))

    if sf_fp:
        with (gzip.open(sf_fp, "rt", encoding="utf-8") if str(sf_fp).endswith(".gz") else open(sf_fp, "r", encoding="utf-8")) as f_sf:
            sf = json.load(f_sf)
    else:
        sf = {}
    scale = sf.get("tissue_hires_scalef", sf.get("tissue_lowres_scalef", 1.0)) if (img_fp and "hires" in img_fp.name) else sf.get("tissue_lowres_scalef", 1.0)
    if img_fp:
        with (gzip.open(img_fp, "rb") if str(img_fp).endswith(".gz") else open(img_fp, "rb")) as f_im:
            img_arr = np.array(Image.open(f_im).convert("RGB"))
    else:
        img_arr = None

    # Exact Visium physical calibration: nearest-neighbor center-to-center pitch = 100.0 um
    coords_full = np.column_stack([sp_df["pxl_col"].to_numpy(float), sp_df["pxl_row"].to_numpy(float)])
    dists_nn, _ = cKDTree(coords_full).query(coords_full, k=2)
    nn_full_px = float(np.median(dists_nn[:, 1]))
    px_per_mm_pitch = (nn_full_px * scale) * 10.0   # 10 * 100 um = 1,000 um = 1 mm
    spot_diam_full = float(sf.get("spot_diameter_fullres", np.nan))
    spot_diam_hires = spot_diam_full * scale if np.isfinite(spot_diam_full) else np.nan
    px_per_mm_spot65 = (spot_diam_hires / 65.0) * 1000.0 if np.isfinite(spot_diam_hires) else np.nan

    n_tum = len(tum)
    n_core = int((tum["is_Front"] == 0).sum())
    n_frnt = int((tum["is_Front"] == 1).sum())
    n_mid  = int(tum["is_Front"].isna().sum())
    print(f"  {cname}: all_in_tissue={len(sp_df)} | tumor={n_tum} (Core={n_core}, Interface={n_frnt}, Mid-zone excl={n_mid}) "
          f"| hires_spot65um={spot_diam_hires:.2f}px | 1mm_pitch={px_per_mm_pitch:.1f}px (1mm_from_spot65um={px_per_mm_spot65:.1f}px)")

    vis_data[cname] = {
        "all": sp_df, "tum": tum, "img": img_arr, "scale": scale,
        "px_per_mm": px_per_mm_pitch, "n_mid": n_mid,
    }

# Compute Panel B correlations & unified 8-test BH-FDR
sp_marks = ["LAMC2", "COL1A1", "DES", "LGR5"]
b_r = np.zeros((len(sp_marks), 2))
b_p = np.ones((len(sp_marks), 2))
for i, mk in enumerate(sp_marks):
    b_r[i, 0], b_p[i, 0], _ = sp_pair(vis_data["C1"]["tum"]["Axis1c"], vis_data["C1"]["tum"][mk])
    b_r[i, 1], b_p[i, 1], _ = sp_pair(vis_data["C4"]["tum"]["Axis1c"], vis_data["C4"]["tum"][mk])
b_q = bh_fdr(b_p).reshape(len(sp_marks), 2)

print("\n=== Panel 1B Audit (8-Test BH-FDR across C1 & C4 Tumor Spots) ===")
for i, mk in enumerate(sp_marks):
    print(f"  {mk:7s} | C1 (n=811): rho={b_r[i,0]:+.3f}, p={b_p[i,0]:.2e}, q={b_q[i,0]:.2e} ({star_q(b_q[i,0]):3s}) "
          f"| C4 (n=1404): rho={b_r[i,1]:+.3f}, p={b_p[i,1]:.2e}, q={b_q[i,1]:.2e} ({star_q(b_q[i,1]):3s})")

# ==============================================================================
# 3. RENDER FINAL POLISHED FIGURE 1 (ALL 7 AUDIT ITEMS RESOLVED)
# ==============================================================================
fig1 = plt.figure(figsize=(16.5, 16.0), dpi=300)
gs1 = gridspec.GridSpec(3, 24, left=0.055, right=0.978, top=0.945, bottom=0.045, hspace=0.46, wspace=0.45)

# --- Panel A: Cross-Platform Epithelial Anchor Associations (18-Test BH-FDR) ---
ax1A = fig1.add_subplot(gs1[0, 0:10])
im1a = ax1A.imshow(mat_1a, cmap=HM_CMAP, vmin=-0.75, vmax=0.75, aspect="auto")
ax1A.set_xticks([0, 1])
ax1A.set_xticklabels(["2D DepMap\n(n = 58)", "3D Sanger PDO\n(n = 83)"], fontweight="bold", fontsize=8.4)
ax1A.set_yticks(np.arange(len(ANCHORS)))
ax1A.set_yticklabels(ANCHORS, fontweight="bold", fontstyle="italic", fontsize=8.4)
for i in range(len(ANCHORS)):
    for j in range(2):
        v, qv = mat_1a[i, j], qmat_1a[i, j]
        txt_col = "white" if abs(v) >= 0.44 else INK
        ax1A.text(j, i, f"{v:+.2f}{star_q(qv)}", ha="center", va="center", fontsize=8.1, fontweight="bold", color=txt_col)
ax1A.set_xticks(np.arange(-0.5, 2, 1), minor=True)
ax1A.set_yticks(np.arange(-0.5, len(ANCHORS), 1), minor=True)
ax1A.grid(which="minor", color="white", lw=1.8)
ax1A.tick_params(which="minor", bottom=False, left=False)
ax1A.axhline(5.5, color=INK, lw=1.1, alpha=0.55)
ax1A.axhline(7.5, color=INK, lw=1.1, alpha=0.55)
cb1a = plt.colorbar(im1a, ax=ax1A, fraction=0.045, pad=0.04)
cb1a.outline.set_linewidth(0.6)
cb1a.ax.tick_params(labelsize=7.8)
cb1a.set_label("Spearman ρ", fontsize=8.2, fontweight="bold")
ax1A.set_xlabel("BH-FDR (18 tests): *q < 0.05, **q < 0.01, ***q < 0.001", fontsize=7.5, fontweight="normal", color=SLATE, labelpad=6)
ax1A.set_title("A   Cross-Platform Epithelial Anchor Associations", loc="left", pad=10)

# --- Panel B: In Situ Tumor-Spot Marker Concordance (8-Test BH-FDR + Neutral Legend + Larger Badges) ---
ax1B = fig1.add_subplot(gs1[0, 12:24])
yb = np.arange(len(sp_marks))
ax1B.grid(axis="x", color=GRID_COL, lw=0.7, zorder=0)
ax1B.axvline(0, color=INK, lw=0.95, ls="--", alpha=0.65, zorder=1)
for i, mk in enumerate(sp_marks):
    ax1B.axhline(i, color="#F2F4F4", lw=0.9, zorder=0)
    rc1, qc1 = b_r[i, 0], b_q[i, 0]
    rc4, qc4 = b_r[i, 1], b_q[i, 1]
    col = SAPPHIRE if mk == "LGR5" else CRIMSON
    bcol = SKY_LT if mk == "LGR5" else CORAL_LT
    ax1B.plot([rc1, rc4], [i, i], color=bcol, lw=4.8, solid_capstyle="round", zorder=2)
    ax1B.plot([rc1, rc4], [i, i], color=col, lw=1.4, alpha=0.88, zorder=2)
    ax1B.scatter([rc1], [i], s=72, facecolor="white", edgecolor=col, lw=1.75, zorder=3)
    ax1B.scatter([rc4], [i], s=84, facecolor=col, edgecolor=INK, lw=1.0, zorder=4)
    ax1B.text(0.62, i, f"C1: {rc1:+.2f}{star_q(qc1)} | C4: {rc4:+.2f}{star_q(qc4)}", va="center", ha="right",
              fontsize=8.0, fontweight="bold", color=col,
              bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=bcol, lw=0.9))

ax1B.set_yticks(yb)
ax1B.set_yticklabels(sp_marks, fontweight="bold", fontstyle="italic", fontsize=8.6)
ax1B.invert_yaxis()
ax1B.set_xlim(-0.46, 0.64)
ax1B.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
ax1B.set_ylim(3.98, -0.58)
ax1B.set_xlabel("Tumor-Spot Spearman ρ with Spatial Axis1c  (BH-FDR, 8 tests: *q < 0.05, **q < 0.01, ***q < 0.001)", fontsize=8.1)
ax1B.set_title("B   In Situ Tumor-Spot Marker Concordance (GSE225857)", loc="left", pad=10)
# Neutral gray open vs filled circles in legend to decouple case shape from sign color
ax1B.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=NEUTRAL, markeredgewidth=1.7, markersize=7.4, label="Case C1 (n = 811 tumor spots)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=NEUTRAL, markeredgecolor=INK, markersize=7.8, label="Case C4 (n = 1,404 tumor spots)"),
], frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=7.6, ncol=2, loc="lower center", columnspacing=1.1)

# --- Unified Spatial Rows (C/D & E/F): Unified [-0.8, +0.8] Axis1c Scale, True 1 mm Scale Bar, Unified D/F Y-Axis ---
UNIFIED_AXIS_LIM = 0.80
UNIFIED_DF_YLIM  = (-1.40, 1.52)

def draw_spatial_final_row(gs_row, vobj, str_col, str_title, spot_sz,
                           panel_map_title, panel_rc_title, rc_note, core_lbl, front_lbl):
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs1[gs_row, 0:16], wspace=0.22)
    df_all = vobj["all"]; img = vobj["img"]; sc = vobj["scale"]; px_mm = vobj["px_per_mm"]
    xs = df_all["pxl_col"] * sc; ys = df_all["pxl_row"] * sc
    pad = 24
    xmin, xmax = max(0, xs.min() - pad), xs.max() + pad
    ymin, ymax = max(0, ys.min() - pad), ys.max() + pad

    def style_frameless(ax, subtitle):
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymax, ymin)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(subtitle, fontsize=8.3, fontweight="bold", color=SLATE, pad=6)

    # Mini 1: Clean H&E Histology + True Visium 1 mm Scale Bar
    ax_he = fig1.add_subplot(sub_gs[0, 0])
    if img is not None:
        ax_he.imshow(img)
    style_frameless(ax_he, "H&E Histology")
    ax_he.text(0.0, 1.12, panel_map_title, transform=ax_he.transAxes,
               fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")

    # Draw exact 1 mm physical scale bar in bottom-right corner with clean translucent backing
    span_x = xmax - xmin; span_y = ymax - ymin
    bar_x2 = xmax - 0.045 * span_x
    bar_x1 = bar_x2 - px_mm
    bar_y  = ymax - 0.055 * span_y
    box_pad_x = 0.022 * span_x
    box_h     = 0.072 * span_y
    pill = FancyBboxPatch(
        (bar_x1 - box_pad_x, bar_y - 0.048 * span_y),
        px_mm + 2 * box_pad_x, box_h,
        boxstyle="round,pad=0.0,rounding_size=6",
        facecolor="white", edgecolor="#D5D8DC", lw=0.6, alpha=0.88, zorder=5
    )
    ax_he.add_patch(pill)
    ax_he.plot([bar_x1, bar_x2], [bar_y, bar_y], color=INK, lw=2.3, solid_capstyle="butt", zorder=6)
    ax_he.text(0.5 * (bar_x1 + bar_x2), bar_y - 0.012 * span_y, "1 mm",
               ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK, zorder=6)

    # Mini 2: Spatial Axis1c — UNIFIED [-0.80, +0.80] across both C1 and C4
    ax_ax = fig1.add_subplot(sub_gs[0, 1])
    if img is not None:
        ax_ax.imshow(img, alpha=0.22)
    v_ax = np.clip(df_all["Axis1c"], -UNIFIED_AXIS_LIM, UNIFIED_AXIS_LIM)
    sc_a = ax_ax.scatter(xs, ys, c=v_ax, cmap="RdBu_r", vmin=-UNIFIED_AXIS_LIM, vmax=UNIFIED_AXIS_LIM,
                         s=spot_sz, marker="o", edgecolors="none", alpha=0.92, zorder=3)
    style_frameless(ax_ax, "Axis1c (InvFront − PureStem)")
    cb1 = plt.colorbar(sc_a, ax=ax_ax, fraction=0.042, pad=0.03, aspect=22)
    cb1.set_ticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    cb1.outline.set_linewidth(0.55)
    cb1.ax.tick_params(labelsize=7.0, length=2.4)

    # Mini 3: Stroma / Muscularis Marker (inferno dark-field fluorescence)
    ax_st = fig1.add_subplot(sub_gs[0, 2])
    if img is not None:
        ax_st.imshow(img, alpha=0.16)
    v_st = df_all[str_col]
    sc_s = ax_st.scatter(xs, ys, c=v_st, cmap="inferno",
                         vmin=np.percentile(v_st, 2), vmax=np.percentile(v_st, 98.5),
                         s=spot_sz, marker="o", edgecolors="none", alpha=0.95, zorder=3)
    style_frameless(ax_st, str_title)
    cb2 = plt.colorbar(sc_s, ax=ax_st, fraction=0.042, pad=0.03, aspect=22)
    cb2.outline.set_linewidth(0.55)
    cb2.ax.tick_params(labelsize=7.0, length=2.4)

    # Right Column: Raincloud Plot with UNIFIED Y-axis across D & F
    ax_rc = fig1.add_subplot(gs1[gs_row, 17:24])
    tum = vobj["tum"].dropna(subset=["is_Front"])
    g_core = tum.loc[tum["is_Front"] == 0, "Axis1c"].to_numpy()
    g_frnt = tum.loc[tum["is_Front"] == 1, "Axis1c"].to_numpy()
    ax_rc.grid(axis="y", color=GRID_COL, lw=0.7, zorder=0)
    ax_rc.axhline(0, color=SLATE, lw=0.85, ls=":", zorder=1)
    draw_raincloud(ax_rc, [g_core, g_frnt], [1, 2], [SAPPHIRE, CRIMSON], width=0.32)
    ax_rc.set_xticks([1, 2])
    ax_rc.set_xticklabels([f"{core_lbl}\n(n = {len(g_core)})", f"{front_lbl}\n(n = {len(g_frnt)})"],
                          fontweight="bold", fontsize=8.2)
    ax_rc.set_xlim(0.45, 2.55)
    ax_rc.set_ylim(*UNIFIED_DF_YLIM)
    ax_rc.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_rc.text(0.04, 0.96, rc_note, transform=ax_rc.transAxes, va="top", ha="left", fontsize=7.9, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.36", facecolor="white", edgecolor="#D5D8DC", alpha=0.96))
    ax_rc.set_ylabel("Spatial Axis1c", fontsize=8.6)
    ax_rc.set_title(panel_rc_title, loc="left", pad=10)

draw_spatial_final_row(
    1, vis_data["C1"], "COL1A1", "COL1A1 (Stroma, log1p)", 11.0,
    "C   Case C1 Visium Back-Projection (GSM7058756)", "D   C1 Stromal Interface Enrichment",
    "Δ = +0.17 (adj. +0.15)\n500 μm block-boot p = 0.001\nSpot-level MW p = 1.21e-11",
    "Tumor Core", "Stromal Interface"
)
draw_spatial_final_row(
    2, vis_data["C4"], "DES", "DES (Muscularis, log1p)", 6.2,
    "E   Case C4 Visium Back-Projection (GSM7058759)", "F   C4 Muscularis/Stromal Interface",
    "Δ = +0.27 (adj. +0.23)\n500 μm block-boot p = 0.001\nSpot-level MW p = 3.16e-29",
    "Tumor Core", "Invasive Interface"
)

for ext in ["png", "svg"]:
    out_p = FIG_DIR / f"Figure1_Spatial_Epithelial_Validation.{ext}"
    try:
        fig1.savefig(out_p, dpi=300, bbox_inches="tight")
    except OSError:
        alt_p = FIG_DIR / f"Figure1_Spatial_Epithelial_Validation_FINAL.{ext}"
        fig1.savefig(alt_p, dpi=300, bbox_inches="tight")
        print(f"  [Notice] {out_p.name} was locked by another app; saved to {alt_p.name}")
plt.close(fig1)
print(f"\nSaved Final Polished Figure 1 cleanly in {time.time()-t0:.1f}s.")

