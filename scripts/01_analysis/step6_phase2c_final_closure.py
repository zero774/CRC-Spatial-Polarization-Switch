import gzip, io, json, re, time, openpyxl
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import stats
from scipy.io import mmread

t0 = time.time()

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
CRC_AXIS = BASE / r"00_data\cleaned\02_Inputs\CRC\Model_Axis.csv"
GDSC2_FP = BASE / r"00_data\raw\GDSC\GDSC2_fitted_dose_response_27Oct23.xlsx"
OSLO_FP = Path(r"D:\ABC\00_Public_Raw_Databases\06_Published_Organoid_And_Subtype_Resources\Tables_S1_S7.xlsx")
C4_DIR = BASE / r"01_raw_geo\GSM7058759"
TCGA_ROOT = BASE / r"05_phase0_mining\inputs\TCGA_COADREAD"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"

PROLIF = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
MED_ALL = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4", "MED6", "MED7"]
MED_NP = ["MED15", "MED16", "MED18", "MED23", "MED24", "MED7"]
TSNARE = ["STX4", "SNAP23"]
COG_ALL = ["COG1", "COG2", "COG3", "COG4", "COG5", "COG6", "COG7", "COG8"]

norm_id = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
zscore = lambda s: (s - s.mean()) / s.std() if pd.notna(s.std()) and s.std() > 0 else s * 0.0

def sp_pair(a, b, min_n=10):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p), int(m.sum())

def partial_sp(y, x, cov_df, min_n=12):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(cov_df.apply(pd.to_numeric, errors="coerce")).dropna()
    n = len(df)
    cols = [c for c in cov_df.columns if c in df.columns and df[c].nunique() > 1]
    if n < max(min_n, len(cols) + 5) or df["x"].std() == 0 or df["y"].std() == 0:
        return np.nan, np.nan, n
    ry, rx = stats.rankdata(df["y"].to_numpy(float)), stats.rankdata(df["x"].to_numpy(float))
    Z = np.column_stack([np.ones(n)] + [stats.rankdata(df[c].to_numpy(float)) for c in cols])
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(n - Z.shape[1] - 1, 1)
    return float(r), float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r**2, 1e-15))), df=dof)), n

def logrank(t, e, g):
    t, e, g = np.asarray(t, float), np.asarray(e, int), np.asarray(g, int)
    ok = np.isfinite(t) & (t >= 0) & np.isin(e, [0, 1]) & np.isin(g, [0, 1])
    t, e, g = t[ok], e[ok], g[ok]
    O1 = E1 = V1 = 0.0
    for ut in np.unique(t[e == 1]):
        ar = t >= ut
        nt, n1 = ar.sum(), (ar & (g == 1)).sum()
        dt, d1 = ((t == ut) & (e == 1)).sum(), ((t == ut) & (e == 1) & (g == 1)).sum()
        if nt <= 1: continue
        O1 += d1; E1 += dt * (n1 / nt)
        V1 += (n1 * (nt - n1) * dt * (nt - dt)) / (nt**2 * (nt - 1.0))
    return (float(((O1 - E1)**2) / V1), float(stats.chi2.sf(((O1 - E1)**2) / V1, 1))) if V1 > 0 else (np.nan, np.nan)

def cox_fit(times, events, X_df):
    df = X_df.apply(pd.to_numeric, errors="coerce").copy()
    df["_t"], df["_e"] = pd.to_numeric(times, errors="coerce"), pd.to_numeric(events, errors="coerce")
    df = df.dropna(); df = df[df["_t"] > 0].sort_values("_t", ascending=False)
    cols = [c for c in X_df.columns if df[c].nunique() > 1]
    n, p = len(df), len(cols)
    if n < p + 15 or df["_e"].sum() < 10: return None
    t, e, X = df["_t"].to_numpy(float), df["_e"].to_numpy(int), df[cols].to_numpy(float)
    beta = np.zeros(p)
    _, f_idx, cnts = np.unique(-t, return_index=True, return_counts=True)
    for _ in range(30):
        w = np.exp(np.clip(X @ beta, -30, 30))
        S0 = np.cumsum(w)
        S1 = np.cumsum(w[:, None] * X, axis=0)
        S2 = np.cumsum(w[:, None, None] * (X[:, :, None] * X[:, None, :]), axis=0)
        grad, hess = np.zeros(p), np.zeros((p, p))
        for fi, cnt in zip(f_idx, cnts):
            li = fi + cnt - 1
            em = e[fi:li+1] == 1
            dk = em.sum()
            if dk == 0: continue
            mx = S1[li] / S0[li]
            grad += X[fi:li+1][em].sum(axis=0) - dk * mx
            hess += dk * (S2[li] / S0[li] - np.outer(mx, mx))
        step = np.linalg.solve(hess + 1e-8 * np.eye(p), grad)
        beta += step
        if np.max(np.abs(step)) < 1e-7: break
    se = np.sqrt(np.maximum(np.diag(np.linalg.pinv(hess)), 1e-18))
    return pd.DataFrame({"Feature": cols, "HR": np.exp(beta), "CI_lo": np.exp(beta - 1.96*se), "CI_hi": np.exp(beta + 1.96*se), "p": 2*stats.norm.sf(np.abs(beta/se))}), n, int(e.sum())

def km_xy(t, e):
    order = np.argsort(t); t, e = np.asarray(t, float)[order], np.asarray(e, int)[order]
    xs, ys, s = [0.0], [1.0], 1.0
    for ut in np.unique(t[e == 1]):
        nr, d = (t >= ut).sum(), ((t == ut) & (e == 1)).sum()
        if nr > 0:
            s *= (1.0 - d / nr); xs.extend([ut, ut]); ys.extend([ys[-1], s])
    xs.append(float(t.max())); ys.append(s)
    return np.array(xs), np.array(ys)

sigs = {l.split("\t")[0]: l.rstrip("\r\n").split("\t")[2:] for l in open(GMT_FP, encoding="utf-8")}
INV_T2 = sigs["InvFront_Tier2_Disjoint"]

# === [1/4] YM155 vs ABCB1 / SLC35F2 / BIRC5 Audit ===
print("====================================================================")
print("[1/4] YM155 (Sepantronium bromide) vs ABCB1 / SLC35F2 / BIRC5 Audit")
print("====================================================================")
axis_df = pd.read_csv(CRC_AXIS)
ach_col = next((c for c in axis_df.columns if axis_df[c].astype(str).str.startswith("ACH-").any()), axis_df.columns[0])
crc_ids = set(axis_df[ach_col].dropna().astype(str).str.strip())

er = pd.read_csv(DEPMAP_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", low_memory=False)
if "IsDefaultEntryForModel" in er.columns:
    er = er[er["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
id_e = "ModelID" if "ModelID" in er.columns else er.columns[0]
e2 = er[er[id_e].isin(crc_ids)].set_index(id_e)
e2 = e2.drop(columns=[c for c in e2.columns if not pd.api.types.is_numeric_dtype(e2[c]) or c in {"Unnamed: 0","SequencingID","ModelConditionID","IsDefaultEntryForModel","IsDefaultEntryForMC"}], errors="ignore")
e2.columns = [c.split(" (")[0].strip() for c in e2.columns]
e2 = e2.loc[:, ~e2.columns.duplicated()]

rk2 = e2.loc[:, (e2 > 0).mean(axis=0) >= 0.20].rank(axis=1, pct=True)
zr2 = (rk2 - rk2.mean(axis=0)) / rk2.std(axis=0).replace(0, np.nan)
sc2 = pd.DataFrame({
    "Axis1c": zr2[[g for g in INV_T2 if g in zr2.columns]].mean(axis=1) - zr2[[g for g in STEM if g in zr2.columns]].mean(axis=1),
    "Prolif": zr2[[g for g in PROLIF if g in zr2.columns]].mean(axis=1),
}, index=e2.index)

m_df = pd.read_csv(DEPMAP_DIR / "Model.csv", low_memory=False)
n2m = {}
for _, r in m_df[m_df["ModelID"].isin(sc2.index)].iterrows():
    mid = str(r["ModelID"]).strip(); n2m[norm_id(mid)] = mid
    for c in ["StrippedCellLineName","CellLineName","CCLEName","SangerModelID","COSMICID"]:
        if c in r and pd.notna(r[c]):
            v = str(r[c]).strip()
            if v.endswith(".0"): v = v[:-2]
            n2m[norm_id(v)] = mid; n2m[norm_id(v.split("_")[0])] = mid

wb_o = openpyxl.load_workbook(OSLO_FP, read_only=True, data_only=True); ws_o = wb_o["S7"]; it_o = ws_o.iter_rows(values_only=True)
next(it_o); hdr_o = [str(x).strip() if x else "" for x in next(it_o)]
odf = pd.DataFrame([r for r in it_o if r and r[0]], columns=hdr_o); wb_o.close()
odf["MID"] = odf[hdr_o[0]].map(lambda x: n2m.get(norm_id(x)))
ym_c = next(c for c in hdr_o if "sepantronium" in c.lower())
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
        if mid in sc2.index: g_rows.append((mid, -float(r[iic])))
wb_g.close()
gym = pd.DataFrame(g_rows, columns=["MID","Sens"]).groupby("MID")["Sens"].mean()

cov_ym = pd.DataFrame({"Prolif": sc2["Prolif"], "SLC35F2": e2["SLC35F2"], "BIRC5": e2["BIRC5"], "ABCB1": e2["ABCB1"]}, index=e2.index)
for name, vec in [("Oslo YM155 (DSS)", oym), ("GDSC2 YM155 (-IC50)", gym)]:
    r_ab, p_ab, n_ab = sp_pair(vec, e2.reindex(vec.index)["ABCB1"])
    r1, p1, n1 = partial_sp(vec, sc2["Axis1c"], cov_ym[["ABCB1"]])
    r2, p2, n2 = partial_sp(vec, sc2["Axis1c"], cov_ym)
    print(f"  {name:20s} | vs ABCB1: r={r_ab:+.3f} (p={p_ab:.2e}, n={n_ab}) | Axis1c|ABCB1: pr={r1:+.3f} (p={p1:.5f}) | Axis1c|ALL(4 covs): pr={r2:+.3f} (p={p2:.5f}, n={n2})")

# === [2/4] C4 (GSM7058759) Spatial Back-Projection ===
print("\n====================================================================")
print("[2/4] Spatial Back-Projection on GSM7058759 (C4 Muscularis Invasion)")
print("====================================================================")
find1 = lambda d, pats: next((m[0] for p in pats if (m := list(d.glob(p)))), None)
mtx_fp = find1(C4_DIR, ["*matrix.mtx.gz", "*matrix.mtx"])
bc_fp  = find1(C4_DIR, ["*barcodes.tsv.gz", "*barcodes.tsv"])
ft_fp  = find1(C4_DIR, ["*features.tsv.gz", "*features.tsv"])
pos_fp = find1(C4_DIR, ["*tissue_positions_list.csv*"])
sf_fp  = find1(C4_DIR, ["*scalefactors_json.json*"])
img_fp = find1(C4_DIR, ["*tissue_hires_image.png.gz", "*tissue_hires_image.png"])

with (gzip.open(mtx_fp, "rb") if mtx_fp.suffix == ".gz" else open(mtx_fp, "rb")) as f:
    mat = mmread(f).tocsr()
bcs = pd.read_csv(bc_fp, header=None, sep="\t")[0].astype(str).tolist()
fts = pd.read_csv(ft_fp, header=None, sep="\t")
genes = fts[1].astype(str).tolist() if fts.shape[1] >= 2 else fts[0].astype(str).tolist()
with (gzip.open(sf_fp, "rt") if sf_fp.suffix == ".gz" else open(sf_fp, "rt")) as f:
    scale = float(json.load(f)["tissue_hires_scalef"])
with (gzip.open(pos_fp, "rt", encoding="utf-8", errors="ignore") if pos_fp.suffix == ".gz" else open(pos_fp, "rt")) as f:
    has_hdr = "barcode" in f.readline().lower()
pos = pd.read_csv(pos_fp, header=0 if has_hdr else None)
pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"][:pos.shape[1]]
for nc in ["in_tissue", "pxl_row", "pxl_col"]: pos[nc] = pd.to_numeric(pos[nc], errors="coerce")
pos = pos[pos["in_tissue"] == 1].set_index("barcode")
bc2i = {b: i for i, b in enumerate(bcs)}
vbcs = [b for b in pos.index if b in bc2i]
pos = pos.loc[vbcs].copy()
pos["x"], pos["y"] = pos["pxl_col"] * scale, pos["pxl_row"] * scale
smat = mat[:, [bc2i[b] for b in vbcs]].tocsr()
lib = np.asarray(smat.sum(axis=0)).ravel().astype(float)
g2r = {}
for i, g in enumerate(genes):
    if g not in g2r: g2r[g] = i

get_lcp = lambda g: np.log1p(smat[g2r[g], :].toarray().ravel().astype(float) / np.maximum(lib, 1.0) * 10000.0) if g in g2r else np.zeros(len(vbcs))
def sc_sp(gl):
    pr = [g for g in gl if g in g2r]
    a = np.vstack([get_lcp(g) for g in pr])
    sd = np.where(a.std(axis=1, keepdims=True) > 0, a.std(axis=1, keepdims=True), 1.0)
    return ((a - a.mean(axis=1, keepdims=True)) / sd).mean(axis=0), len(pr)

pos["InvT2"], n_ic4 = sc_sp(INV_T2)
pos["PureStem"], n_sc4 = sc_sp(STEM)
pos["Axis1c"] = pos["InvT2"] - pos["PureStem"]
for mk in ["EPCAM", "MUC2", "DES", "COL1A1", "LAMC2", "TGFBI", "LGR5"]: pos[mk] = get_lcp(mk)

tum = pos[(pos["EPCAM"] >= pos["EPCAM"].median()) & (pos["MUC2"] < pos["MUC2"].quantile(0.75))].copy()
print(f"  C4 in-tissue spots={len(pos)} | Tumor spots={len(tum)} | InvT2={n_ic4}/{len(INV_T2)}, Stem={n_sc4}/{len(STEM)}")
for mk in ["LAMC2", "TGFBI", "LGR5", "COL1A1", "DES", "MUC2", "EPCAM"]:
    r, p, _ = sp_pair(tum["Axis1c"], tum[mk])
    print(f"    C4 Tumor-spot Spearman(Axis1c, {mk:6s}) = {r:+.3f} (p={p:.2e})")

inv_if = tum[(tum["DES"] >= tum["DES"].quantile(0.75)) | (tum["COL1A1"] >= tum["COL1A1"].quantile(0.75))]
core_sp = tum[(tum["DES"] <= tum["DES"].quantile(0.50)) & (tum["COL1A1"] <= tum["COL1A1"].quantile(0.50))]
_, u_p = stats.mannwhitneyu(inv_if["Axis1c"], core_sp["Axis1c"])
print(f"  C4 Invasive-interface (DES/COL1A1 Q4, n={len(inv_if)}, mean={inv_if['Axis1c'].mean():+.3f}) vs Core (n={len(core_sp)}, mean={core_sp['Axis1c'].mean():+.3f}): Mann-Whitney p={u_p:.2e}")
m_hi, m_lo = tum[tum["DES"] >= tum["DES"].quantile(0.75)], tum[tum["DES"] <= tum["DES"].quantile(0.25)]
_, p_des = stats.mannwhitneyu(m_hi["Axis1c"], m_lo["Axis1c"])
print(f"  C4 Muscularis-invading (DES Q4, n={len(m_hi)}, mean={m_hi['Axis1c'].mean():+.3f}) vs DES Q1 (n={len(m_lo)}, mean={m_lo['Axis1c'].mean():+.3f}): Mann-Whitney p={p_des:.2e}")

with (gzip.open(img_fp, "rb") if img_fp.suffix == ".gz" else open(img_fp, "rb")) as f:
    img = np.array(Image.open(io.BytesIO(f.read())))
fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=200)
for ax, (title, col, cmap) in zip(axes.ravel(), [
    ("H&E Histology (GSM7058759 C4)", None, None),
    ("Frozen Axis1c (InvFront - PureStem)", "Axis1c", "RdBu_r"),
    ("LAMC2 (Invasive Front Anchor)", "LAMC2", "magma"),
    ("MUC2 (Normal Crypts / Mucosa)", "MUC2", "viridis"),
    ("COL1A1 (Desmoplastic Stroma)", "COL1A1", "inferno"),
    ("DES (Smooth Muscle / Muscularis)", "DES", "plasma"),
]):
    ax.imshow(img)
    if col is not None:
        v = pos[col].to_numpy()
        kw = dict(vmin=-np.percentile(np.abs(v), 97), vmax=np.percentile(np.abs(v), 97)) if col == "Axis1c" else dict(vmin=0, vmax=max(np.percentile(v, 98), 0.5))
        sc_p = ax.scatter(pos["x"], pos["y"], c=v, cmap=cmap, s=10, alpha=0.86, edgecolors="none", **kw)
        plt.colorbar(sc_p, ax=ax, fraction=0.042, pad=0.02)
    ax.set_title(title, fontsize=11, fontweight="bold"); ax.axis("off")
plt.tight_layout()
fig_c4 = OUT_DIR / "Fig_C4_Spatial_Projection.png"
plt.savefig(fig_c4, bbox_inches="tight"); plt.close()
print(f"  Saved C4 spatial figure: {fig_c4}")

# === [3/4] TCGA-COADREAD Clinical, Stage, Subtype, Hypoxia & Survival ===
print("\n====================================================================")
print("[3/4] TCGA-COADREAD Clinical, Stage, Subtype & Survival Validation")
print("====================================================================")
mrna_fp = next(TCGA_ROOT.rglob("data_mrna_seq_v2_rsem.txt"))
pat_fp  = next(TCGA_ROOT.rglob("data_clinical_patient.txt"))
samp_fp = next(TCGA_ROOT.rglob("data_clinical_sample.txt"))
hyp_fp  = next(TCGA_ROOT.rglob("data_clinical_supp_hypoxia.txt"), None)
prot_fp = next(TCGA_ROOT.rglob("data_protein_quantification.txt"), None)

mrna = pd.read_csv(mrna_fp, sep="\t", low_memory=False)
gcol = "Hugo_Symbol" if "Hugo_Symbol" in mrna.columns else mrna.columns[0]
mrna[gcol] = mrna[gcol].astype(str).str.strip()
mrna = mrna[(mrna[gcol] != "") & (mrna[gcol] != "nan")]
pcols = [c for c in mrna.columns if c.startswith("TCGA-") and len(c) >= 15 and c[13:15] == "01"]
mnum = mrna[pcols].apply(pd.to_numeric, errors="coerce")
mnum.index = mrna[gcol].values
mnum = mnum.groupby(level=0).mean().T
mnum["PATIENT_ID"] = [s[:12] for s in mnum.index]
mpat = mnum.groupby("PATIENT_ID").mean()

rk_t = mpat.loc[:, (mpat > 0).mean(axis=0) >= 0.20].rank(axis=1, pct=True)
zr_t = (rk_t - rk_t.mean(axis=0)) / rk_t.std(axis=0).replace(0, np.nan)
inv_t = zr_t[[g for g in INV_T2 if g in zr_t.columns]].mean(axis=1)
stm_t = zr_t[[g for g in STEM if g in zr_t.columns]].mean(axis=1)
prl_t = zr_t[[g for g in PROLIF if g in zr_t.columns]].mean(axis=1)
tsc = pd.DataFrame({"Axis1c": inv_t - stm_t, "InvT2": inv_t, "PureStem": stm_t, "Prolif": prl_t}, index=mpat.index)
print(f"  TCGA-COADREAD primary tumors scored: n={len(tsc)} patients")

print("  TCGA-COADREAD Anchor Spearman rho:")
anc_line = []
for a in ["LAMC2", "EMP1", "TGFBI", "ANXA1", "MMP7", "LGR5", "ASCL2", "TEAD1", "ABCB1", "MKI67"]:
    if a in mpat.columns:
        r, p, _ = sp_pair(tsc["Axis1c"], np.log2(np.maximum(mpat[a], 0) + 1.0))
        anc_line.append(f"{a}={r:+.3f}")
print("   ", " | ".join(anc_line))

cp = pd.read_csv(pat_fp, sep="\t", comment="#", low_memory=False).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
cs = pd.read_csv(samp_fp, sep="\t", comment="#", low_memory=False)
if "SAMPLE_ID" in cs.columns:
    cs = cs[cs["SAMPLE_ID"].astype(str).str.endswith("-01")].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
else:
    cs = cs.drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
clin = tsc.join(cp, how="inner").join(cs[[c for c in cs.columns if c not in cp.columns]], how="left")

if hyp_fp is not None:
    hf = pd.read_csv(hyp_fp, sep="\t", comment="#", low_memory=False)
    hkey = "PATIENT_ID" if "PATIENT_ID" in hf.columns else hf.columns[0]
    hf["PID"] = hf[hkey].astype(str).str.slice(0, 12)
    hf = hf.drop_duplicates("PID").set_index("PID")
    for c in hf.columns:
        if any(k in c.lower() for k in ["hypox", "buffa", "winter", "ragnum"]):
            r, p, n = sp_pair(clin["Axis1c"], hf.reindex(clin.index)[c])
            print(f"  Hypoxia [{c}]: rho={r:+.3f}, p={p:.2e} (n={n})")

# Parse AJCC Stage & T/N/M
st_col = next((c for c in ["AJCC_PATHOLOGIC_TUMOR_STAGE", "PATH_STAGE"] if c in clin.columns), None)
def map_stage(v):
    s = str(v).upper()
    if "IV" in s: return 4
    if "III" in s: return 3
    if "II" in s: return 2
    if "I" in s: return 1
    return np.nan
clin["Stage_num"] = clin[st_col].map(map_stage) if st_col else np.nan
clin["Stage_High"] = np.where(clin["Stage_num"].isin([3, 4]), 1, np.where(clin["Stage_num"].isin([1, 2]), 0, np.nan))
clin["Age_num"] = pd.to_numeric(clin["AGE"], errors="coerce") if "AGE" in clin.columns else np.nan

st_valid = clin.dropna(subset=["Stage_num"])
print("\n  --- Stage & Pathologic Associations ---")
for st_v in [1, 2, 3, 4]:
    sub = st_valid[st_valid["Stage_num"] == st_v]["Axis1c"]
    print(f"    Stage {st_v} (n={len(sub):3d}): mean={sub.mean():+.3f}, median={sub.median():+.3f}")
s_lo = st_valid[st_valid["Stage_High"] == 0]["Axis1c"]
s_hi = st_valid[st_valid["Stage_High"] == 1]["Axis1c"]
_, p_st = stats.mannwhitneyu(s_hi, s_lo)
r_st, p_str, _ = sp_pair(st_valid["Axis1c"], st_valid["Stage_num"])
print(f"    Stage III/IV vs I/II: Mann-Whitney p={p_st:.4f} | Ordinal Spearman rho={r_st:+.3f} (p={p_str:.4f})")

for tnm_col, hi_pat, lo_pat, lbl in [
    ("PATH_T_STAGE", r"^T[34]", r"^T[12]", "T3/4 vs T1/2"),
    ("PATH_N_STAGE", r"^N[123]", r"^N0", "N+ vs N0"),
    ("PATH_M_STAGE", r"^M1", r"^M0", "M1 vs M0"),
]:
    if tnm_col in clin.columns:
        s = clin[tnm_col].astype(str).str.upper().str.strip()
        hi = clin.loc[s.str.match(hi_pat), "Axis1c"]
        lo = clin.loc[s.str.match(lo_pat), "Axis1c"]
        if len(hi) >= 10 and len(lo) >= 10:
            _, p_tnm = stats.mannwhitneyu(hi, lo)
            print(f"    {lbl:14s}: hi(n={len(hi):3d}, mean={hi.mean():+.3f}) vs lo(n={len(lo):3d}, mean={lo.mean():+.3f}) | p={p_tnm:.4f}")

# Molecular Subtype (CIN, GS, MSI, POLE) & MSI_SCORE_MANTIS
sub_col = next((c for c in ["SUBTYPE", "CANCER_TYPE_DETAILED"] if c in clin.columns), None)
if sub_col:
    print(f"\n  --- Molecular Subtype [{sub_col}] ---")
    grp_vals = []
    for k, grp in clin.dropna(subset=[sub_col]).groupby(sub_col):
        if len(grp) >= 5:
            print(f"    {str(k):22s} (n={len(grp):3d}): mean={grp['Axis1c'].mean():+.3f}, median={grp['Axis1c'].median():+.3f}")
            grp_vals.append(grp["Axis1c"].to_numpy())
    if len(grp_vals) >= 2:
        kw_h, kw_p = stats.kruskal(*grp_vals)
        print(f"    Kruskal-Wallis p={kw_p:.2e}")

for msi_c in ["MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE", "TMB_NONSYNONYMOUS", "ANEUPLOIDY_SCORE", "BUFFAHYPOXIA"]:
    if msi_c in clin.columns:
        r, p, n = sp_pair(clin["Axis1c"], pd.to_numeric(clin[msi_c], errors="coerce"))
        print(f"    Cor(Axis1c, {msi_c:18s}): rho={r:+.3f}, p={p:.2e} (n={n})")

# Survival Analysis (OS, DSS, PFS, DFS)
print("\n  --- Survival Analysis (Univariate Cox, Multivariate Cox [+Age+Stage], Log-Rank) ---")
surv_results = {}
for ep in ["OS", "DSS", "PFS", "DFS"]:
    tc, sc = f"{ep}_MONTHS", f"{ep}_STATUS"
    if tc not in clin.columns or sc not in clin.columns: continue
    t_val = pd.to_numeric(clin[tc], errors="coerce")
    e_val = pd.to_numeric(clin[sc].astype(str).str.split(":").str[0], errors="coerce")
    ok = t_val.notna() & (t_val > 0) & e_val.isin([0, 1]) & clin["Axis1c"].notna()
    sub = clin.loc[ok].copy()
    sub["_t"], sub["_e"] = t_val.loc[ok], e_val.loc[ok].astype(int)
    sub["Axis1c_Z"] = zscore(sub["Axis1c"])
    med_g = (sub["Axis1c"] >= sub["Axis1c"].median()).astype(int)
    q75_g = (sub["Axis1c"] >= sub["Axis1c"].quantile(0.75)).astype(int)
    _, p_lr_med = logrank(sub["_t"], sub["_e"], med_g)
    _, p_lr_q75 = logrank(sub["_t"], sub["_e"], q75_g)
    uni = cox_fit(sub["_t"], sub["_e"], sub[["Axis1c_Z"]])
    multi = cox_fit(sub["_t"], sub["_e"], sub[["Axis1c_Z", "Age_num", "Stage_High"]])
    if uni is not None:
        ur = uni[0].iloc[0]
        m_str = "NA"
        if multi is not None:
            mr = multi[0].iloc[0]
            m_str = f"HR={mr['HR']:.2f} [{mr['CI_lo']:.2f}-{mr['CI_hi']:.2f}], p={mr['p']:.4f} (n={multi[1]}, ev={multi[2]})"
        print(f"    {ep:3s} (n={uni[1]:3d}, ev={uni[2]:3d}) | UniCox(per SD): HR={ur['HR']:.2f} [{ur['CI_lo']:.2f}-{ur['CI_hi']:.2f}], p={ur['p']:.4f} | LR(med) p={p_lr_med:.4f} | LR(Q4) p={p_lr_q75:.4f} | MultiCox(+Age+Stage): {m_str}")
        surv_results[ep] = (sub, p_lr_med, p_lr_q75, ur)

clin.to_csv(OUT_DIR / "step6_tcga_coadread_scores_clinical.csv")

# Plot 2x2 TCGA Clinical Summary Figure
fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=200)
# Panel A: Stage
ax = axes[0, 0]
st_data = [st_valid.loc[st_valid["Stage_num"] == k, "Axis1c"].dropna().values for k in [1, 2, 3, 4]]
ax.boxplot(st_data, tick_labels=["Stage I", "Stage II", "Stage III", "Stage IV"], patch_artist=True,
           boxprops=dict(facecolor="#DCE8F5", color="#2B4C7E"), medianprops=dict(color="#C0392B", lw=2))
ax.set_ylabel("Frozen Axis1c (InvFront - PureStem)")
ax.set_title(f"TCGA-COADREAD AJCC Stage (n={len(st_valid)}, III/IV vs I/II p={p_st:.4f})", fontweight="bold")
# Panel B: Molecular Subtype
ax = axes[0, 1]
if sub_col:
    sub_ord = [k for k in ["COAD_CIN", "READ_CIN", "COAD_GS", "COAD_MSI", "COAD_POLE"] if k in set(clin[sub_col].dropna())]
    if len(sub_ord) < 2:
        sub_ord = [k for k, grp in clin.dropna(subset=[sub_col]).groupby(sub_col) if len(grp) >= 5]
    s_data = [clin.loc[clin[sub_col] == k, "Axis1c"].dropna().values for k in sub_ord]
    ax.boxplot(s_data, tick_labels=[s.replace("COAD_", "").replace("READ_", "R-") for s in sub_ord], patch_artist=True,
               boxprops=dict(facecolor="#F6E3D4", color="#8E44AD"), medianprops=dict(color="#C0392B", lw=2))
    ax.set_title(f"Molecular Subtypes (KW p={kw_p:.2e})", fontweight="bold")
    ax.set_ylabel("Frozen Axis1c")
# Panels C & D: KM curves for OS and DSS (or PFS)
km_eps = [ep for ep in ["DSS", "PFS", "OS"] if ep in surv_results][:2]
for ax, ep in zip([axes[1, 0], axes[1, 1]], km_eps):
    sub, p_med, p_q75, ur = surv_results[ep]
    hi_m = sub["Axis1c"] >= sub["Axis1c"].quantile(0.75)
    x1, y1 = km_xy(sub.loc[hi_m, "_t"], sub.loc[hi_m, "_e"])
    x0, y0 = km_xy(sub.loc[~hi_m, "_t"], sub.loc[~hi_m, "_e"])
    ax.step(x1, y1, where="post", color="#C0392B", lw=2.2, label=f"Axis1c High Q4 (n={hi_m.sum()})")
    ax.step(x0, y0, where="post", color="#2980B9", lw=2.2, label=f"Axis1c Low Q1-Q3 (n={(~hi_m).sum()})")
    ax.set_xlim(0, min(120, float(sub["_t"].max())))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Months"); ax.set_ylabel(f"{ep} Probability")
    ax.set_title(f"TCGA-COADREAD {ep} (Q4 LR p={p_q75:.4f} | Cox HR={ur['HR']:.2f}, p={ur['p']:.4f})", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")
plt.tight_layout()
fig_tcga = OUT_DIR / "Fig_TCGA_COADREAD_Clinical.png"
plt.savefig(fig_tcga, bbox_inches="tight"); plt.close()
print(f"  Saved TCGA clinical figure: {fig_tcga}")

# === [4/4] TCGA-CPTAC Real Patient Mass-Spec Proteomics Validation ===
print("\n====================================================================")
print("[4/4] TCGA-CPTAC Real Patient CRC Proteomics Validation")
print("====================================================================")
if prot_fp is not None and prot_fp.exists():
    pr_df = pd.read_csv(prot_fp, sep="\t", low_memory=False)
    print(f"  Loaded {prot_fp.name}: shape={pr_df.shape} | cols[:6]={list(pr_df.columns)[:6]}")
    print(f"  Sample first 3 gene IDs: {pr_df.iloc[:3, 0].tolist()}")
    id0 = pr_df.columns[0]
    p_samps = [c for c in pr_df.columns if c.startswith("TCGA-")]
    g_raw = pr_df[id0].astype(str).str.strip()
    g_sym = g_raw.str.split("|").str[0].str.strip()
    pnum = pr_df[p_samps].apply(pd.to_numeric, errors="coerce")
    pnum.index = g_sym
    pnum = pnum[(pnum.index != "") & (pnum.index != "nan")].groupby(level=0).mean().T
    pnum["PATIENT_ID"] = [s[:12] for s in pnum.index]
    ppat = pnum.groupby("PATIENT_ID").mean()

    ov_pid = sorted(set(ppat.index) & set(tsc.index))
    print(f"  Matched TCGA-CPTAC CRC patients (RNA + MS Proteomics): n={len(ov_pid)}")
    if len(ov_pid) >= 20:
        px = ppat.loc[ov_pid]
        pz = (px - px.mean(axis=0)) / px.std(axis=0).replace(0, np.nan)
        x_pt = tsc.loc[ov_pid, "Axis1c"]

        inv_pg = [g for g in INV_T2 if g in pz.columns]
        stm_pg = [g for g in STEM if g in pz.columns]
        med_pg = [g for g in MED_ALL if g in pz.columns]
        med_np_pg = [g for g in MED_NP if g in pz.columns]
        tsn_pg = [g for g in TSNARE if g in pz.columns]
        cog_pg = [g for g in COG_ALL if g in pz.columns]
        print(f"  CPTAC Protein Coverage: InvT2={len(inv_pg)}/{len(INV_T2)}, Stem={len(stm_pg)}/{len(STEM)}, MED={len(med_pg)}/10 {med_pg}, tSNARE={tsn_pg}, COG={len(cog_pg)}/8, TEAD1={'TEAD1' in pz.columns}")

        if len(inv_pg) >= 5 and len(stm_pg) >= 3:
            pa = pz[inv_pg].mean(axis=1) - pz[stm_pg].mean(axis=1)
            r, p, n = sp_pair(x_pt, pa)
            print(f"  RNA Axis1c vs Patient Protein Axis1c (n={n}): rho={r:+.3f}, p={p:.2e}")

        p_mods = {}
        if med_pg: p_mods["CPTAC_Prot_MED_All"] = pz[med_pg].mean(axis=1)
        if med_np_pg: p_mods["CPTAC_Prot_MED_NonPan"] = pz[med_np_pg].mean(axis=1)
        if "TEAD1" in pz.columns: p_mods["CPTAC_Prot_TEAD1"] = pz["TEAD1"]
        if tsn_pg: p_mods["CPTAC_Prot_tSNARE"] = pz[tsn_pg].mean(axis=1)
        if cog_pg: p_mods["CPTAC_Prot_COG"] = pz[cog_pg].mean(axis=1)
        if "CPTAC_Prot_MED_All" in p_mods and "CPTAC_Prot_tSNARE" in p_mods:
            p_mods["CPTAC_Prot_Switch_MED_minus_tSNARE"] = zscore(p_mods["CPTAC_Prot_MED_All"]) - zscore(p_mods["CPTAC_Prot_tSNARE"])
        if "CPTAC_Prot_MED_All" in p_mods and "CPTAC_Prot_COG" in p_mods:
            p_mods["CPTAC_Prot_Switch_MED_minus_COG"] = zscore(p_mods["CPTAC_Prot_MED_All"]) - zscore(p_mods["CPTAC_Prot_COG"])
        for k, s in p_mods.items():
            r, p, n = sp_pair(x_pt, s)
            print(f"  {k:36s} vs RNA Axis1c (n={n}): rho={r:+.3f}, p={p:.5f}")

        # Individual key proteins
        print("  Individual CPTAC patient proteins vs RNA Axis1c:")
        for g in MED_ALL + ["TEAD1"] + TSNARE + ["COG1", "COG7", "LAMC2", "TGFBI", "EMP1", "ANXA1", "ABCB1"]:
            if g in px.columns:
                r, p, n = sp_pair(x_pt, px[g], min_n=15)
                if np.isfinite(r):
                    print(f"    {g:8s} (n={n:3d}): rho={r:+.3f}, p={p:.4f}")
        # Post-transcriptional RNA vs Protein check in real patients
        med_in_both = [g for g in med_pg if g in mpat.columns]
        if med_in_both:
            rna_med_pt = zscore(np.log2(np.maximum(mpat.loc[ov_pid, med_in_both], 0) + 1.0)).mean(axis=1)
            r_rm, p_rm, _ = sp_pair(x_pt, rna_med_pt)
            r_mp, p_mp, _ = sp_pair(rna_med_pt, p_mods["CPTAC_Prot_MED_All"])
            print(f"  [Patient Post-transcriptional Check] RNA_MED vs Axis1c: rho={r_rm:+.3f} (p={p_rm:.4f}) | RNA_MED vs Prot_MED: rho={r_mp:+.3f} (p={p_mp:.4f})")
else:
    print("  No data_protein_quantification.txt found.")

print(f"\nAll Phase 2C final closure analyses completed in {time.time()-t0:.1f}s.")
