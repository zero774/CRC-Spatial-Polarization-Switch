import gzip, re, time
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()

BASE = Path(r"D:\CRC_Spatial_Project")
OUT_DIR = BASE / "05_phase0_mining" / "results"
GMT_FP = OUT_DIR / "Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt"
CPTAC_DIR = BASE / "05_phase0_mining" / "inputs" / "CPTAC2_COAD"
GSE_DIR = BASE / "05_phase0_mining" / "inputs" / "GSE39582"

STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
PROLIF = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
MED_8_PRE = ["MED14", "MED15", "MED16", "MED17", "MED18", "MED23", "MED24", "MED4"]
TSNARE_2 = ["STX4", "SNAP23"]

sigs = {l.split("\t")[0]: l.rstrip("\r\n").split("\t")[2:] for l in open(GMT_FP, encoding="utf-8")}
INV_T2 = sigs["InvFront_Tier2_Disjoint"]
zscore = lambda s: (s - s.mean()) / s.std()

def score_axis1c_rnaseq(expr_gene_by_samp):
    f = expr_gene_by_samp[(expr_gene_by_samp > 0).mean(axis=1) >= 0.20]
    rk = f.rank(axis=0, pct=True)
    zr = (rk - rk.mean(axis=1).to_numpy()[:, None]) / rk.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
    inv_g = [g for g in INV_T2 if g in zr.index]
    stm_g = [g for g in STEM if g in zr.index]
    prf_g = [g for g in PROLIF if g in zr.index]
    ax = pd.Series(zr.loc[inv_g].mean(axis=0) - zr.loc[stm_g].mean(axis=0), index=zr.columns, name="Axis1c")
    prf = pd.Series(zr.loc[prf_g].mean(axis=0), index=zr.columns, name="Prolif")
    return ax, prf, len(inv_g), len(stm_g)

def sp_pair(a, b, min_n=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p), int(m.sum())

def partial_sp_raw(y, x, cov_df, min_n=10):
    df = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).join(cov_df.apply(pd.to_numeric, errors="coerce")).dropna()
    n = len(df)
    cols = [c for c in cov_df.columns if df[c].nunique() > 1]
    if n < max(min_n, len(cols) + 4) or df["x"].std() == 0 or df["y"].std() == 0:
        return np.nan, np.nan, n
    ry, rx = stats.rankdata(df["y"].to_numpy(float)), stats.rankdata(df["x"].to_numpy(float))
    Z = np.column_stack([np.ones(n)] + [df[c].to_numpy(float) for c in cols]) if cols else np.ones((n, 1))
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey)
    dof = max(n - len(cols) - 2, 1)
    return float(r), float(2.0 * stats.t.sf(abs(r * np.sqrt(dof / max(1.0 - r**2, 1e-15))), df=dof)), n

def williams_test(x, y1, y2):
    df = pd.DataFrame({"x": x, "y1": y1, "y2": y2}).apply(pd.to_numeric, errors="coerce").dropna()
    n = len(df)
    if n < 8: return np.nan, np.nan, np.nan, n
    rx, r1, r2 = stats.rankdata(df["x"]), stats.rankdata(df["y1"]), stats.rankdata(df["y2"])
    r12, r13, r23 = stats.pearsonr(rx, r1)[0], stats.pearsonr(rx, r2)[0], stats.pearsonr(r1, r2)[0]
    det = 1.0 - r12**2 - r13**2 - r23**2 + 2.0 * r12 * r13 * r23
    rbar = 0.5 * (r12 + r13)
    denom = 2.0 * ((n - 1.0) / (n - 3.0)) * det + (rbar**2) * ((1.0 - r23)**3)
    if denom <= 0: return r12, r13, np.nan, n
    t2 = (r12 - r13) * np.sqrt(((n - 1.0) * (1.0 + r23)) / denom)
    return float(r12), float(r13), float(2.0 * stats.t.sf(abs(t2), df=n - 3)), n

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
# STAGE 2: CPTAC-2 (Vasaikar Cell 2019, cBioPortal) Frozen Verification
# ==============================================================================
print("====================================================================")
print("[STAGE 2] CPTAC-2 Patient TMT Proteomics & RNA Verification")
print("====================================================================")
prot = pd.read_csv(next(CPTAC_DIR.rglob("data_protein_quantification.txt")), sep="\t", low_memory=False)
pg_col = "Hugo_Symbol" if "Hugo_Symbol" in prot.columns else prot.columns[0]
ps_cols = [c for c in prot.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id", "Composite.Element.REF"}]
prot["_s"] = prot[pg_col].astype(str).str.split("|").str[0].str.strip()
p_mat = prot.set_index("_s")[ps_cols].apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()

mrna = pd.read_csv(next(CPTAC_DIR.rglob("data_mrna_seq_v2_rsem.txt")), sep="\t", low_memory=False)
mg_col = "Hugo_Symbol" if "Hugo_Symbol" in mrna.columns else mrna.columns[0]
ms_cols = [c for c in mrna.columns if c not in {"Hugo_Symbol", "Entrez_Gene_Id"}]
m_mat = mrna.set_index(mg_col)[ms_cols].apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()

ax_c2, prf_c2, n_inv_c2, n_stm_c2 = score_axis1c_rnaseq(m_mat)
ov_c2 = sorted(set(p_mat.columns) & set(ax_c2.index))
print(f"  CPTAC-2 matched samples: n={len(ov_c2)} | Axis1c genes={n_inv_c2}/36 InvFront, {n_stm_c2}/11 PureStem")

cs = pd.read_csv(next(CPTAC_DIR.rglob("data_clinical_sample.txt")), sep="\t", comment="#", low_memory=False).drop_duplicates("SAMPLE_ID").set_index("SAMPLE_ID")
cp = pd.read_csv(next(CPTAC_DIR.rglob("data_clinical_patient.txt")), sep="\t", comment="#", low_memory=False).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
c2_meta = pd.DataFrame(index=ov_c2)
c2_meta["Axis1c"] = ax_c2.reindex(ov_c2)
c2_meta["Prolif"] = prf_c2.reindex(ov_c2)
if "MSI_STATUS" in cs.columns:
    msi_s = cs.reindex(ov_c2)["MSI_STATUS"].astype(str).str.upper()
    c2_meta["is_MSI"] = msi_s.map(lambda s: 1.0 if "MSI-H" in s else (0.0 if ("MSS" in s or "MSI-L" in s) else np.nan))
if "STAGE" in cp.columns:
    st_s = cp.reindex(ov_c2)["STAGE"].astype(str).str.upper()
    c2_meta["Stage_High"] = st_s.map(lambda s: 1.0 if ("III" in s or "IV" in s) else (0.0 if ("I" in s or "II" in s) else np.nan))
for mk in ["EPCAM", "COL1A1", "FAP"]:
    if mk in m_mat.index:
        c2_meta[f"rna_{mk}"] = m_mat.loc[mk, ov_c2]

p_sub = p_mat[ov_c2]
pz_c2 = (p_sub - p_sub.mean(axis=1).to_numpy()[:, None]) / p_sub.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
mz_c2 = (m_mat[ov_c2] - m_mat[ov_c2].mean(axis=1).to_numpy()[:, None]) / m_mat[ov_c2].std(axis=1).replace(0, np.nan).to_numpy()[:, None]

med_p_genes = [g for g in MED_8_PRE if g in pz_c2.index]
prot_med8 = pz_c2.loc[med_p_genes].mean(axis=0, skipna=True)
prot_tsn2 = pz_c2.loc[TSNARE_2].mean(axis=0, skipna=True)
prot_sw   = zscore(prot_med8) - zscore(prot_tsn2)

rna_med8  = mz_c2.loc[[g for g in med_p_genes if g in mz_c2.index]].mean(axis=0, skipna=True)
rna_tsn2  = mz_c2.loc[TSNARE_2].mean(axis=0, skipna=True)
rna_sw    = zscore(rna_med8) - zscore(rna_tsn2)

c2_rows = []
print("\n  --- Stage 2 Primary & Subunit Results in CPTAC-2 (n=96) ---")
for label, p_vec, r_vec in [
    ("Prot_MED_8 (8/10 MED)", prot_med8, rna_med8),
    ("Prot_tSNARE_2 (STX4+SNAP23)", prot_tsn2, rna_tsn2),
    ("Prot_Switch (MED8 - tSNARE)", prot_sw, rna_sw),
    ("Prot_STX4", p_sub.loc["STX4"], m_mat.loc["STX4", ov_c2]),
    ("Prot_SNAP23", p_sub.loc["SNAP23"], m_mat.loc["SNAP23", ov_c2]),
    ("Prot_MED14", p_sub.loc["MED14"], m_mat.loc["MED14", ov_c2]),
    ("Prot_MED16", p_sub.loc["MED16"], m_mat.loc["MED16", ov_c2]),
    ("Prot_MED18", p_sub.loc["MED18"], m_mat.loc["MED18", ov_c2]),
    ("Prot_MED23", p_sub.loc["MED23"], m_mat.loc["MED23", ov_c2]),
]:
    rp, pp, np_ = sp_pair(c2_meta["Axis1c"], p_vec)
    rr, pr, nr_ = sp_pair(c2_meta["Axis1c"], r_vec)
    _, _, pw, nw = williams_test(c2_meta["Axis1c"], p_vec, r_vec)
    rm_ctrl, pm_ctrl, _ = partial_sp_raw(p_vec, c2_meta["Axis1c"], pd.DataFrame({"mRNA": r_vec}))
    cov_cols = [c for c in ["rna_EPCAM", "rna_COL1A1", "is_MSI", "Stage_High"] if c in c2_meta.columns]
    rc, pc, nc_ = partial_sp_raw(p_vec, c2_meta["Axis1c"], c2_meta[cov_cols])
    print(f"    {label:28s} | Prot rho={rp:+.3f}(p={pp:.4f},n={np_}) | RNA rho={rr:+.3f}(p={pr:.4f}) | Will_p={pw:.4f} | |RNA pr={rm_ctrl:+.3f}(p={pm_ctrl:.4f}) | |Clin/Str pr={rc:+.3f}(p={pc:.4f},n={nc_})")
    c2_rows.append({"Feature": label, "n": np_, "Prot_rho": rp, "Prot_p": pp, "RNA_rho": rr, "RNA_p": pr,
                    "Williams_p": pw, "Part_rho_ctrl_RNA": rm_ctrl, "Part_p_ctrl_RNA": pm_ctrl,
                    "Part_rho_ctrl_ClinStroma": rc, "Part_p_ctrl_ClinStroma": pc})

if "is_MSI" in c2_meta.columns:
    mss_c2 = c2_meta[c2_meta["is_MSI"] == 0]
    for label, p_vec in [("Prot_MED_8", prot_med8), ("Prot_tSNARE_2", prot_tsn2), ("Prot_Switch", prot_sw), ("Prot_STX4", p_sub.loc["STX4"])]:
        rm, pm, nm = sp_pair(mss_c2["Axis1c"], p_vec.reindex(mss_c2.index))
        print(f"    [CPTAC-2 MSS-only n={nm}] {label:22s}: rho={rm:+.3f}, p={pm:.4f}")

pd.DataFrame(c2_rows).to_csv(OUT_DIR / "step9a_cptac2_verification.csv", index=False)

# ==============================================================================
# STAGE 3: GSE39582 (Marisa PLoS Med 2013, Affymetrix GPL570) External Verification
# ==============================================================================
print("\n====================================================================")
print("[STAGE 3] GSE39582 External Colon Cancer Cohort (GPL570 Microarray)")
print("====================================================================")
mat_gz = GSE_DIR / "GSE39582_series_matrix.txt.gz"
ann_gz = GSE_DIR / "GPL570.annot.gz"

char_rows = {}
expr_lines = []
in_tbl = False
with gzip.open(mat_gz, "rt", encoding="utf-8", errors="ignore") as f:
    for ln in f:
        s = ln.rstrip("\r\n")
        if s.startswith("!Sample_title"):
            titles = [x.strip('"') for x in s.split("\t")[1:]]
        elif s.startswith("!Sample_geo_accession"):
            gsms = [x.strip('"') for x in s.split("\t")[1:]]
        elif s.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in s.split("\t")[1:]]
            key = next((v.split(":")[0].strip() for v in vals if ":" in v), f"char_{len(char_rows)}")
            cleaned = [v.split(":", 1)[1].strip() if ":" in v else v.strip() for v in vals]
            char_rows.setdefault(key, []).append(cleaned)
        elif s == '"ID_REF"' or s.startswith('"ID_REF"\t'):
            in_tbl = True
            expr_lines.append(s)
        elif s == "!series_matrix_table_end":
            in_tbl = False
        elif in_tbl:
            expr_lines.append(s)

clin_gse = pd.DataFrame(index=gsms)
clin_gse["title"] = titles
for key, lists in char_rows.items():
    for idx_k, arr in enumerate(lists):
        cname = key if len(lists) == 1 else f"{key}_{idx_k}"
        clin_gse[cname] = arr

print(f"  GSE39582 total series matrix samples: n={len(clin_gse)}")
print("  Parsed clinical columns:", list(clin_gse.columns))

probe2gene = {}
with gzip.open(ann_gz, "rt", encoding="utf-8", errors="ignore") as f:
    hdr_a = None
    for ln in f:
        if ln.startswith("#") or not ln.strip(): continue
        parts = ln.rstrip("\r\n").split("\t")
        if hdr_a is None:
            hdr_a = parts
            id_i = hdr_a.index("ID") if "ID" in hdr_a else 0
            sym_i = next((i for i, h in enumerate(hdr_a) if "gene symbol" in h.lower()), None)
            continue
        if sym_i is not None and len(parts) > max(id_i, sym_i):
            pid = parts[id_i].strip()
            raw_sym = parts[sym_i].strip()
            if raw_sym and raw_sym != "---":
                sym = raw_sym.split("///")[0].strip()
                if sym: probe2gene[pid] = sym

raw_tbl = pd.read_csv(StringIO("\n".join(expr_lines)), sep="\t", low_memory=False)
pid_col = raw_tbl.columns[0]
raw_tbl["_pid"] = raw_tbl[pid_col].astype(str).str.strip('"').str.strip()
raw_tbl["_gene"] = raw_tbl["_pid"].map(probe2gene)
m_tbl = raw_tbl.dropna(subset=["_gene"]).copy()
samp_cols_gse = [c for c in raw_tbl.columns if c not in {pid_col, "_pid", "_gene"}]
num_expr = m_tbl[samp_cols_gse].apply(pd.to_numeric, errors="coerce")
num_expr["_gene"] = m_tbl["_gene"].values
num_expr["_mean"] = num_expr[samp_cols_gse].mean(axis=1)
g_expr = num_expr.sort_values("_mean", ascending=False).drop_duplicates("_gene").set_index("_gene")[samp_cols_gse]

is_norm = pd.Series(False, index=clin_gse.index)
for c in clin_gse.columns:
    is_norm = is_norm | clin_gse[c].astype(str).str.lower().str.contains(r"\bnormal\b|adjacent normal|mucosa|non-tumor", regex=True, na=False)
prim_ids = [g for g in clin_gse.index[~is_norm] if g in g_expr.columns]
print(f"  GSE39582 excluded normal/non-primary: {int(is_norm.sum())} | Primary CRC analyzed: n={len(prim_ids)}")

g_prim = g_expr[prim_ids].dropna(how="all")
rk_g = g_prim.rank(axis=0, pct=True)
zr_g = (rk_g - rk_g.mean(axis=1).to_numpy()[:, None]) / rk_g.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
inv_g = [g for g in INV_T2 if g in zr_g.index]
stm_g = [g for g in STEM if g in zr_g.index]
prf_g = [g for g in PROLIF if g in zr_g.index]
ax_gse = pd.Series(zr_g.loc[inv_g].mean(axis=0) - zr_g.loc[stm_g].mean(axis=0), index=prim_ids, name="Axis1c")
prf_gse = pd.Series(zr_g.loc[prf_g].mean(axis=0), index=prim_ids, name="Prolif")
print(f"  GSE39582 frozen Axis1c genes: {len(inv_g)}/36 InvFront, {len(stm_g)}/11 PureStem")

df_g = clin_gse.loc[prim_ids].copy()
df_g["Axis1c"] = ax_gse
df_g["Prolif"] = prf_g
for mk in ["COL1A1", "FAP", "EPCAM", "LGR5"]:
    if mk in g_prim.index:
        df_g[f"expr_{mk}"] = g_prim.loc[mk, prim_ids]

st_col = next((c for c in df_g.columns if "tnm" in c.lower() or "stage" in c.lower() or "ajcc" in c.lower()), None)
mmr_col = next((c for c in df_g.columns if "mmr" in c.lower()), None)
cin_col = next((c for c in df_g.columns if "cin" in c.lower()), None)
age_col = next((c for c in df_g.columns if "age" in c.lower()), None)
sex_col = next((c for c in df_g.columns if "sex" in c.lower()), None)
chemo_col = next((c for c in df_g.columns if "chemo" in c.lower()), None)
rfs_ev_col = next((c for c in df_g.columns if "rfs" in c.lower() and "event" in c.lower()), None)
rfs_tm_col = next((c for c in df_g.columns if "rfs" in c.lower() and ("time" in c.lower() or "delay" in c.lower() or "month" in c.lower())), None)
os_ev_col = next((c for c in df_g.columns if "os" in c.lower() and "event" in c.lower()), None)
os_tm_col = next((c for c in df_g.columns if "os" in c.lower() and ("time" in c.lower() or "delay" in c.lower() or "month" in c.lower())), None)

if st_col:
    def parse_stg(v):
        s = str(v).upper().strip()
        if s in {"4", "IV"} or re.search(r"\b(4|IV)\b", s): return 4.0
        if s in {"3", "III"} or re.search(r"\b(3|III)\b", s): return 3.0
        if s in {"2", "II"} or re.search(r"\b(2|II)\b", s): return 2.0
        if s in {"1", "I"} or re.search(r"\b(1|I)\b", s): return 1.0
        return np.nan
    df_g["Stage_num"] = df_g[st_col].map(parse_stg)
    df_g["Stage_High"] = np.where(df_g["Stage_num"].isin([3.0, 4.0]), 1.0, np.where(df_g["Stage_num"].isin([1.0, 2.0]), 0.0, np.nan))

if mmr_col:
    mm_s = df_g[mmr_col].astype(str).str.lower()
    df_g["is_dMMR"] = mm_s.map(lambda s: 1.0 if ("dmmr" in s or "def" in s or "msi" in s) else (0.0 if ("pmmr" in s or "prof" in s or "mss" in s) else np.nan))

if cin_col:
    cn_s = df_g[cin_col].astype(str).str.lower().str.strip()
    df_g["is_CIN_pos"] = cn_s.map(lambda s: 1.0 if (s in {"+", "1", "yes", "pos"} or "pos" in s or "cin+" in s) else (0.0 if (s in {"-", "0", "no", "neg"} or "neg" in s or "cin-" in s) else np.nan))

if age_col:
    df_g["Age"] = pd.to_numeric(df_g[age_col], errors="coerce")
if sex_col:
    df_g["is_Male"] = df_g[sex_col].astype(str).str.lower().map(lambda s: 1.0 if s.startswith("m") else (0.0 if s.startswith("f") else np.nan))
if chemo_col:
    df_g["AdjCT"] = df_g[chemo_col].astype(str).str.lower().map(lambda s: 1.0 if s in {"y", "yes", "1", "true"} else (0.0 if s in {"n", "no", "0", "false"} else np.nan))

print("\n  --- GSE39582 Stroma & Molecular Correlates ---")
for mk in ["expr_COL1A1", "expr_FAP", "expr_EPCAM", "expr_LGR5", "Prolif", "is_dMMR", "is_CIN_pos"]:
    if mk in df_g.columns:
        r, p, n = sp_pair(df_g["Axis1c"], df_g[mk])
        print(f"    {mk:14s} (n={n:3d}): rho={r:+.3f}, p={p:.4e}")

if "Stage_High" in df_g.columns:
    for sub_lbl, m_sub in [("All Staged", df_g.dropna(subset=["Stage_High"])),
                         ("MSS/pMMR Only", df_g[(df_g.get("is_dMMR", pd.Series(np.nan, index=df_g.index)) == 0)].dropna(subset=["Stage_High"]))]:
        hi_v = m_sub.loc[m_sub["Stage_High"] == 1, "Axis1c"]
        lo_v = m_sub.loc[m_sub["Stage_High"] == 0, "Axis1c"]
        _, pmw = stats.mannwhitneyu(hi_v, lo_v)
        rs, ps = stats.spearmanr(m_sub["Axis1c"], m_sub["Stage_num"])
        print(f"    Stage III/IV vs I/II [{sub_lbl:14s}, n={len(m_sub):3d}]: III/IV mean={hi_v.mean():+.3f} vs I/II mean={lo_v.mean():+.3f} | MW p={pmw:.5f} | rho={rs:+.3f}(p={ps:.4f})")

if rfs_ev_col and rfs_tm_col:
    df_g["_rfs_e"] = pd.to_numeric(df_g[rfs_ev_col].astype(str).str.extract(r"([01])")[0], errors="coerce")
    df_g["_rfs_t"] = pd.to_numeric(df_g[rfs_tm_col], errors="coerce")
    for sub_lbl, d_sub in [("All RFS", df_g),
                         ("MSS/pMMR RFS", df_g[df_g.get("is_dMMR", pd.Series(np.nan, index=df_g.index)) == 0]),
                         ("MSS/pMMR Stage II-III RFS", df_g[(df_g.get("is_dMMR", pd.Series(np.nan, index=df_g.index)) == 0) & (df_g.get("Stage_num", pd.Series(np.nan, index=df_g.index)).isin([2.0, 3.0]))])]:
        hr_u, lo_u, hi_u, pu, nu, eu = cox_ph_breslow(d_sub["_rfs_t"], d_sub["_rfs_e"], d_sub[["Axis1c"]])
        covs_base = [c for c in ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"] if c in d_sub.columns]
        hr_a, lo_a, hi_a, pa, na_, ea_ = cox_ph_breslow(d_sub["_rfs_t"], d_sub["_rfs_e"], d_sub[covs_base])
        covs_full = [c for c in ["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male", "AdjCT", "expr_COL1A1"] if c in d_sub.columns]
        hr_f, lo_f, hi_f, pf, nf_, ef_ = cox_ph_breslow(d_sub["_rfs_t"], d_sub["_rfs_e"], d_sub[covs_full])
        print(f"    RFS [{sub_lbl:25s}]: Uni n={nu}(ev={eu}) HR={hr_u:.2f}[{lo_u:.2f}-{hi_u:.2f}] p={pu:.4f} | ClinAdj n={na_}(ev={ea_}) HR={hr_a:.2f}[{lo_a:.2f}-{hi_a:.2f}] p={pa:.4f} | +AdjCT/COL1A1 n={nf_}(ev={ef_}) HR={hr_f:.2f}[{lo_f:.2f}-{hi_f:.2f}] p={pf:.4f}")

if os_ev_col and os_tm_col:
    df_g["_os_e"] = pd.to_numeric(df_g[os_ev_col].astype(str).str.extract(r"([01])")[0], errors="coerce")
    df_g["_os_t"] = pd.to_numeric(df_g[os_tm_col], errors="coerce")
    hr_ou, lo_ou, hi_ou, pou, nou, eou = cox_ph_breslow(df_g["_os_t"], df_g["_os_e"], df_g[["Axis1c"]])
    print(f"    OS  [All OS                   ]: Uni n={nou}(ev={eou}) HR={hr_ou:.2f}[{lo_ou:.2f}-{hi_ou:.2f}] p={pou:.4f}")

df_g.to_csv(OUT_DIR / "step9b_gse39582_scores_clinical.csv")
print(f"\nStage 2 + Stage 3 completed in {time.time()-t0:.1f}s.")
