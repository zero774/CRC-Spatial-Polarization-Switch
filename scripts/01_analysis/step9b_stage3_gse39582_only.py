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
GSE_DIR = BASE / "05_phase0_mining" / "inputs" / "GSE39582"

STEM = ["LGR5", "ASCL2", "SMOC2", "KLF5", "EPCAM", "DSG2", "NOX1", "TSPAN8", "RBM47", "MUC12", "SLC12A2"]
PROLIF = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM2", "UBE2C"]
sigs = {l.split("\t")[0]: l.rstrip("\r\n").split("\t")[2:] for l in open(GMT_FP, encoding="utf-8")}
INV_T2 = sigs["InvFront_Tier2_Disjoint"]

def sp_pair(a, b, min_n=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p), int(m.sum())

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

mat_gz = GSE_DIR / "GSE39582_series_matrix.txt.gz"
ann_gz = GSE_DIR / "GPL570.annot.gz"

probe2gene = {}
with gzip.open(ann_gz, "rt", encoding="utf-8", errors="ignore") as f:
    in_ptbl = False; hdr_a = None
    for ln in f:
        s = ln.rstrip("\r\n")
        if s == "!platform_table_begin": in_ptbl = True; continue
        if s == "!platform_table_end": break
        if not in_ptbl: continue
        parts = s.split("\t")
        if hdr_a is None:
            hdr_a = [h.strip().strip('"') for h in parts]
            id_i = hdr_a.index("ID"); sym_i = hdr_a.index("Gene symbol")
            continue
        if len(parts) > max(id_i, sym_i):
            pid = parts[id_i].strip().strip('"'); raw_sym = parts[sym_i].strip().strip('"')
            if raw_sym and raw_sym != "---":
                sym = raw_sym.split("///")[0].strip()
                if sym: probe2gene[pid] = sym

char_rows = {}; expr_lines = []; in_tbl = False
with gzip.open(mat_gz, "rt", encoding="utf-8", errors="ignore") as f:
    for ln in f:
        s = ln.rstrip("\r\n")
        if s.startswith("!Sample_title"): titles = [x.strip('"') for x in s.split("\t")[1:]]
        elif s.startswith("!Sample_geo_accession"): gsms = [x.strip('"') for x in s.split("\t")[1:]]
        elif s.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in s.split("\t")[1:]]
            key = next((v.split(":")[0].strip() for v in vals if ":" in v), f"char_{len(char_rows)}")
            cleaned = [v.split(":", 1)[1].strip() if ":" in v else v.strip() for v in vals]
            char_rows.setdefault(key, []).append(cleaned)
        elif s == '"ID_REF"' or s.startswith('"ID_REF"\t') or s.startswith("ID_REF\t"): in_tbl = True; expr_lines.append(s)
        elif s == "!series_matrix_table_end": in_tbl = False
        elif in_tbl: expr_lines.append(s)

clin_gse = pd.DataFrame(index=gsms); clin_gse["title"] = titles
for key, lists in char_rows.items():
    for idx_k, arr in enumerate(lists):
        clin_gse[key if len(lists) == 1 else f"{key}_{idx_k}"] = arr

print("  dataset column counts:", clin_gse["dataset"].value_counts(dropna=False).to_dict())
is_norm = ~clin_gse["dataset"].astype(str).str.strip().isin(["discovery", "validation"])
prim_ids = list(clin_gse.index[~is_norm])
print(f"  Exact filter: Total={len(clin_gse)} | Non-tumoral excluded={int(is_norm.sum())} | Primary tumors n={len(prim_ids)}")

raw_tbl = pd.read_csv(StringIO("\n".join(expr_lines)), sep="\t", low_memory=False)
pid_col = raw_tbl.columns[0]
genes_mapped = raw_tbl[pid_col].astype(str).str.strip('"').str.strip().map(probe2gene)
keep_m = genes_mapped.notna()
samp_cols = [c for c in raw_tbl.columns if c != pid_col]
num_expr = raw_tbl.loc[keep_m, samp_cols].apply(pd.to_numeric, errors="coerce").copy()
num_expr["_gene"] = genes_mapped.loc[keep_m].values
num_expr["_mean"] = num_expr[samp_cols].mean(axis=1)
g_expr = num_expr.sort_values("_mean", ascending=False).drop_duplicates("_gene").set_index("_gene")[samp_cols]

g_prim = g_expr[prim_ids].dropna(how="all")
rk_g = g_prim.rank(axis=0, pct=True)
zr_g = (rk_g - rk_g.mean(axis=1).to_numpy()[:, None]) / rk_g.std(axis=1).replace(0, np.nan).to_numpy()[:, None]
inv_g = [g for g in INV_T2 if g in zr_g.index]; stm_g = [g for g in STEM if g in zr_g.index]; prf_g = [g for g in PROLIF if g in zr_g.index]

df_g = clin_gse.loc[prim_ids].copy()
df_g["Axis1c"] = zr_g.loc[inv_g].mean(axis=0) - zr_g.loc[stm_g].mean(axis=0)
df_g["Prolif"] = zr_g.loc[prf_g].mean(axis=0)
for mk in ["COL1A1", "FAP", "EPCAM", "LGR5"]:
    if mk in g_prim.index: df_g[f"expr_{mk}"] = g_prim.loc[mk, prim_ids]

def parse_stg(v):
    s = str(v).upper().strip()
    return 4.0 if s in {"4","IV"} else (3.0 if s in {"3","III"} else (2.0 if s in {"2","II"} else (1.0 if s in {"1","I"} else np.nan)))

df_g["Stage_num"] = df_g["tnm.stage"].map(parse_stg)
df_g["Stage_High"] = np.where(df_g["Stage_num"].isin([3.0, 4.0]), 1.0, np.where(df_g["Stage_num"].isin([1.0, 2.0]), 0.0, np.nan))
df_g["is_dMMR"] = df_g["mmr.status"].astype(str).str.lower().str.strip().map(lambda s: 1.0 if "dmmr" in s else (0.0 if "pmmr" in s else np.nan))
df_g["is_CIN_pos"] = df_g["cin.status"].astype(str).str.strip().map(lambda s: 1.0 if s == "+" else (0.0 if s == "-" else np.nan))
df_g["Age"] = pd.to_numeric(df_g["age.at.diagnosis (year)"], errors="coerce")
df_g["is_Male"] = df_g["Sex"].astype(str).str.lower().str.strip().map(lambda s: 1.0 if s.startswith("m") else (0.0 if s.startswith("f") else np.nan))
df_g["AdjCT"] = df_g["chemotherapy.adjuvant"].astype(str).str.upper().str.strip().map(lambda s: 1.0 if s == "Y" else (0.0 if s == "N" else np.nan))
df_g["_rfs_e"] = pd.to_numeric(df_g["rfs.event"], errors="coerce")
df_g["_rfs_t"] = pd.to_numeric(df_g["rfs.delay"], errors="coerce")
df_g["_os_e"] = pd.to_numeric(df_g["os.event"], errors="coerce")
df_g["_os_t"] = pd.to_numeric(df_g["os.delay (months)"], errors="coerce")

print(f"\n  --- Exact Completeness (Primary CRC n={len(df_g)}) ---")
print(f"    Stage valid: {int(df_g['Stage_num'].notna().sum())} | MMR valid: {int(df_g['is_dMMR'].notna().sum())} (pMMR={int((df_g['is_dMMR']==0).sum())}, dMMR={int((df_g['is_dMMR']==1).sum())}) | CIN valid: {int(df_g['is_CIN_pos'].notna().sum())} (CIN+={int((df_g['is_CIN_pos']==1).sum())}, CIN-={int((df_g['is_CIN_pos']==0).sum())}) | RFS valid: {int((df_g['_rfs_t'].notna() & df_g['_rfs_e'].notna()).sum())}")

print("\n  --- Stroma, Subtype & Molecular Correlates (n=566) ---")
for mk in ["expr_COL1A1", "expr_FAP", "expr_EPCAM", "expr_LGR5", "Prolif", "is_dMMR", "is_CIN_pos"]:
    r, p, n = sp_pair(df_g["Axis1c"], df_g[mk])
    print(f"    {mk:14s} (n={n:3d}): rho={r:+.3f}, p={p:.4e}")

for sub_lbl, m_sub in [("All Staged", df_g.dropna(subset=["Stage_High"])),
                     ("MSS/pMMR Only", df_g[(df_g["is_dMMR"] == 0)].dropna(subset=["Stage_High"])),
                     ("CIN+ Only", df_g[(df_g["is_CIN_pos"] == 1)].dropna(subset=["Stage_High"]))]:
    hi_v = m_sub.loc[m_sub["Stage_High"] == 1, "Axis1c"]; lo_v = m_sub.loc[m_sub["Stage_High"] == 0, "Axis1c"]
    _, pmw = stats.mannwhitneyu(hi_v, lo_v); rs, ps = stats.spearmanr(m_sub["Axis1c"], m_sub["Stage_num"])
    print(f"    Stage [{sub_lbl:14s}, n={len(m_sub):3d}]: III/IV({hi_v.mean():+.3f}) vs I/II({lo_v.mean():+.3f}) | MW p={pmw:.5f} | rho={rs:+.3f}(p={ps:.4f})")

for sub_lbl, d_sub in [("All RFS", df_g),
                     ("MSS/pMMR RFS", df_g[df_g["is_dMMR"] == 0]),
                     ("MSS/pMMR Stage II-III RFS", df_g[(df_g["is_dMMR"] == 0) & (df_g["Stage_num"].isin([2.0, 3.0]))])]:
    hr_u, lo_u, hi_u, pu, nu, eu = cox_ph_breslow(d_sub["_rfs_t"], d_sub["_rfs_e"], d_sub[["Axis1c"]])
    hr_a, lo_a, hi_a, pa, na_, ea_ = cox_ph_breslow(d_sub["_rfs_t"], d_sub["_rfs_e"], d_sub[["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"]])
    hr_f, lo_f, hi_f, pf, nf_, ef_ = cox_ph_breslow(d_sub["_rfs_t"], d_sub["_rfs_e"], d_sub[["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male", "AdjCT", "expr_COL1A1"]])
    print(f"    RFS [{sub_lbl:25s}]: Uni n={nu}(ev={eu}) HR={hr_u:.2f}[{lo_u:.2f}-{hi_u:.2f}] p={pu:.4f} | ClinAdj n={na_}(ev={ea_}) HR={hr_a:.2f}[{lo_a:.2f}-{hi_a:.2f}] p={pa:.4f} | +AdjCT/COL1A1 n={nf_}(ev={ef_}) HR={hr_f:.2f}[{lo_f:.2f}-{hi_f:.2f}] p={pf:.4f}")

for sub_lbl, d_sub in [("All OS", df_g), ("MSS/pMMR OS", df_g[df_g["is_dMMR"] == 0])]:
    hr_ou, lo_ou, hi_ou, pou, nou, eou = cox_ph_breslow(d_sub["_os_t"], d_sub["_os_e"], d_sub[["Axis1c"]])
    hr_oa, lo_oa, hi_oa, poa, noa, eoa = cox_ph_breslow(d_sub["_os_t"], d_sub["_os_e"], d_sub[["Axis1c", "Stage_num", "is_dMMR", "Age", "is_Male"]])
    print(f"    OS  [{sub_lbl:25s}]: Uni n={nou}(ev={eou}) HR={hr_ou:.2f}[{lo_ou:.2f}-{hi_ou:.2f}] p={pou:.4f} | ClinAdj n={noa}(ev={eoa}) HR={hr_oa:.2f}[{lo_oa:.2f}-{hi_oa:.2f}] p={poa:.4f}")

df_g.to_csv(OUT_DIR / "step9b_gse39582_scores_clinical.csv")
print(f"\nLocked n=566 GSE39582 saved in {time.time()-t0:.1f}s.")
