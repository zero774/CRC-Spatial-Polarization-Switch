import time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
rng = np.random.default_rng(20261130)

BASE = Path(r"D:\CRC_Spatial_Project")
INP_DIR = BASE / "05_phase0_mining" / "inputs"
OUT_DIR = BASE / "05_phase0_mining" / "results"
DEPMAP_DIR = BASE / "00_data" / "raw" / "DepMap_Public_26Q3"
DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")
PDO_META_FP = DB_ROOT / r"06_Published_Organoid_And_Subtype_Resources\Nature_All_132_Models.csv"
SANGER_FIT_ZIP = DB_ROOT / r"03_Independent_Validation_CRISPR_MultiOmics\Sanger_CRISPR_Organoids\sanger_Organoids_fitness_scores_20260723.zip"

ax2 = pd.read_csv(OUT_DIR / "step3b_axes_2d_ranknorm.csv", index_col=0)
ax3 = pd.read_csv(OUT_DIR / "step3b_axes_3d_ranknorm.csv", index_col=0)
c2_ids, c3_ids = ax2.index.tolist(), ax3.index.tolist()
n2, n3 = len(c2_ids), len(c3_ids)

c2_raw = pd.read_csv(DEPMAP_DIR / "CRISPRGeneEffect.csv", low_memory=False)
id_c = "ModelID" if "ModelID" in c2_raw.columns else c2_raw.columns[0]
c2 = c2_raw[c2_raw[id_c].isin(c2_ids)].set_index(id_c).reindex(c2_ids)
c2.columns = [c.split(" (")[0].strip() for c in c2.columns]; c2 = c2.loc[:, ~c2.columns.duplicated()]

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
    c3_sbf_raw = load_sanger_tsv(zf, "Organoids_fitness_scores_scaled_bayesian_factors_20260723.tsv").reindex(c3_ids).reindex(columns=c3_lfc.columns)
    c3_bin = load_sanger_tsv(zf, "Organoids_fitness_scores_binary_matrix_20260723.tsv").reindex(c3_ids).reindex(columns=c3_lfc.columns)

# Explicit single sign-flip audit
b1 = (c3_bin.to_numpy() == 1) & np.isfinite(c3_sbf_raw.to_numpy())
b0 = (c3_bin.to_numpy() == 0) & np.isfinite(c3_sbf_raw.to_numpy())
print(f"[Sign Audit] Raw sBF: Bin1={c3_sbf_raw.to_numpy()[b1].mean():+.3f}, Bin0={c3_sbf_raw.to_numpy()[b0].mean():+.3f} -> multiplied by -1 (negative = lethal).")
c3_sbf = -1.0 * c3_sbf_raw

ov_genes = sorted(set(c2.columns) & set(c3_lfc.columns))
c2, c3_sbf, c3_lfc, c3_bin = c2[ov_genes], c3_sbf[ov_genes], c3_lfc[ov_genes], c3_bin[ov_genes]
n_dep04_2 = (c2 <= -0.4).sum(axis=0); frac04_2 = n_dep04_2 / np.maximum(c2.notna().sum(axis=0), 1)
frac05_2 = (c2 <= -0.5).sum(axis=0) / np.maximum(c2.notna().sum(axis=0), 1)
n_bin_3 = (c3_bin == 1).sum(axis=0); frac_bin_3 = n_bin_3 / np.maximum(c3_bin.notna().sum(axis=0), 1)
pass_g1 = (n_dep04_2 >= 6) & (frac04_2 >= 0.10) & (n_bin_3 >= 5)
is_pan = (frac05_2 >= 0.90) | (frac_bin_3 >= 0.90)
pan_genes = [g for g in ov_genes if is_pan[g]]

pdo_meta = pd.read_csv(PDO_META_FP); pdo_meta["Sanger_ID"] = pdo_meta["Sanger_ID"].astype(str).str.strip()
m3 = pdo_meta[pdo_meta["Sanger_ID"].isin(c3_ids)].drop_duplicates("Sanger_ID").set_index("Sanger_ID").reindex(c3_ids)

Z2 = np.column_stack([np.ones(n2), ax2["Prolif_RankZ"].to_numpy(float), c2[pan_genes].mean(axis=1).to_numpy(float)])
Z3 = np.column_stack([np.ones(n3), ax3["Prolif_RankZ"].to_numpy(float), c3_sbf[pan_genes].mean(axis=1).to_numpy(float),
                      pd.to_numeric(m3["QC_AUROC_min"], errors="coerce").to_numpy(float),
                      m3["Screen_libraries"].astype(str).str.contains("minLib", case=False, na=False).astype(float).to_numpy()])
Q2, _ = np.linalg.qr(Z2)
Q3, _ = np.linalg.qr(Z3)

def proj_unit(mat_or_vec, Q):
    e = mat_or_vec - Q @ (Q.T @ mat_or_vec)
    return e / np.maximum(np.linalg.norm(e, axis=0, keepdims=True), 1e-15)

x2_raw = ax2["Axis1c_InvT2_minus_PureStem"].to_numpy(float)
x3_raw = ax3["Axis1c_InvT2_minus_PureStem"].to_numpy(float)
ex2 = proj_unit(stats.rankdata(x2_raw)[:, None], Q2).ravel()
ex3 = proj_unit(stats.rankdata(x3_raw)[:, None], Q3).ravel()

corum = pd.read_csv(INP_DIR / "corum_humanComplexes.txt", sep="\t", low_memory=False)
ov_set = set(ov_genes)
meta_list, Y2_raw_list, Y3_raw_list, E2_list, E3_list = [], [], [], [], []
for _, row in corum.iterrows():
    if pd.isna(row["subunits_gene_name"]): continue
    subs = sorted({s.strip() for s in str(row["subunits_gene_name"]).split(";") if s.strip()})
    if len(subs) < 3 or len(subs) > 30: continue
    cov = [g for g in subs if g in ov_set]
    if len(cov) / len(subs) < 0.60 or int(pass_g1.loc[cov].sum()) < 2 or float(is_pan.loc[cov].mean()) >= 0.60: continue
    y2v = c2[cov].mean(axis=1).to_numpy(float)
    y3v = c3_sbf[cov].mean(axis=1).to_numpy(float)
    Y2_raw_list.append(y2v); Y3_raw_list.append(y3v)
    E2_list.append(proj_unit(stats.rankdata(y2v)[:, None], Q2).ravel())
    E3_list.append(proj_unit(stats.rankdata(y3v)[:, None], Q3).ravel())
    meta_list.append((int(row["complex_id"]), str(row["complex_name"]), len(cov)))

E2 = np.vstack(E2_list); E3 = np.vstack(E3_list)
M = E2.shape[0]
k2, k3 = Z2.shape[1] - 1, Z3.shape[1] - 1  # number of covariates (2 in 2D, 4 in 3D)
dof2, dof3 = n2 - k2 - 2, n3 - k3 - 2
w2_s, w3_s = np.sqrt(n2 / (n2 + n3)), np.sqrt(n3 / (n2 + n3))

# Fisher z inverse-variance weights for partial correlations: v_i = 1 / (n_i - k_i - 3)
v2_fz, v3_fz = 1.0 / (n2 - k2 - 3), 1.0 / (n3 - k3 - 3)
iv2, iv3 = 1.0 / v2_fz, 1.0 / v3_fz
se_fz_pool = np.sqrt(1.0 / (iv2 + iv3))

def calc_obs_stats(r2, r3):
    r2 = np.clip(r2, -0.999999, 0.999999); r3 = np.clip(r3, -0.999999, 0.999999)
    p2 = 2.0 * stats.t.sf(np.abs(r2) * np.sqrt(dof2 / (1.0 - r2**2)), df=dof2)
    p3 = 2.0 * stats.t.sf(np.abs(r3) * np.sqrt(dof3 / (1.0 - r3**2)), df=dof3)
    z2 = np.sign(r2) * stats.norm.isf(np.clip(p2 / 2.0, 1e-15, 0.5))
    z3 = np.sign(r3) * stats.norm.isf(np.clip(p3 / 2.0, 1e-15, 0.5))
    z_st = w2_s * z2 + w3_s * z3
    p_st = 2.0 * stats.norm.sf(np.abs(z_st))
    # Fisher z fixed-effect meta-analysis
    fz2, fz3 = np.arctanh(r2), np.arctanh(r3)
    fz_pool = (iv2 * fz2 + iv3 * fz3) / (iv2 + iv3)
    r_pool = np.tanh(fz_pool)
    p_fz = 2.0 * stats.norm.sf(np.abs(fz_pool) / se_fz_pool)
    Q_het = iv2 * (fz2 - fz_pool)**2 + iv3 * (fz3 - fz_pool)**2
    p_het = stats.chi2.sf(Q_het, df=1)
    I2 = np.maximum(0.0, (Q_het - 1.0) / np.maximum(Q_het, 1e-12)) * 100.0
    return p2, p3, z_st, p_st, r_pool, fz_pool, p_fz, Q_het, p_het, I2

r2_obs = E2 @ ex2; r3_obs = E3 @ ex3
p2_obs, p3_obs, z_obs, p_st_obs, r_pool_obs, fz_pool_obs, p_fz_obs, Q_obs, p_het_obs, I2_obs = calc_obs_stats(r2_obs, r3_obs)

def bh_fdr(pvals):
    o = np.argsort(pvals); q = np.empty_like(pvals)
    q[o] = np.clip(np.minimum.accumulate((pvals[o] * len(pvals) / np.arange(1, len(pvals) + 1))[::-1])[::-1], 0, 1)
    return q

q_st = bh_fdr(p_st_obs)
q_fz = bh_fdr(p_fz_obs)

# === Fast Vectorized 10,000x Global Permutation (preserving all 747-complex correlation structure) ===
N_PERM = 10000
CHUNK = 1000
abs_z_obs = np.abs(z_obs)
perm_exceed_single = np.zeros(M, dtype=np.int64)
max_abs_z_perm = np.empty(N_PERM, dtype=float)
# Also track empirical correlation-aware FDR at every observed |Z| threshold
sorted_idx = np.argsort(-abs_z_obs)
sorted_thr = abs_z_obs[sorted_idx]
perm_fp_counts = np.zeros(M, dtype=np.float64)

rx2_base = stats.rankdata(x2_raw)
rx3_base = stats.rankdata(x3_raw)

for start in range(0, N_PERM, CHUNK):
    sz = min(CHUNK, N_PERM - start)
    # Generate chunk of random permutations of ranks
    P2_mat = np.column_stack([rng.permutation(rx2_base) for _ in range(sz)])
    P3_mat = np.column_stack([rng.permutation(rx3_base) for _ in range(sz)])
    EX2_p = proj_unit(P2_mat, Q2)
    EX3_p = proj_unit(P3_mat, Q3)
    R2_p = np.clip(E2 @ EX2_p, -0.999999, 0.999999)
    R3_p = np.clip(E3 @ EX3_p, -0.999999, 0.999999)
    P2_p = 2.0 * stats.t.sf(np.abs(R2_p) * np.sqrt(dof2 / (1.0 - R2_p**2)), df=dof2)
    P3_p = 2.0 * stats.t.sf(np.abs(R3_p) * np.sqrt(dof3 / (1.0 - R3_p**2)), df=dof3)
    Z_p = w2_s * np.sign(R2_p) * stats.norm.isf(np.clip(P2_p / 2.0, 1e-15, 0.5)) + \
          w3_s * np.sign(R3_p) * stats.norm.isf(np.clip(P3_p / 2.0, 1e-15, 0.5))
    AZ_p = np.abs(Z_p)
    perm_exceed_single += (AZ_p >= abs_z_obs[:, None]).sum(axis=1)
    max_abs_z_perm[start:start + sz] = AZ_p.max(axis=0)
    # Count false positives >= each threshold across all M complexes using searchsorted
    flat_az = np.sort(AZ_p.ravel())
    pos_idx = np.searchsorted(flat_az, sorted_thr, side="left")
    perm_fp_counts += (flat_az.size - pos_idx)

emp_p_10k = (perm_exceed_single + 1.0) / (N_PERM + 1.0)
maxT_fwer_10k = np.array([(np.sum(max_abs_z_perm >= v) + 1.0) / (N_PERM + 1.0) for v in abs_z_obs])
avg_fp = perm_fp_counts / N_PERM
raw_efdr = np.clip(avg_fp / np.arange(1, M + 1), 0.0, 1.0)
mono_efdr = np.minimum.accumulate(raw_efdr[::-1])[::-1]
emp_fdr_10k = np.empty(M); emp_fdr_10k[sorted_idx] = mono_efdr

# === 2,000x Non-Parametric Bootstrap 95% CI for Pooled Fisher-z Spearman r on Dual-Significant Hits ===
res = pd.DataFrame({
    "id": [m[0] for m in meta_list], "name": [m[1] for m in meta_list], "n_cov": [m[2] for m in meta_list],
    "r2": r2_obs, "p2": p2_obs, "r3s": r3_obs, "p3s": p3_obs,
    "Z_stouffer": z_obs, "p_stouffer": p_st_obs, "q_BH_stouffer": q_st,
    "r_pooled_FZ": r_pool_obs, "p_FZ": p_fz_obs, "q_BH_FZ": q_fz,
    "I2_pct": I2_obs, "p_het": p_het_obs,
    "emp_p_10k": emp_p_10k, "emp_FDR_10k": emp_fdr_10k, "maxT_FWER_10k": maxT_fwer_10k,
})

def part_sp_boot(y, x, Z_mat):
    ry = stats.rankdata(y); rx = stats.rankdata(x)
    # Drop near-constant cols if bootstrap resample produces one
    keep = [0] + [j for j in range(1, Z_mat.shape[1]) if np.std(Z_mat[:, j]) > 1e-9]
    Zk = Z_mat[:, keep]
    ey = ry - Zk @ np.linalg.lstsq(Zk, ry, rcond=None)[0]
    ex = rx - Zk @ np.linalg.lstsq(Zk, rx, rcond=None)[0]
    d = np.linalg.norm(ey) * np.linalg.norm(ex)
    return float(np.dot(ey, ex) / d) if d > 1e-12 else np.nan

hits_mask = (np.sign(res["r2"]) == np.sign(res["r3s"])) & (res["p2"] < 0.05) & (res["p3s"] < 0.05)
hit_indices = np.where(hits_mask)[0]
ci_lo_map, ci_hi_map = {}, {}
N_BOOT = 2000
b_idx2 = rng.integers(0, n2, size=(N_BOOT, n2))
b_idx3 = rng.integers(0, n3, size=(N_BOOT, n3))
for idx_c in hit_indices:
    y2v, y3v = Y2_raw_list[idx_c], Y3_raw_list[idx_c]
    r_boots = np.empty(N_BOOT)
    for bi in range(N_BOOT):
        i2, i3 = b_idx2[bi], b_idx3[bi]
        rb2 = np.clip(part_sp_boot(y2v[i2], x2_raw[i2], Z2[i2]), -0.999, 0.999)
        rb3 = np.clip(part_sp_boot(y3v[i3], x3_raw[i3], Z3[i3]), -0.999, 0.999)
        r_boots[bi] = np.tanh((iv2 * np.arctanh(rb2) + iv3 * np.arctanh(rb3)) / (iv2 + iv3))
    ci_lo_map[idx_c], ci_hi_map[idx_c] = np.nanpercentile(r_boots, [2.5, 97.5])

res["r_pool_Boot95_Lo"] = [ci_lo_map.get(i, np.nan) for i in range(M)]
res["r_pool_Boot95_Hi"] = [ci_hi_map.get(i, np.nan) for i in range(M)]
res.to_csv(OUT_DIR / "step8b_stage1_5_corum_final_audit.csv", index=False)

hits = res.loc[hit_indices].sort_values("p_stouffer").copy()
hits["r_pool_CI95"] = hits.apply(lambda r: f"{r['r_pooled_FZ']:+.3f} [{r['r_pool_Boot95_Lo']:+.3f},{r['r_pool_Boot95_Hi']:+.3f}]", axis=1)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 35)
cols_show = ["id", "name", "r2", "r3s", "r_pool_CI95", "I2_pct", "p_het", "p_stouffer", "q_BH_stouffer", "p_FZ", "q_BH_FZ", "emp_p_10k", "emp_FDR_10k", "maxT_FWER_10k"]
print(f"\n=== Stage 1.5 FINAL AUDIT (N={M} CORUM | Fisher-z Meta + 2000x Boot CI + 10,000x Global Perm) ===")
print(hits[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x) >= 0.001 else f"{x:.2e}"))
print(f"\nSaved to step8b_stage1_5_corum_final_audit.csv | Elapsed: {time.time()-t0:.1f}s.")
