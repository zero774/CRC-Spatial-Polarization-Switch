# Epithelial states and opposing patterns of protein complex dependency in colorectal cancer cell lines and patient-derived organoids

Reproducible multi-omics analysis, supplementary table export, and figure-generation code for the study identifying opposing patterns of relative protein-complex dependency between **CRSP-Mediator 2** (invasive-front-high pole) and **t-SNARE (`STX4`–`SNAP23`)** (crypt-stem-high pole) across non-overlapping 2D cancer cell lines, 3D patient-derived organoids (PDOs), spatial transcriptomics, bulk proteomics, drug sensitivity screens, and clinical cohorts.

---

## 1. Repository Structure

```text
06_reproducible_release/
├── README.md
├── requirements.txt
├── run_pipeline.py
├── signatures/
│   └── Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt
├── scripts/
│   ├── 01_analysis/
│   │   ├── step2a_scrna_purify_and_gate0_2d.py
│   │   ├── step3b_clean_axes_corum_benchmark.py
│   │   ├── step8b_stage1_5_fisher_perm10k.py
│   │   ├── step4b_invfront_complexes_final_verdict.py
│   │   ├── step5a_phase2_robustness_and_switch.py
│   │   ├── step5c_tri_drug_screen_gdsc2_prism24q2_oslo620.py
│   │   ├── step5d_prism24q2_tri_drug_and_slc35f2_audit.py
│   │   ├── step6_phase2c_final_closure.py
│   │   ├── step9_stage2_cptac2_stage3_gse39582.py
│   │   └── step9b_stage3_gse39582_only.py
│   ├── 02_figures/
│   │   ├── render_fig1_medonc.py                        # Figure 1
│   │   ├── render_fig2_fig3_medonc.py                   # Figures 2 & 3
│   │   └── render_fig4_fig5_medonc.py                   # Figures 4 & 5
│   └── export_esm1_medonc.py                            # Online Resource 1 (ESM_1.xlsx)
├── source_data/                                         # Frozen intermediate & source tables
└── figures/                                             # Publication-ready vector PDF & 300-dpi PNG
```

---

## 2. Frozen Gene Signatures

`signatures/Frozen_CRC_InvFront_Signatures_v1_disjoint.gmt` contains the four stroma-purified, mutually disjoint epithelial gene sets used throughout the study:
- `InvFront_Tier2_Disjoint` (36 genes; primary invasive-front signature)
- `InvFront_Tier1_lfc075_Disjoint` (18 genes)
- `InvFront_Tier1_lfc050_Disjoint` (34 genes)
- `Core_NoRibo_Disjoint` (37 genes)

The canonical epithelial polarity axis is defined as:
`Axis1c = zRank(InvFront_Tier2_Disjoint) - zRank(PureStem)`, where `PureStem` comprises 11 canonical crypt/stemness markers (`LGR5`, `ASCL2`, `SMOC2`, `KLF5`, `EPCAM`, `DSG2`, `NOX1`, `TSPAN8`, `RBM47`, `MUC12`, `SLC12A2`).

---

## 3. Required Public Datasets & Accessions

Full end-to-end execution from raw files requires downloading the following publicly available datasets:

1. **Spatial Transcriptomics & scRNA-seq**: GEO `GSE225857` (`GSM7058754`, `GSM7058755`, `GSM7058756`, `GSM7058759`) and Nature 2026 supplementary tables (`41586_2026_10344_MOESM3_ESM.xlsx`).
2. **2D CRISPR & Multi-Omics**: DepMap Public `26Q3` (`CRISPRGeneEffect.csv`, `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`, `OmicsSomaticMutations.csv`, `PortalOmicsCNGeneLog2.csv`, `Model.csv`).
3. **3D Organoid (PDO) CRISPR & Genomics**: Sanger Organoid CRISPR Fitness Scores (`sanger_Organoids_fitness_scores_20260723.zip`), `Nature_All_132_Models.csv`, and `Nature_Tables.zip`.
4. **Protein Complex Annotations**: CORUM 5.3 (`corum_humanComplexes.txt`).
5. **Proteomics**: CCLE Quantitative Proteomics (`protein_quant_current_normalized.csv.gz`) and CPTAC-2 COAD (`coad_cptac_2019` from cBioPortal).
6. **Pharmacological Screens**: GDSC2 (`GDSC2_fitted_dose_response_27Oct23.xlsx`), PRISM Public `24Q2` (`Repurposing_Public_24Q2_*`), and Oslo CRC 620 Drug Sensitivity (`Tables_S1_S7.xlsx`).
7. **Clinical Cohorts**: TCGA-COADREAD (`coadread_tcga_pan_can_atlas_2018` from cBioPortal) and GEO `GSE39582`.

---

## 4. Environment Setup & Path Configuration

```bash
pip install -r requirements.txt
```

> **Path Note**: The canonical scripts in `scripts/01_analysis/` and `scripts/02_figures/` preserve the exact `BASE = Path(r"D:\CRC_Spatial_Project")` and `DB_ROOT = Path(r"D:\ABC\00_Public_Raw_Databases")` paths used to generate the published figures and `source_data/` tables. If running on a different machine, update `BASE` and `DB_ROOT` at the top of each script to point to your local data directories.

---

## 5. Reproduction Workflow

Verify that all scripts are present and inspect the exact execution sequence:
```bash
python run_pipeline.py --dry-run
```

Reproduce all intermediate tables and all 5 figures end-to-end:
```bash
python run_pipeline.py --mode all
```

Re-render Figures 1–5 only (using the pre-computed tables in `05_phase0_mining/results/` or `source_data/`):
```bash
python run_pipeline.py --mode figures
```
