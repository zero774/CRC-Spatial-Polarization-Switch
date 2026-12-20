#!/usr/bin/env python3
"""
Master reproducibility runner for the CRC Invasive-Front Bipolar Dependency Switch study.

Usage:
    python run_pipeline.py --dry-run
    python run_pipeline.py --mode figures
    python run_pipeline.py --mode all
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS_DIR = ROOT / "scripts" / "01_analysis"
FIGURES_DIR = ROOT / "scripts" / "02_figures"

ANALYSIS_STEPS = [
    ("Step 1: scRNA purification & Gate-0 2D axis", ANALYSIS_DIR / "step2a_scrna_purify_and_gate0_2d.py"),
    ("Step 2: Clean axes & 2D/3D CORUM benchmark", ANALYSIS_DIR / "step3b_clean_axes_corum_benchmark.py"),
    ("Step 3: Stage 1.5 2-platform Stouffer + 10,000x permutation", ANALYSIS_DIR / "step8b_stage1_5_fisher_perm10k.py"),
    ("Step 4: Candidate complex final verdict", ANALYSIS_DIR / "step4b_invfront_complexes_final_verdict.py"),
    ("Step 5: Confounder stress-testing & 2,000x bootstrap switch", ANALYSIS_DIR / "step5a_phase2_robustness_and_switch.py"),
    ("Step 6: Tri-library drug triangulation (GDSC2/PRISM24/Oslo)", ANALYSIS_DIR / "step5c_tri_drug_screen_gdsc2_prism24q2_oslo620.py"),
    ("Step 7: PRISM 24Q2 & YM155 transporter/confounder audit", ANALYSIS_DIR / "step5d_prism24q2_tri_drug_and_slc35f2_audit.py"),
    ("Step 8: CPTAC-2 proteomics & TCGA-COADREAD clinical closure", ANALYSIS_DIR / "step6_phase2c_final_closure.py"),
    ("Step 9: CPTAC-2 & GSE39582 verification", ANALYSIS_DIR / "step9_stage2_cptac2_stage3_gse39582.py"),
    ("Step 10: GSE39582 external Cox & MSS stage audit", ANALYSIS_DIR / "step9b_stage3_gse39582_only.py"),
]

FIGURE_STEPS = [
    ("Online Resource 1: Export ESM_1.xlsx (Supplementary Tables S1-S7)", ROOT / "scripts" / "export_esm1_medonc.py"),
    ("Figure 1: Spatial & Epithelial Axis Validation", FIGURES_DIR / "render_fig1_medonc.py"),
    ("Figures 2 & 3: Dual-Platform CORUM Switch & Robustness", FIGURES_DIR / "render_fig2_fig3_medonc.py"),
    ("Figures 4 & 5: Proteomics, Drug Closure & Clinical Integration", FIGURES_DIR / "render_fig4_fig5_medonc.py"),
]


def run_step(label: str, script_path: Path, dry_run: bool) -> None:
    if not script_path.is_file():
        raise FileNotFoundError(f"Missing required script: {script_path}")
    cmd = [sys.executable, str(script_path)]
    print(f"[{'DRY-RUN' if dry_run else 'RUN'}] {label}")
    print(f"          -> {' '.join(cmd)}")
    if dry_run:
        return
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"          [OK] Finished in {time.time() - t0:.1f}s\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CRC Invasive-Front reproducibility pipeline.")
    parser.add_argument(
        "--mode",
        choices=["all", "figures"],
        default="all",
        help="Execution mode: 'all' runs 10 analysis + 3 figure scripts; 'figures' runs only the 3 figure scripts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify all script paths and print the exact execution order without running.",
    )
    args = parser.parse_args()

    steps = (ANALYSIS_STEPS + FIGURE_STEPS) if args.mode == "all" else FIGURE_STEPS
    print(f"=== CRC Invasive-Front Reproducibility Pipeline (mode={args.mode}, dry_run={args.dry_run}) ===")
    for label, path in steps:
        run_step(label, path, args.dry_run)
    print(f"=== Completed {len(steps)}/{len(steps)} steps successfully. ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
