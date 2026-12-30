#!/bin/bash
# Regenerates every result file and figure. Put the image collections under datasets/ first (README).
set -e
cd "$(dirname "$0")/code"
python data.py
python exp1_channels.py
python exp1_stats.py
python exp1_ci.py
python calib_local_entropy.py
python exp2_security.py
python exp2_analysis.py
python exp2_subsets.py
python exp2_robust.py
python exp3_attack.py
python exp3b_a2_stats.py
python exp4_framework.py
python nist_validate.py
python exp5_nist.py
python exp6_cost.py
# --- revision experiments (reviewer responses) ---
python exp7_diagnostics.py      # R1-4, R2-10, R2-11: sphericity, normality, Holm/FDR, TOST margins
python exp8_precision.py        # R1-6, R2-9: finite precision, weak keys, A0-S1 anomaly
python exp9_sbox.py             # R1-10, R2-8: S-box DDT/LAT/degree
python exp10_dna_layer.py       # R2-1, R2-4: DNA-coded members and T-function preservation
python exp11_attack_classes.py  # R1-19: KPA, linearity, differential, linear, related-key on S3
python exp12_attack_scale.py    # R1-9, R1-21, R2-6: attack scalability and equivalent-key attack
python exp13_nist_extra.py      # R2-12: Binary Matrix Rank, Linear Complexity, Maurer's Universal
python exp14_framework_heldout.py  # R1-15, R1-18: held-out ciphers, new faults, null calibration
python exp15_multiplicity_complete.py  # R2-C6: complete multiplicity-control statement (Suppl. S2)
python exp16_dna_family_equiv.py       # R2-C3: DNA members as a crossed family factor, equivalence (Suppl. S4)
mkdir -p ../figures
python fig_workflow.py
python fig_h1.py
python fig_security.py
