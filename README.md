# Code and results

Manuscript: "Testing the Channel-Statistical Premise in Chaos-DNA Medical Image Encryption: Matched Ciphers, a Plane-Recovery Attack and a Reproducibility Framework" (Smitty V. Isidhore, Mini T. V., Anil George K.)

This package holds every Python script and every result file behind the tables and figures of the manuscript. The images are not included, because each collection has its own licence; download them from the sources cited in Table 1 of the manuscript.

## Contents
| Folder | What it holds |
|---|---|
| `code/` | experiment, analysis and figure scripts |
| `code/reference_ciphers/` | the two stand-alone reference ciphers ORIG-P1 (uniform) and ORIG-P2 (channel-adaptive), unchanged algorithm code |
| `results/` | every result file used in the manuscript (CSV, JSON, NPZ) |

## Environment
Python 3.13.7 with the packages in `requirements.txt` (NumPy 2.5.4, SciPy 1.18.1, pandas 2.3.2, statsmodels 0.15.0, cryptography 50.0.2, Pillow 11.3.0, matplotlib 3.10.5).

## Images
Place each collection in its own folder under `datasets/` next to `code/` (or set the environment variable `DATA_ROOT`):
`datasets/MESSIDOR/`, `datasets/HAM10000/`, `datasets/PlantVillage/` (one sub-folder per class), `datasets/COVID-CT/` (one sub-folder per class), `datasets/CBIS-DDSM/` (one sub-folder per series), `datasets/MIAS/`. The Cataract and chest X-ray samples (35 and 30 images) and 35 SARS-CoV-2 CT slices are read from a stored pre-processed file, `datasets/test_images.pkl`.
`results/manifest.json` lists the relative path and SHA-256 digest (first 16 hex digits) of every sampled image, so a downloaded copy can be checked file by file.

## Order of execution (`run_all.sh`)
| Step | Script | Output | Manuscript |
|---|---|---|---|
| 1 | `data.py` | `manifest.json` | Table 1 |
| 2 | `exp1_channels.py`, `exp1_stats.py`, `exp1_ci.py` | `exp1_*` | Table 4, Figures 2-3 |
| 3 | `calib_local_entropy.py` | `local_entropy_calibration.json` | Sec. 3.2 |
| 4 | `exp2_security.py`, `exp2_analysis.py`, `exp2_subsets.py`, `exp2_robust.py` | `exp2_*` | Tables 5-6, Figures 4-5, Sec. 4.2 |
| 5 | `exp3_attack.py`, `exp3b_a2_stats.py` | `exp3_*` | Table 7, Figure 6 |
| 6 | `exp4_framework.py` (uses `frame.py`) | `exp4_framework.csv` | Table 8 |
| 7 | `nist_validate.py`, `exp5_nist.py` (uses `nist.py`) | `nist_validation.json`, `exp5_*` | Sec. 3.7, Table 9 |
| 8 | `exp6_cost.py` | `exp6_cost*.csv` | Table 10 |
| 9 | `fig_workflow.py`, `fig_h1.py`, `fig_security.py` | `figures/` | Figures 1-6 |

### Revision experiments (reviewer responses; supplementary material)
| Script | Output | Addresses |
|---|---|---|
| `exp7_diagnostics.py` | `exp7_anova_diagnostics.csv`, `exp7_tost_corrected.csv`, `expS2_tost_margins.csv` | sphericity (Mauchly/GG/Hotelling), Holm/FDR correction, TOST margin sensitivity (Suppl. S2) |
| `exp8_precision.py` | `exp8_lyapunov_scan.json`, `exp8_weakkey_entropy.json` | finite precision, weak keys, A0-S1 anomaly (Suppl. S3) |
| `exp9_sbox.py` | `exp9_sbox_properties.csv` | S3 S-box DDT/LAT/degree vs AES (Suppl. S5) |
| `exp10_dna_layer.py` | `exp10_dna_rules.json`, `exp10_dna_layer.csv` | DNA coding preserves the T-function property (Suppl. S4) |
| `exp11_attack_classes.py` | `exp11_attack_classes.csv` | KPA, linearity, differential, linear, related-key on S3 (Suppl. S7) |
| `exp12_attack_scale.py` (uses `gf2solve.c`) | `exp12_attack_scale.csv`, `exp12_example_*.npz` | attack scalability and full-size equivalent-key attack (Suppl. S6) |
| `exp13_nist_extra.py` | `exp13_nist_extra_*.csv/json` | Binary Matrix Rank, Linear Complexity, Maurer's Universal (Suppl. S8) |
| `exp14_framework_heldout.py` | `exp14_framework_heldout.csv`, `exp14_heldout_metrics.csv`, `exp14_null_calibration.json` | held-out ciphers, new faults, null calibration (Suppl. S9) |
| `exp15_multiplicity_complete.py` | `expS2_multiplicity_complete.csv` | second-round C6: complete multiple-testing-correction statement over the full confirmatory family, Holm and BH within each family and pooled (Suppl. S2) |
| `exp16_dna_family_equiv.py` | `expS4_dna_family_equiv.csv` | second-round C3: DNA codings as a crossed DNA$\times$structure family factor, with per-metric TOST equivalence to the non-DNA base member (Suppl. S4) |

`exp12_attack_scale.py` compiles `gf2solve.c` (needs `gcc`) for GF(2) Gaussian elimination on 64-bit
words; `exp11`/`exp13` additionally require the `galois` and `numba` packages (see `requirements.txt`).
Where the medical image collections are not present, `exp13_nist_extra.py` and
`exp16_dna_family_equiv.py` fall back to colour surrogate images bundled with scikit-image and flag the
output accordingly (`images=surrogate`). The entropy, correlation and NPCR properties exp16 tests are
content-independent, so the DNA-family equivalence conclusions do not depend on the image set.
`exp15_multiplicity_complete.py` reads the per-test p-values already written by `exp1_stats.py` and
`exp7_diagnostics.py` and applies the corrections, so it runs without the images.

`cipherlab.py` holds the matched cipher family and the controls used by Steps 4-8.

All random seeds are fixed in the code: the sample (2026), byte positions (per image, through CRC-32 of the collection name), key bits, permutation tests (42) and the Monte-Carlo calibration (7). The nonces in Step 7 come from seeded generators, so every NIST source regenerates exactly except the `os.urandom` positive control, which is random by design. Running times in Step 8 depend on the machine.

`results/exp2_security_run1_salted_seed.csv` and `results/exp4_framework_run1_salted_seed.csv` are the first run, kept as evidence for Section 4.5: its byte positions were seeded with Python's salted string hash and cannot be regenerated. No reported number comes from it.

## Paths
Every script finds the package root from its own location; set `PKG_ROOT` to override it.
