# data/

Everything this stage reads. Git-ignored, like every other stage's data folder; the files belong in `research_data/07. sctranslator/`.

| File | Where it comes from |
|---|---|
| `transcriptomics_filtered.joblib`, `proteomics_matched.joblib` | `01. pre-processing` output, copied |
| `scTranslator_10K.pt` | Liu et al. 2026 checkpoint |
| `res_enet_zbig/` | `03. elasticNet/data/res_enet_zbig`, copied or symlinked |
| `enet_zbig_coefs.npz`, `enet_zbig_test_metrics.csv` | written by `extract_enet_coefs.py` |
| `Collection_A/<cohort>/{protein,RNA}_matrix_*row*col.txt` | `06. validation/data/Collection_A`, copied or symlinked. `brain/rows_metadata.csv` must be present. |
| `val_data/{TMT,iTRAQ,LabelFree}_{transcriptomics,proteomics}.joblib` | `06. validation/data/val_data`, copied |
| `matched_proteins.txt` (optional) | one protein per line, the matched set for Table 1 |

The cohort folder names are the same 20 the `06. validation` README lists, and the loader accepts either `<cohort>/RNA_matrix_*.txt` or a flat `<cohort>__RNA_matrix_*.txt`.
