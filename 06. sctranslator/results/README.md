# results/

Written by the scripts in this folder, git-ignored like every other stage's outputs.

| Path | Written by | Holds |
|---|---|---|
| `finetune_ccle/` | `finetune_ccle.py` | `best_state_dict.pt` (470 MB), `metrics.json`, `progress.json` (per-epoch history), `test_predictions.npz` |
| `ccle_benchmark_metrics.csv` | `ccle_benchmark_metrics.py` | the Table 1 row, on the processed protein scale |
| `external_transfer/` | `external_transfer.py` | `pred_<variant>_<platform>.npz` for all 2,560 samples, `scores_sctranslator.csv` |
| `external_fewshot_<variant>/` | `external_fewshot.py` | one `.npz` per run (training lines, held-out lines, predictions, r), `progress.csv` |
| `external_analysis/` | `external_analysis.py` | `summary_platform.csv`, `per_cohort.csv`, `overlap_split.csv`, `paired_tests.csv`, `protein_gains_*.csv`, `fewshot_*.csv`, `scores_long.csv.gz` |

The fine-tuned checkpoint is too large for git and is shared with the rest of `research_data/`.
