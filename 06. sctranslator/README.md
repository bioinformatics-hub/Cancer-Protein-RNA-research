# Stage 06 · scTranslator

Use the [repository runbook](../RUNBOOK.md) from the root. The script entry point passes all paths, including data held outside Git. Keep the upstream model code and trusted 10K checkpoint together with the ID dictionaries. The released checkpoint, adapted checkpoint and per-cohort updates answer distinct questions.

| Run | Purpose |
|---|---|
| `python prna.py train` | Fit on 265 lines with training-only target scaling, choose the checkpoint on 30 lines, evaluate on 74. |
| `python prna.py prepare` | Rebuild paired, unimputed protein targets from Collection A. |
| `python prna.py transfer` | Predict on the prepared data using the saved feature layout. |
| `python prna.py external` | Compare Linear, EN, XGB and FT on common observations using the primary classical fits. |
| `python prna.py patients` | Verify a curated donor crosswalk and feasible budgets. |
| `python prna.py fewshot` | Adapt a fresh copy for each cohort, draw and budget. |
| `python prna.py few-report` | Compare unchanged and adapted models with patient-grouped evaluation. |
| `python prna.py table1` | Compile the full CCLE comparison after all classical fits and both checkpoint evaluations. |

`ccle_benchmark_metrics.py` supports a separate historical FT check. The legacy extraction and analysis scripts are archival. To reproduce the original PR workflow use the original commit in a separate checkout with the corresponding inputs. Do not mix new predictions with that analysis. The primary metrics and tests now come from the root driver.
