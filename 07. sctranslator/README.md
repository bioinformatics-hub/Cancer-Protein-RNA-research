# 07. sctranslator – fine-tuning on CCLE and transfer to the 20 external cohorts

scTranslator (Liu et al., Nature Biomedical Engineering 2026) applied to this paper's data in three steps: fine-tuned on CCLE, transferred to the 20 external cohorts without refitting, and given 10 or 20 samples of each cohort. The released checkpoint's zero-shot predictions are near zero on CCLE, and the reason is architectural, so every result here starts from a fine-tune that fixes the gene and protein layout.

| Script | In paper | What it does |
|---|---|---|
| `extract_enet_coefs.py` | – | Reduces the 5,113 `res_enet_zbig` models to one coefficient file plus their stored test metrics. |
| `finetune_ccle.py` | Methods – scTranslator; Suppl. S3 | Fine-tunes the 10K checkpoint on the 295 development lines. GPU, about 4 h for 60 epochs. |
| `ccle_benchmark_metrics.py` | Table 1 | PCC, MSE and cosine on the processed CCLE protein scale, with the ElasticNet and proxy columns. |
| `external_transfer.py` | Table 2 | Applies the fine-tuned model to all 2,560 external samples with no refitting. GPU, about 2 min. |
| `external_fewshot.py` | Suppl. – minimal fine-tuning | 10 and 20 samples per cohort, 3 draws each, 120 runs. GPU, about 10 h; resumable. |
| `external_analysis.py` | Table 2, Suppl. | All summary tables, paired tests and the few-shot comparison. CPU, about 10 min. |

`src/extval_core.py` holds the split, the input construction and the scoring used by every script, so the models are never compared on different samples or proteins.

## `data/` (the only data folder)

```text
07. sctranslator/data/
  transcriptomics_filtered.joblib, proteomics_matched.joblib   # copy from 01. pre-processing
  scTranslator_10K.pt                                          # Liu et al. checkpoint
  res_enet_zbig/                                               # copy from 03. elasticNet/data/ (extract_enet_coefs.py reads it)
  enet_zbig_coefs.npz, enet_zbig_test_metrics.csv              <- extract_enet_coefs.py
  Collection_A/<cohort>/{protein,RNA}_matrix_*.txt             # copy or symlink from 06. validation/data/Collection_A
                                                               #   (brain/rows_metadata.csv is required: Ensembl -> symbol)
  val_data/{TMT,iTRAQ,LabelFree}_{transcriptomics,proteomics}.joblib   # copy from 06. validation/data/val_data
```

scTranslator's own code goes in `external/scTranslator/` at the repository root, as the main README describes. The scripts need `external/scTranslator/code/model/performer_enc_dec.py` and the three pickles in `code/model/ID_dic/`.

**What the two external sources are used for.** The protein targets and the sample order come from `val_data/*_proteomics.joblib`. The RNA that the model sees is rebuilt from `Collection_A` on each cohort's native scale, because the RNA inside `val_data/*_transcriptomics.joblib` has already been standardised gene by gene against CCLE, which would hand the model information no deployed model would have. `val_data/*_transcriptomics.joblib` is read only for its sample order and gene list. The rebuilt protein matrices agree with `val_data` to within 1e-6 on every platform.

Run outputs go to `results/`, which is git-ignored like every other stage's outputs.

## Run order

```bash
# once, to build the ElasticNet files the later steps need
python "07. sctranslator/extract_enet_coefs.py" --models "07. sctranslator/data/res_enet_zbig"

# CCLE (GPU)
python "07. sctranslator/finetune_ccle.py" --epochs 60
python "07. sctranslator/ccle_benchmark_metrics.py" --proteins data/matched_proteins.txt

# external cohorts (GPU, then CPU)
python "07. sctranslator/external_transfer.py"
python "07. sctranslator/external_fewshot.py" --variant A
python "07. sctranslator/external_analysis.py"
```

Supplementary S3 adds four more fine-tuning runs, each about 4 h:

```bash
python "07. sctranslator/finetune_ccle.py" --epochs 60 --targets minmax        --out results/finetune_minmax
python "07. sctranslator/finetune_ccle.py" --epochs 60 --chunk_schedule sequential --out results/finetune_sequential
python "07. sctranslator/finetune_ccle.py" --epochs 60 --targets minmax --chunk_schedule sequential --out results/finetune_minmax_sequential
python "07. sctranslator/finetune_ccle.py" --epochs 60 --freeze_encoder       --out results/finetune_frozen
```

## Protocol

**Split.** `np.random.RandomState(42).permutation(369)`; the first 74 lines are the held-out set and the other 295 the development set. This is identical to `train_test_split(test_size=0.2, random_state=42)`, so scTranslator and the ElasticNet are tested on the same lines. Inside the 295, `np.random.default_rng(0).permutation(295)` gives the first 30 as validation and the remaining 265 as training. `src/extval_core.py:ccle_split` is the single definition, and the scripts abort if the split disagrees with the line names saved in a predictions file.

**Inputs.** scTranslator's own scaling: each sample is min-max scaled across its own genes into `[1e-8, 1]`. Nothing is fitted across samples, so no input statistic crosses the split. Genes are placed at fixed encoder positions and proteins at fixed decoder positions, the same layout in training and in every evaluation.

**Targets.** Each protein z-scored with the mean and standard deviation of the development lines. The 74 held-out lines never enter those statistics. `--target_stats dev` (the default, and what produced the numbers below) uses all 295, which leaves the 30 validation lines inside the statistics; `--target_stats train` uses only the 265 training lines. The choice is recorded in `metrics.json`.

**Model selection.** Mean protein-wise Pearson r over the 30 validation lines, checkpointed whenever it improves. The 60-epoch run selected epoch 46 at 0.4905, with epoch 60 at 0.4902. The held-out set is scored once with that checkpoint.

**Metrics.** Pearson r per protein across samples, then the mean and median over proteins. For the external cohorts, r is computed within each cohort, then the median over that cohort's proteins, then the median over the 20 cohorts, matching Table 2. MSE and cosine are reported on the processed CCLE protein scale: `ccle_benchmark_metrics.py` inverts the target z-score with the same statistics the training used. The `res_enet_zbig` artifacts store `test_mse` on that same scale, so the columns are comparable (`test_mse / (var * (1 - r^2))` has a median of 1.04 against the processed scale and 0.39 against unit-variance z).

**External inputs.** Missing genes are completed with the CCLE development-set gene median, as in the manuscript's Eq. 7. Two input variants are produced for every model: variant A is that protocol, and variant B first puts each sample on the CCLE scale by regressing its observed values on the CCLE development medians, log2-transforming the three cohorts that arrive on a linear scale (RENAL_2019, label-free BRAIN and LIVER). LUNG_2020_SMOKE is left as in A, because its RNA carries almost no between-gene variation (R² 0.02 against the CCLE medians) and there is no gene-level scale to align.

## Results

CCLE, 74 held-out lines, 5,112 proteins, processed protein scale (`results/ccle_benchmark_metrics.csv`):

| Model | PCC mean / median | MSE mean / median | cosine mean / median |
|---|---|---|---|
| ElasticNet, `res_enet_zbig` | 0.568 / 0.576 | 0.319 / 0.258 | 0.570 / 0.576 |
| scTranslator fine-tuned | 0.438 / 0.443 | 0.451 / 0.327 | 0.432 / 0.436 |
| Same-gene proxy | 0.470 / 0.483 | – | – |
| Mean-profile baseline | – | 0.584 / 0.380 | – |

Cosine is per protein across the held-out lines, matching how the ElasticNet artifacts store it. MSE and cosine are not comparable for the proxy, whose predictions are on the RNA scale. Restricting to a matched 4,100-protein subset raises every model, because a protein's accuracy correlates 0.72 with its standard deviation across the lines.

Supplementary S3, same set, PCC mean: min-max targets 0.199, sequential chunks 0.306, both 0.185, encoder frozen 0.389, against 0.438 for the run above. The min-max row is why the January 2026 attempt reached only 0.086.

External transfer with no refitting, median of cohort medians (`results/external_analysis/summary_platform.csv`):

| Model | TMT | iTRAQ | Label-free |
|---|---|---|---|
| ElasticNet | 0.448 | 0.467 | 0.229 |
| Same-gene proxy | 0.472 | 0.498 | 0.228 |
| scTranslator, variant A | 0.097 | 0.070 | 0.066 |
| scTranslator, variant B | 0.123 | 0.094 | 0.089 |

Minimal fine-tuning, variant A, median over the 20 cohorts (`results/external_analysis/fewshot_summary.csv`): scTranslator rises from 0.080 with no refitting to 0.180 at 10 samples and 0.262 at 20, reaching 0.437 on TMT. Against the same held-out samples at 20 samples it wins in 4 of 20 cohorts against the ElasticNet with no refitting (median difference −0.064, Wilcoxon p = 0.02), 4 of 20 against the proxy (−0.073, p = 0.005), and 2 of 20 against the ElasticNet given the same 20 samples, which reaches 0.455 (−0.113, p = 0.002). The three draws agree to within an SD of 0.013.

## Notes

- `external_fewshot.py` skips runs already in `progress.csv`, so an interrupted job resumes with the same command.
- `--freeze_encoder` trains only the translator and decoder. It needs far less memory than the full fine-tune, which matters on a machine that cannot hold the full backward pass.
- Both external scripts write their predictions, so `external_analysis.py` and `ccle_benchmark_metrics.py` can be rerun on a different protein set in seconds without touching a GPU.
- The ElasticNet artifacts are read through a restricted unpickler that substitutes a stub for sklearn classes, so the output does not depend on the sklearn version that wrote them (1.7.2).
- The released folder of ElasticNet models contains one duplicate, `ARIH2 ... (1).h5`; `extract_enet_coefs.py` keeps the first and reports the skip.
