# pRNA revision · Windows PowerShell

Start from bioinformatics-hub/Cancer-Protein-RNA-research at e7855490b32f5b80edf9116789ad843038ae45ef. This package is a proposed revision. No remote branch or manuscript has been changed. Keep your original data, models and output files intact. The linked report AUDIT.md describes the scientific decisions and open checks.

## 1. Apply once

Save pRNA-revision.zip in Downloads. In VS Code, open the repository root in PowerShell. Run each block separately. Stop on any error. If your working tree has changes, save them in your own branch first. The kit has both a patch and whole changed files. Use one method only.

```powershell
$kit = Join-Path $HOME 'Downloads\pRNA-revision'
Expand-Archive -LiteralPath "$HOME\Downloads\pRNA-revision.zip" -DestinationPath $kit
if (git status --porcelain) { throw 'Save local work first' }
git fetch origin
if ($LASTEXITCODE) { throw 'Fetch failed' }
git switch -c revision/prna-v2 --no-track origin/main
if ($LASTEXITCODE) { throw 'Branch creation failed' }
git rev-parse HEAD
git apply --check --index "$kit\prna.patch"
if ($LASTEXITCODE) { throw 'Check the base commit and local edits before proceeding' }
git apply --index "$kit\prna.patch"
if ($LASTEXITCODE) { throw 'Patch failed' }
git diff --cached --check
git diff --cached --stat
```

If main has moved and the patch does not apply, use a separate worktree based on the stated SHA. After review, integrate that revision through a pull request. Never overwrite newer files using the fallback files/ directory. The patch excludes paper/ so that you can keep the manuscript in Overleaf or its own private location. Keep this PowerShell window open for the paper build or set $kit again.

## 2. Install and check paths

```powershell
conda create -n prna-v2 python=3.11 -y
conda activate prna-v2
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v test_prna
python prna.py check
```

The check prints MISSING for absent paths, including optional and later inputs. It does not download data. If it finds both CCLE files it freezes the split under the selected output directory. Set paths **before** that first successful check if multiple copies exist. The first existing candidate wins. Use UTF-8 prna.local.json in the repository root. Override only relevant keys. Absolute paths with forward slashes work on Windows. The following paths are examples.

```json
{
  "rna": "D:/pRNA/transcriptomics_filtered.joblib",
  "prot": "D:/pRNA/proteomics_matched.joblib",
  "matched": "D:/pRNA/archive/pcc proteins.txt",
  "zero": "D:/pRNA/sc_predictions_10K.npz",
  "old": "D:/pRNA/archive/res_enet_zbig",
  "old_xgb": "D:/pRNA/archive/res_xgb_zbig",
  "legacy_targets": "D:/pRNA/archive/val_data",
  "raw": "D:/pRNA/Collection_A",
  "upstream": "D:/pRNA/scTranslator",
  "ckpt": "D:/pRNA/scTranslator_10K.pt",
  "hpa": "D:/pRNA/hpa_proteinatlas.tsv.zip",
  "xu": "D:/pRNA/Table0_S1-S8_Combined20220114.xlsx",
  "out": "revision_runs/v2"
}
```

The default run directory is revision_runs/v2. Use a fresh out directory for any input, code or protocol change. Replace the run path below if you override out. Only load trusted local project artifacts. Python pickle, model and joblib deserialisation can run code. Keep any custom data and output directories outside Git.

- Stage 01 can rebuild missing CCLE matrices. Run 01_pre-processing.ipynb and 02_filtering_matched.ipynb in 01. pre-processing using the notebook directory as working directory. Start with the existing frozen matrices when reproducing the paper. Verify identical ordered CCLE names in both and the exact historic split. A regenerated matrix in a different order changes the split.
- Stage 02 model_results/03. compute_sctranslator_predictions.ipynb produces the released 10K NPZ. If missing, use only its 10K configuration with the upstream code and checkpoint and check the output keys predictions, protein_names, cell_names. Never substitute fine-tuned predictions.
- Collection_A requires the 20 cohort folders with RNA and protein text matrices plus brain/rows_metadata.csv. See 06. sctranslator/data/README.md. Supply the published Xu workbook for Fig 7 and the original HPA protein atlas TSV or single-TSV zip for Fig 4.
- The upstream path is the directory containing code/model/performer_enc_dec.py and code/model/ID_dic/. Keep both collaborators on identical source and data versions.

## 3. Send Florian the original IDs immediately

The original path is 04. ccle_res_analysis/complete_comparison_outputs/tables/pcc proteins.txt. Recover the archived file first. If absent, use 04. ccle_res_analysis/3_proxy_enet_xgb_all_metrics.ipynb in its own folder, in a separate working copy with the historical results_enet, results_xgb, res_enet_zbig, res_xgb_zbig, matched CCLE inputs and released checkpoint predictions. Run through the list-export cell. The archival notebook requires all 13 reference rows and checkpoint coverage. If the count differs, investigate the source models and IDs. Never force a length by sorting on variability. Preserve the exact old file and its hash. The list is optional for the new intersection and fitting.

```powershell
python prna.py check
python prna.py send
Get-ChildItem 'revision_runs/v2/send_to_Florian'
```

The send command only prepares local files. Share pcc proteins.txt, split.json, source.json, the reviewed patch and Florian.md via the private project channel. The list check validates count, uniqueness and membership. Only source records can establish it was the historical intersection. If the list is pending, Florian can already start training with the identical CCLE matrices and split. Once supplied, rerun table1 to include original.csv.

Optional historical audit on your machine, using original trusted H5 files only.

```powershell
python prna.py inventory
```

Inspect legacy_inventory.csv for duplicates and partition disagreements. legacy_spot_check.csv examines one normalizer and final training list per family. A stored 295/74 evaluation split alone cannot verify the serialized fit. Use the original environment if historical pickles have package incompatibilities. The revised fit does not depend on these files.

## 4. Flavio · CPU work and cohort preparation

Run the following once with the source matrices. Preparation and fitting are independent, so if Collection A is missing start fitting immediately. The optional target audit needs the previous platform_proteomics.joblib files in legacy_targets.

```powershell
python prna.py prepare
Import-Csv revision_runs/v2/coverage.csv | Format-Table
Import-Csv revision_runs/v2/coverage.csv | Measure-Object samples -Sum
# Optional historical check only
python prna.py audit-targets
```

Review retained rows, RNA range, overlap and missingness for each cohort. Investigate any change from 2,560. Match the original sample IDs and feature order before interpreting target_audit.csv. Its reconstructed labels cannot alone verify historical alignments. Keep sources.json, native.joblib and native.sha256 together. Do not run prepare twice in one output folder.

```powershell
python prna.py fit --family primary --threads 4 --limit 1
if ($LASTEXITCODE) { throw 'Inspect the pilot error' }
Get-ChildItem revision_runs/v2/models -Recurse -Filter *.h5
python prna.py fit --family primary --threads 4
```

The pilot fits protein 0 in both families and saves those two valid fits. Check time and disk usage before scaling. The full primary run contains 10,226 H5 files. The secondary run adds 40,904. Allow substantial storage and runtime. Reissue the same command to resume. Complete both primary families before running external. In a separate terminal, or after the primary fits, run the secondary models for the complete Table 1.

```powershell
conda activate prna-v2
python prna.py fit --family secondary --threads 4
```

For parallel workers, give each process a different --shard from 1 through N and the same --shards N, for example --shards 2 --shard 1 and --shards 2 --shard 2. Run every shard. Start after the pilot, keep threads fixed and avoid overlapping writes. Monitor memory, especially for XGB. Do not mix --reuse-en with the default fit in one directory. Reuse is optional only after proving the archived EN settings were selected entirely within the same development partition. The default repeats both searches.

## 5. Florian · GPU work in parallel

Apply the same revision and configure paths on the GPU host. Use a CUDA-enabled PyTorch build compatible with that host and the trusted scTranslator release. Prefer the environment used for the previous successful run. Install the upstream requirements including einops and local-attention 1.4.3. Ensure pip selects the correct torch build before installing its dependent packages.

```powershell
python -m pip install einops local-attention==1.4.3
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"
python smoke_sc.py
python prna.py check
python prna.py train
```

Use the full 60 epochs and training-only scaling. Training refuses to overwrite a saved checkpoint. Archive interrupted output and restart in a fresh ft directory. Coordinate a single prepared cache across hosts. Copy the exact authorized native.joblib and native.sha256, sources.json, coverage.csv and patients_template.csv via private storage, or share a mounted run directory. Keep patient data only on authorized machines. Verify split.json matches. After train and prepare, run the following.

```powershell
python prna.py transfer
```

Return ft/ and transfer/ in full to Flavio. Include the environment record, checkpoint provenance and any logs. Confirm the IDs and digests before combining. An optional standalone comparison on the old saved predictions uses the following commands. Set the three example paths to the actual historical files. Use dev only for the old 295-statistic z-score run.

```powershell
python "06. sctranslator/ccle_benchmark_metrics.py" --rna "D:/pRNA/transcriptomics_filtered.joblib" --prot "D:/pRNA/proteomics_matched.joblib" --pred "D:/pRNA/archive/test_predictions.npz" --proteins "revision_runs/v2/send_to_Florian/pcc proteins.txt" --target_stats dev --out "revision_runs/v2/historical_ft.csv"
```

## 6. Flavio · scores and controls

Run from the root with the returned ft and transfer directories. The full Table 1 also needs the secondary fits. The preview has fewer models and a different eligible population.

```powershell
# Optional after primary fits, FT and released predictions
python prna.py preview
# After primary fits and transfer, independent of secondary fits
python prna.py external
# After both model families, all configurations and both checkpoints
python prna.py table1
```

The primary command writes native_A and asinh_A using the same predictions. Review native_A/cohorts.csv, wins.csv, eligibility.csv, Table2.csv and tests.csv. Confirm the four-way common set per cohort, ties and overlap strata. Compare ccle/original.csv with matched.csv, full.csv and membership.csv. Verify all counts, including unavailable models. Never copy the preview to the paper.

Optional sensitivity runs follow. Run each transfer on the GPU host and copy the new prediction files back before the associated external command on CPU.

```powershell
python prna.py transfer --variant Log
python prna.py external --variant Log
python prna.py transfer --variant B
python prna.py external --variant B
```

Log tests log2(1+x) on nonnegative RNA in the three flagged cohorts. B adds sample-level alignment and reverts to A when alignment is unstable. See skipped_Log.json and skipped_B.json. Confirm RNA units independently and report perturbations as exploratory. No target-dependent choice is made.

## 7. Patient-grouped adaptation

Complete patients_template.csv from verified study metadata, preserving cohort and sample_id as strings, including leading zeros. Save a separate patients.csv beside it. Give tumour, adjacent normal and repeat aliquots of the same person the same deidentified patient_id within each cohort. Do not infer identity from generated row numbers. If an authoritative crosswalk is unavailable, leave this section pending and proceed with the core analysis. The check tests completeness and split feasibility. It cannot certify patient identity.

```powershell
python prna.py patients
# On GPU after train, with the exact same patient file and prepared cache
python prna.py fewshot
# On CPU after external, with the returned few directory and identical inputs
python prna.py few-report
```

Keep all 120 files, config and progress records. Check three draws per cohort and budget, per-draw held-out counts, draw SD and paired tests. Compare FT_adapt with EN and EN_adapt separately. The adapted EN is an EN predictor plus a fitted ridge correction. Do not describe it as a new full ElasticNet search.

## 8. Figures, manuscript and versioning

```powershell
python prna.py figures
python -m pip freeze | Out-File -Encoding utf8 revision_runs/v2/packages.txt
git rev-parse HEAD
git diff --cached --stat
python "$kit\paper\import_results.py" revision_runs/v2
Push-Location "$kit\paper"
latexmk -pdf -halt-on-error main.tex
latexmk -pdf -halt-on-error supplement.tex
Pop-Location
```

Use --core-only after the run path if adaptation is still pending. Archive any existing paper/generated directory outside the paper folder before reimporting. If latexmk is unavailable, upload the paper folder including generated to a private Overleaf project and build each root file separately. Inspect missing-figure messages. The templates import tables and available plots. Manually revise historical prose, abstract, interpretation, legends, author checks and prior supplement cross-references. Approve the author list, AI statement, data terms and funding before submission.

After review, commit only the reviewed files on the revision branch. Keep a record of the final code commit, environment, runner flags, input digests and generated source tables. Put manuscript materials in the project's chosen private location. No push or merge is automatic.
