# Private inputs

Use the project data share. The root driver resolves files centrally, so copying data to every stage is unnecessary.

- Filtered RNA and matched protein joblibs from stage 01, same ordered CCLE rows.
- The released 10K model, its original repository and ID dictionaries under code/model/ID_dic.
- The released zero-shot CCLE prediction NPZ and historical PCC list for comparison.
- Stage 05 Collection_A source matrices and brain/rows_metadata.csv. Each cohort needs RNA_matrix_*row*col.txt and protein_matrix_*row*col.txt, tab-delimited, features in rows. Flat names prefixed with cohort__ are accepted.
- Verified deidentified patient crosswalk for the adaptation analysis. Keep identifiers private.

The root runbook lists paths and optional historical inputs. Use only trusted checkpoint, pickle, HDF5 and joblib sources.
