"""Shared preparation and scoring for the external validation of scTranslator (Xu et al. 20 cohorts, S-BSST733).

Used by external_transfer.py (test 1), external_fewshot.py (test 2) and
external_analysis.py (tests 1, 3 and 4), so every model sees exactly the same samples, proteins and inputs.

Inputs
  * the val_data matrices (TMT/iTRAQ/LabelFree_{proteomics,transcriptomics}.joblib): their PROTEIN values are the
    manuscript's external targets on cohort-native scales; their RNA was standardised gene by gene against CCLE, so it
    is used only for its sample order and gene list.
  * the raw Collection_A cohort files (RNA_matrix_*row*col.txt, protein_matrix_*row*col.txt, rows_metadata.csv from
    input_data/5.validation/data/Collection_A), from which the native-scale RNA is rebuilt as in notebook
    "1. process_collection_a" (matched samples, Ensembl -> symbol, duplicate symbols averaged).
  * CCLE transcriptomics_filtered.joblib / proteomics_matched.joblib (369 lines; development split = 295 lines,
    RandomState(42), identical to sklearn train_test_split(test_size=0.2, random_state=42)).

Input variants (applied identically to every model)
  A  manuscript protocol: native-scale RNA; every missing value completed with the CCLE development-set gene median
     (manuscript Eq. 7); then each model's own CCLE-fitted input transform (ElasticNet: CCLE z-score;
     scTranslator: per-sample min-max).
  B  scale-aligned: cohorts on a linear scale (max > 100: RENAL_2019, label-free BRAIN and LIVER) are log2(x+1)
     transformed; each sample is then put on the CCLE scale by an ordinary least-squares fit of its observed values on
     the CCLE development-set gene medians (x = a + b * median), x' = (x - a) / b; then completed as in A.
     A cohort whose median slope is below 0.2 has no gene-level scale to align (LUNG_2020_SMOKE: its RNA carries
     almost no between-gene differences, R^2 0.02 against CCLE medians) and is left as in A.
"""
import glob
import os
import re

import joblib
import numpy as np
import pandas as pd

GROUPS = {
    "TMT": ["colon_2019", "renal_2019", "Endomet_val", "breast2020", "pedbrain_2020", "lung_2020_smoke",
            "lung_val", "lung2021", "headneck_2021", "pancrea2021", "brain_2021", "liver_val"],
    "iTRAQ": ["breast_2016", "ovary_2016", "stomach_2019"],
    "LabelFree": ["brain", "colon", "prostate", "liver", "lung"],
}

# Overlap with scTranslator's stage-1 bulk pretraining (Liu et al. 2025, Methods "Pre-training datasets", refs 61-74):
# seven CPTAC studies (refs 65-71) plus all TCGA tumours with RNA and protein (RPPA).
#   seen        = the same CPTAC study is one of scTranslator's seven pretraining datasets
#   tcga_rna    = tumours from TCGA, whose RNA (and ~200 RPPA proteins) entered TCGA pretraining; MS proteome not seen
#   unseen      = no overlap that we can identify
PRETRAIN_OVERLAP = {
    "BREAST2020": "seen",        # Krug 2020, CPTAC prospective breast (scTranslator ref 71)
    "PEDBRAIN_2020": "seen",     # Petralia 2020, paediatric brain (ref 70)
    "LUNG_VAL": "seen",          # Gillette 2020, CPTAC LUAD, 110 tumours + 101 NATs = 211 (ref 68)
    "LUNG2021": "seen",          # Satpathy 2021, CPTAC LSCC (ref 67)
    "BRAIN_2021": "seen",        # Wang 2021, CPTAC GBM (ref 69)
    "PANCREA2021": "seen",       # Cao 2021, CPTAC PDAC (ref 66)
    "ENDOMET_VAL": "seen",       # Dou 2020, CPTAC endometrial (ref 65)
    "BREAST_2016": "tcga_rna",   # Mertins 2016, CPTAC-2 retrospective on TCGA BRCA tumours
    "OVARY_2016": "tcga_rna",    # Zhang 2016, CPTAC-2 retrospective on TCGA OV tumours
    "COLON": "tcga_rna",         # Zhang 2014, CPTAC-2 retrospective on TCGA COAD/READ tumours (label-free)
    "COLON_2019": "unseen", "RENAL_2019": "unseen", "LUNG_2020_SMOKE": "unseen", "HEADNECK_2021": "unseen",
    "LIVER_VAL": "unseen", "STOMACH_2019": "unseen", "BRAIN": "unseen", "PROSTATE": "unseen", "LIVER": "unseen",
    "LUNG": "unseen",
}


def ccle_split(n=369):
    """The paper's split: te = first 74 of RandomState(42).permutation(n), tr_all = the other 295."""
    p = np.random.RandomState(42).permutation(n)
    nte = int(np.ceil(0.2 * n))
    return p[nte:], p[:nte]


def load_ccle(rna_path, prot_path):
    rna = joblib.load(rna_path)
    prot = joblib.load(prot_path)
    tr_all, te = ccle_split(len(rna))
    med = rna.iloc[tr_all].median(0)          # completion values (manuscript Eq. 7)
    return rna, prot, tr_all, te, med


def cohort_of(index):
    return pd.Index(index).str.replace(r"_\d+$", "", regex=True)


def _load_mat(path):
    df = pd.read_csv(path, sep="\t", index_col=0)
    df.index = df.index.astype(str)
    return df


def _to_symbols(df, e2s):
    idx = pd.Series(df.index)
    if idx.str.startswith("ENSG").mean() > 0.5:
        sym = idx.str.replace(r"\.\d+$", "", regex=True).map(e2s)
        keep = sym.notna().values
        df = df.loc[keep]
        df.index = sym[keep].values
    return df.groupby(level=0).mean()


def _find(raw_dir, cohort, kind):
    pats = [f"{cohort}__{kind}_matrix_*row*col.txt", f"{cohort}/{kind}_matrix_*row*col.txt"]
    if kind == "RNA":
        pats += [f"{cohort}__rna_matrix_*row*col.txt", f"{cohort}/rna_matrix_*row*col.txt"]
    for p in pats:
        hit = sorted(glob.glob(os.path.join(raw_dir, p)))
        if hit:
            return hit[0]
    raise FileNotFoundError(f"no {kind} matrix for {cohort} in {raw_dir}")


def load_external(valdata_dir, raw_dir):
    """Returns {platform: dict(rna=native-scale RNA (samples x genes, val_data gene list), prot=protein targets
    (val_data, cohort-native), cohort=cohort label per sample, sample_id=original sample ID)}."""
    meta_path = next(p for p in [os.path.join(raw_dir, "brain__rows_metadata.csv"),
                                 os.path.join(raw_dir, "brain", "rows_metadata.csv")] if os.path.exists(p))
    meta = pd.read_csv(meta_path)
    e2s = dict(zip(meta.ensembl_gene_id.astype(str), meta.gene_symbol.astype(str)))
    out = {}
    for plat, cohorts in GROUPS.items():
        jr = joblib.load(os.path.join(valdata_dir, f"{plat}_transcriptomics.joblib"))
        jp = joblib.load(os.path.join(valdata_dir, f"{plat}_proteomics.joblib"))
        assert list(jr.index) == list(jp.index)
        R, ids = [], {}
        for c in cohorts:
            dr = _load_mat(_find(raw_dir, c, "RNA"))
            dp = _load_mat(_find(raw_dir, c, "protein"))
            common = dp.columns.intersection(dr.columns)
            names = [f"{c.upper()}_{i + 1}" for i in range(len(common))]
            ids.update(dict(zip(names, common)))
            dr = dr[common]
            dr.columns = names
            R.append(_to_symbols(dr, e2s).T.reindex(columns=jr.columns).astype(np.float32))
            del dr, dp
        rna = pd.concat(R, axis=0).reindex(index=jr.index)
        del R
        out[plat] = dict(rna=rna, prot=jp.astype(np.float32), cohort=cohort_of(jr.index),
                         sample_id=pd.Index([ids[s] for s in jr.index]),
                         rna_genes_unmapped=int(rna.isna().all(0).sum()))
    return out


SKIPPED_ALIGNMENT = set()


def model_inputs(rna_native, cohort, genes, med, variant):
    """Completed RNA (samples x `genes`, CCLE gene order) for variant 'A' or 'B'."""
    X = rna_native.reindex(columns=genes).to_numpy(np.float64, copy=True)
    m = med.reindex(genes).to_numpy(np.float64)
    if variant == "B":
        for c in pd.unique(cohort):
            rows = np.flatnonzero(cohort == c)
            if np.nanmax(X[rows]) > 100:                       # linear scale -> log2(x + 1)
                X[rows] = np.log2(np.clip(X[rows], 0, None) + 1)
            fits = []
            for i in rows:
                o = np.isfinite(X[i])
                fits.append(np.polyfit(m[o], X[i, o], 1))
            fits = np.array(fits)
            if np.median(fits[:, 0]) < 0.2:
                # no gene-level scale to align (gene-centred or ratio RNA, e.g. LUNG_2020_SMOKE): leave as in A
                SKIPPED_ALIGNMENT.add(str(c))
                continue
            X[rows] = (X[rows] - fits[:, 1:2]) / fits[:, 0:1]
    miss = ~np.isfinite(X)
    X[miss] = np.broadcast_to(m, X.shape)[miss]
    return X.astype(np.float32), miss


def minmax_rows(X, low=1e-8):
    mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return ((X - mn) / np.where(mx > mn, mx - mn, 1) * (1 - low) + low).astype(np.float32)


class ENet:
    """The manuscript's saved CCLE z-score ElasticNet models (res_enet_zbig, 5,000 selected genes, refit on 369 lines),
    reduced to their nonzero coefficients by extract_enet_coefs.py."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}     # read each array once (NpzFile re-reads on every access)
        prots = list(z["proteins"])
        keep, seen = [], set()
        for i, p in enumerate(prots):          # one protein has two saved files: keep the first
            if p not in seen:
                seen.add(p)
                keep.append(i)
        self.proteins = [prots[i] for i in keep]
        self.columns = list(z["columns"])
        self.mean, self.std = z["mean"], z["std"]
        ptr, idx, val = z["ptr"], z["idx"], z["val"]
        self.idx = [idx[ptr[i]:ptr[i + 1]] for i in keep]
        self.val = [val[ptr[i]:ptr[i + 1]] for i in keep]
        self.intercept = z["intercept"][keep]

    def zscore(self, Xfull):
        return (Xfull - self.mean) / np.where(self.std > 0, self.std, 1)

    def predict(self, Xfull):
        Z = self.zscore(Xfull)
        out = np.empty((len(Xfull), len(self.proteins)), np.float32)
        for j in range(len(self.proteins)):
            out[:, j] = self.intercept[j] + Z[:, self.idx[j]] @ self.val[j]
        return out


def pearson_cols(pred, Y, min_n=3):
    """Pearson r per column over rows where both are finite; NaN when fewer than min_n pairs or no variance."""
    pred = np.asarray(pred, float)
    Y = np.asarray(Y, float)
    ok = np.isfinite(pred) & np.isfinite(Y)
    n = ok.sum(0)
    a = np.where(ok, pred, 0.0)
    b = np.where(ok, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = a.sum(0) / n, b.sum(0) / n
        da, db = np.where(ok, a - ma, 0), np.where(ok, b - mb, 0)
        r = (da * db).sum(0) / np.sqrt((da * da).sum(0) * (db * db).sum(0))
    r[(n < min_n) | ~np.isfinite(r)] = np.nan
    return r, n


def score_by_cohort(pred, prot, cohort, model, variant=""):
    """Long table: one row per (cohort, protein) with Pearson r across that cohort's samples."""
    rows = []
    P = prot.to_numpy(np.float64)
    pr = np.asarray(pred, float)
    for c in pd.unique(cohort):
        m = np.asarray(cohort == c)
        r, n = pearson_cols(pr[m], P[m])
        rows.append(pd.DataFrame({"cohort": c, "protein": prot.columns, "model": model, "variant": variant,
                                  "r": r, "n": n}))
    return pd.concat(rows, ignore_index=True)
