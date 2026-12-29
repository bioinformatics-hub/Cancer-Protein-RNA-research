"""CCLE and Collection A utilities. Native observed protein targets only in the revision."""

import glob
import os
import re

import joblib
import numpy as np
import pandas as pd

GROUPS = {
    "TMT": [
        "colon_2019",
        "renal_2019",
        "Endomet_val",
        "breast2020",
        "pedbrain_2020",
        "lung_2020_smoke",
        "lung_val",
        "lung2021",
        "headneck_2021",
        "pancrea2021",
        "brain_2021",
        "liver_val",
    ],
    "iTRAQ": ["breast_2016", "ovary_2016", "stomach_2019"],
    "LabelFree": ["brain", "colon", "prostate", "liver", "lung"],
}

# Overlap with scTranslator's stage-1 bulk pretraining (Liu et al. 2025, Methods "Pre-training datasets", refs 61-74):
# seven CPTAC studies (refs 65-71) plus all TCGA tumours with RNA and protein (RPPA).
#   seen        = the same CPTAC study is one of scTranslator's seven pretraining datasets
#   tcga_rna    = tumours from TCGA, whose RNA (and ~200 RPPA proteins) entered TCGA pretraining; MS proteome not seen
#   unseen      = no overlap that we can identify
PRETRAIN_OVERLAP = {
    "BREAST2020": "seen",  # Krug 2020, CPTAC prospective breast (scTranslator ref 71)
    "PEDBRAIN_2020": "seen",  # Petralia 2020, paediatric brain (ref 70)
    "LUNG_VAL": "seen",  # Gillette 2020, CPTAC LUAD, 110 tumours + 101 NATs = 211 (ref 68)
    "LUNG2021": "seen",  # Satpathy 2021, CPTAC LSCC (ref 67)
    "BRAIN_2021": "seen",  # Wang 2021, CPTAC GBM (ref 69)
    "PANCREA2021": "seen",  # Cao 2021, CPTAC PDAC (ref 66)
    "ENDOMET_VAL": "seen",  # Dou 2020, CPTAC endometrial (ref 65)
    "BREAST_2016": "tcga_rna",  # Mertins 2016, CPTAC-2 retrospective on TCGA BRCA tumours
    "OVARY_2016": "tcga_rna",  # Zhang 2016, CPTAC-2 retrospective on TCGA OV tumours
    "COLON": "tcga_rna",  # Zhang 2014, CPTAC-2 retrospective on TCGA COAD/READ tumours (label-free)
    "COLON_2019": "unseen",
    "RENAL_2019": "unseen",
    "LUNG_2020_SMOKE": "unseen",
    "HEADNECK_2021": "unseen",
    "LIVER_VAL": "unseen",
    "STOMACH_2019": "unseen",
    "BRAIN": "unseen",
    "PROSTATE": "unseen",
    "LIVER": "unseen",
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
    check_ccle(rna, prot)
    tr_all, te = ccle_split(len(rna))
    med = rna.iloc[tr_all].median(0)  # completion values (manuscript Eq. 7)
    return rna, prot, tr_all, te, med


def cohort_of(index):
    return pd.Index(index).str.replace(r"_\d+$", "", regex=True)


def _load_mat(path):
    import csv

    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"))[1:]
        if len(set(header)) != len(header) or any(not v.strip() for v in header):
            raise ValueError(f"Bad sample IDs: {path}")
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
    pats = [
        f"{cohort}__{kind}_matrix_*row*col.txt",
        f"{cohort}/{kind}_matrix_*row*col.txt",
    ]
    if kind == "RNA":
        pats += [
            f"{cohort}__rna_matrix_*row*col.txt",
            f"{cohort}/rna_matrix_*row*col.txt",
        ]
    hit = sorted(
        {
            os.path.normcase(os.path.abspath(h)): h
            for p in pats
            for h in glob.glob(os.path.join(raw_dir, p))
        }.values()
    )
    if len(hit) > 1:
        raise ValueError(f"Ambiguous source: {hit}")
    if hit:
        return hit[0]
    raise FileNotFoundError(f"no {kind} matrix for {cohort} in {raw_dir}")


def check_ccle(rna, prot):
    if not rna.index.equals(prot.index) or not rna.index.is_unique:
        raise ValueError("CCLE matrices must have identical, unique ordered row IDs")
    for d in (rna, prot):
        if not d.columns.is_unique or not np.isfinite(d.to_numpy()).all():
            raise ValueError("Expect unique complete CCLE features")
    if len(rna) != 369:
        raise ValueError("Expected 369 CCLE rows")


def load_external(valdata_dir, raw_dir):
    # Keep argument for CLI compatibility. Never use legacy val_data as truth.
    meta_path = next(
        (
            p
            for p in (
                os.path.join(raw_dir, "brain__rows_metadata.csv"),
                os.path.join(raw_dir, "brain", "rows_metadata.csv"),
            )
            if os.path.isfile(p)
        ),
        None,
    )
    if not meta_path:
        raise FileNotFoundError("Collection_A/brain/rows_metadata.csv")
    meta = pd.read_csv(meta_path).dropna(subset=["ensembl_gene_id", "gene_symbol"])
    e2s = dict(
        zip(
            meta.ensembl_gene_id.astype(str).str.split(".").str[0],
            meta.gene_symbol.astype(str),
        )
    )
    out = {}
    for plat, cohorts in GROUPS.items():
        R, P, ids = [], [], []
        for c in cohorts:
            a, b = [
                _load_mat(_find(raw_dir, c, t)).replace([np.inf, -np.inf], np.nan)
                for t in ("RNA", "protein")
            ]
            common = b.columns.intersection(a.columns, sort=False)
            if not len(common) or not a.columns.is_unique or not b.columns.is_unique:
                raise ValueError(c)
            names = pd.Index([f"{c.upper()}_{i + 1}" for i in range(len(common))])
            x, y = [
                _to_symbols(t.loc[:, common], e2s).T.dropna(axis=1, how="all")
                for t in (a, b)
            ]
            keep = (x.isna().mean(axis=1) <= 0.5) & (y.isna().mean(axis=1) <= 0.5)
            if keep.sum() < 3:
                raise ValueError(f"Too few paired rows for {c}")
            ids.extend(common[keep])
            for t, frames in ((x, R), (y, P)):
                t = t.loc[keep].copy()
                t.index = names[keep]
                t = t.loc[:, t.isna().mean() <= 0.5]
                if not t.shape[1]:
                    raise ValueError(c)
                frames.append(t.astype(np.float32))
        rna, prot = pd.concat(R), pd.concat(P)
        out[plat] = dict(
            rna=rna, prot=prot, cohort=cohort_of(rna.index), sample_id=pd.Index(ids)
        )
    return out


def patient_split(groups, k, seed):
    """Randomized subset sum retains intact patients and exactly k samples."""
    gs = np.asarray(groups, str)
    if any(not x.strip() for x in gs):
        raise ValueError("Missing patient")
    rng = np.random.default_rng(seed)
    sums = {0: []}
    for g in rng.permutation(np.unique(gs)):
        ix = np.flatnonzero(gs == g).tolist()
        for size, taken in list(sums.items()):
            if size + len(ix) <= k:
                sums.setdefault(size + len(ix), taken + ix)
        if k in sums:
            break
    if k not in sums or len(gs) - k < 3:
        raise ValueError(f"No valid whole-patient split at k={k}")
    tr = np.asarray(sums[k], int)
    return tr, np.setdiff1d(np.arange(len(gs)), tr)


def patient_ids(d, rows, mapping):
    c = str(d["cohort"][rows[0]])
    return np.array([mapping[(c, str(d["sample_id"][i]))] for i in rows])


def patient_map(path):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = ["cohort", "sample_id", "patient_id"]
    t = t[cols].apply(lambda s: s.str.strip())
    if (
        t.patient_id.str.lower()
        .isin(["unknown", "null", "none", "n/a", "nan", "?"])
        .any()
        or (t == "").any().any()
        or t.duplicated(cols[:2]).any()
    ):
        raise ValueError("Blank or duplicate patient metadata")
    return t.set_index(cols[:2]).patient_id.to_dict()


def sha(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_layout(state, genes, gids, prots, pids, rna, prot, base):
    with np.load(
        os.path.join(os.path.dirname(state), "layout.npz"), allow_pickle=False
    ) as z:
        for k, v in dict(
            genes=genes,
            gids=gids,
            proteins=prots,
            pids=pids,
            lines=rna.index.astype(str),
            all_genes=rna.columns,
            all_proteins=prot.columns,
        ).items():
            if not np.array_equal(z[k], np.asarray(v)):
                raise ValueError(f"Changed layout: {k}")
        if str(z["checkpoint"]) != sha(state) or str(z["base"]) != sha(base):
            raise ValueError("Checkpoint mismatch")
        if str(z["target_stats"]) != "train" or str(z["targets"]) != "zscore":
            raise ValueError("Expected train-only z-score fit")
        tr, te = ccle_split(len(rna))
        if not np.array_equal(z["test"], te) or not np.array_equal(
            z["train"], tr[np.random.default_rng(0).permutation(len(tr))[30:]]
        ):
            raise ValueError("Split mismatch")


SKIPPED_ALIGNMENT = set()


def model_inputs(rna_native, cohort, genes, med, variant):
    """Completed RNA (samples x `genes`, CCLE gene order) for variant 'A' or 'B'."""
    X = rna_native.reindex(columns=genes).to_numpy(np.float64, copy=True)
    m = med.reindex(genes).to_numpy(np.float64)
    if variant == "Log":
        for c in ("RENAL_2019", "BRAIN", "LIVER"):
            rows = np.flatnonzero(cohort == c)
            if len(rows) and np.nanmin(X[rows]) >= 0:
                X[rows] = np.log2(X[rows] + 1)
            elif len(rows):
                SKIPPED_ALIGNMENT.add(str(c))
    if variant == "B":
        for c in pd.unique(cohort):
            rows = np.flatnonzero(cohort == c)
            if (
                c in {"RENAL_2019", "BRAIN", "LIVER"} and np.nanmin(X[rows]) >= 0
            ):  # linear scale -> log2(x + 1)
                X[rows] = np.log2(np.clip(X[rows], 0, None) + 1)
            fits = []
            for i in rows:
                o = np.isfinite(X[i])
                fits.append(
                    np.polyfit(m[o], X[i, o], 1)
                    if o.sum() >= 3 and np.ptp(m[o]) > 0
                    else [0.0, 0.0]
                )
            fits = np.array(fits)
            if np.median(fits[:, 0]) < 0.2 or (fits[:, 0] <= 1e-8).any():
                X[rows] = rna_native.iloc[rows].reindex(columns=genes).to_numpy(float)
                # no gene-level scale to align (gene-centred or ratio RNA, e.g. LUNG_2020_SMOKE): leave as in A
                SKIPPED_ALIGNMENT.add(str(c))
                continue
            X[rows] = (X[rows] - fits[:, 1:2]) / fits[:, 0:1]
    miss = ~np.isfinite(X)
    X[miss] = np.broadcast_to(m, X.shape)[miss]
    return X.astype(np.float32), miss


def minmax_rows(X, low=1e-8):
    mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return ((X - mn) / np.where(mx > mn, mx - mn, 1) * (1 - low) + low).astype(
        np.float32
    )


class ENet:
    """The manuscript's saved CCLE z-score ElasticNet models (res_enet_zbig, 5,000 selected genes, historical or development fits),
    reduced to their nonzero coefficients by extract_enet_coefs.py."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            z = {
                k: f[k] for k in f.files
            }  # read each array once (NpzFile re-reads on every access)
        prots = list(z["proteins"])
        keep, seen = [], set()
        for i, p in enumerate(prots):  # one protein has two saved files: keep the first
            if p not in seen:
                seen.add(p)
                keep.append(i)
        self.proteins = [prots[i] for i in keep]
        self.columns = list(z["columns"])
        self.mean, self.std = z["mean"], z["std"]
        ptr, idx, val = z["ptr"], z["idx"], z["val"]
        self.idx = [idx[ptr[i] : ptr[i + 1]] for i in keep]
        self.val = [val[ptr[i] : ptr[i + 1]] for i in keep]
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
    for arr in (pred, Y):
        flat = np.where(ok, arr, -np.inf).max(0) <= np.where(ok, arr, np.inf).min(0)
        r[flat] = np.nan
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
        rows.append(
            pd.DataFrame(
                {
                    "cohort": c,
                    "protein": prot.columns,
                    "model": model,
                    "variant": variant,
                    "r": r,
                    "n": n,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)
