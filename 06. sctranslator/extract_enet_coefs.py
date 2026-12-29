"""Reduce the saved ElasticNet models (res_enet_zbig) to the two files the rest of this stage needs.

The z-score ElasticNet models from `02. elasticNet/new_pipeline_8020` (k=5000 feature selection) are stored one h5
per protein, each holding an xz-compressed pickle of the fitted estimator plus its normaliser over all 22,614 genes.
Loading 5,113 of those for every prediction is slow, so this script writes:

  enet_zbig_coefs.npz        the nonzero coefficients of every protein's model, the shared input normaliser
                             (gene order, mean, sd) and the intercepts. extval_core.ENet reads this.
  enet_zbig_test_metrics.csv the test metrics each artifact already stores (test_pearson_corr, test_mse,
                             test_cosine_similarity), one row per protein, as fitted on 295 and scored on the 74
                             held-out lines. ccle_benchmark_metrics.py reads this for the ElasticNet column.

The normaliser is identical across all models, and the script fails loudly if that stops being true.

Note on the metrics: `test_mse` in these artifacts is on the processed CCLE protein scale, not in z-units. The check
is `test_mse / (var_test * (1 - r^2))`, whose median over proteins is 1.04 on the processed scale against 0.39 in
unit-variance z. ccle_benchmark_metrics.py therefore compares it directly with scTranslator's rescaled MSE.

Usage:
  python "06. sctranslator/extract_enet_coefs.py" --models <dir or zip with the *_enet_8020_zscore_fast_k5000.h5 files>

Reading the artifacts does not import sklearn. The estimator is unpickled through a restricted Unpickler that
substitutes a stub for sklearn classes and allows numpy only, which keeps the output independent of the sklearn
version that wrote them (they were written with 1.7.2) and avoids executing anything else the pickles may reference.
"""
import argparse
import glob
import hashlib
import io
import lzma
import os
import pickle
import zipfile

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=os.path.join(HERE, "data", "res_enet_zbig"),
                help="folder of *.h5 artifacts, or one or more .zip archives of them (glob allowed)")
ap.add_argument("--out_coefs", default=os.path.join(HERE, "data", "enet_zbig_coefs.npz"))
ap.add_argument("--out_metrics", default=os.path.join(HERE, "data", "enet_zbig_test_metrics.csv"))
args = ap.parse_args()


class _Stub:
    """Stands in for the sklearn estimator: __setstate__ copies the pickled attributes (coef_, intercept_) onto it."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("sklearn"):
            return _Stub
        if module.startswith("numpy"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def read_artifact(blob):
    with h5py.File(io.BytesIO(blob), "r") as f:
        raw = bytes(f["model/artifact_pickle_xz"][()])
        art = _RestrictedUnpickler(io.BytesIO(lzma.decompress(raw))).load()
        met = {k: float(v) for k, v in f["metrics"].attrs.items() if isinstance(v, (int, float, np.floating))}
        protein = f.attrs["protein"]
        protein = protein.decode() if isinstance(protein, bytes) else str(protein)
    return protein, art, met


def iter_blobs(spec):
    """Yield (name, bytes) for every artifact, from a folder of h5 files or from zip archives of them."""
    zips = sorted(glob.glob(spec)) if spec.endswith(".zip") or "*" in spec else []
    zips = [z for z in zips if z.endswith(".zip")]
    if zips:
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for info in zf.infolist():
                    if info.filename.endswith(".h5"):
                        yield os.path.basename(info.filename), zf.read(info)
        return
    files = sorted(glob.glob(os.path.join(spec, "*.h5"))) or sorted(glob.glob(spec))
    if not files:
        raise SystemExit(f"no .h5 artifacts found at {spec}")
    for p in files:
        with open(p, "rb") as fh:
            yield os.path.basename(p), fh.read()


norm_hash = None
columns = mean = sd = None
proteins, files, idx_parts, val_parts, ptr, intercepts, metrics = [], [], [], [], [0], [], []
seen = set()

for name, blob in iter_blobs(args.models):
    protein, art, met = read_artifact(blob)
    if protein in seen:                       # the released folder has one duplicate, ARIH2 ... (1).h5
        print(f"  skipping duplicate artifact for {protein} ({name})")
        continue
    seen.add(protein)
    nz = art["normalizer"]
    h = hashlib.sha1(np.asarray(nz["mean"]).tobytes() + np.asarray(nz["std"]).tobytes()
                     + "|".join(nz["columns"]).encode()).hexdigest()
    if norm_hash is None:
        norm_hash = h
        columns = [str(c) for c in nz["columns"]]
        mean = np.asarray(nz["mean"], float)
        sd = np.asarray(nz["std"], float)
        cidx = {c: i for i, c in enumerate(columns)}
    elif h != norm_hash:
        raise SystemExit(f"{protein} has a different input normaliser; extval_core.ENet assumes one shared normaliser")
    coef = np.asarray(art["model"].coef_, float)
    sel = list(art["selected_features"])
    k = np.flatnonzero(coef)
    idx_parts.append(np.array([cidx[str(sel[i])] for i in k], np.int32))
    val_parts.append(coef[k])
    ptr.append(ptr[-1] + len(k))
    intercepts.append(float(art["model"].intercept_))
    proteins.append(protein)
    files.append(name)
    metrics.append(dict(protein=protein, **met))
    if len(proteins) % 1000 == 0:
        print(f"  {len(proteins)} models", flush=True)

os.makedirs(os.path.dirname(args.out_coefs) or ".", exist_ok=True)
np.savez_compressed(args.out_coefs, proteins=np.array(proteins, dtype=str), files=np.array(files, dtype=str),
                    idx=np.concatenate(idx_parts), val=np.concatenate(val_parts), ptr=np.array(ptr),
                    intercept=np.array(intercepts), columns=np.array(columns, dtype=str), mean=mean, std=sd)
pd.DataFrame(metrics).to_csv(args.out_metrics, index=False)
nnz = np.diff(ptr)
print(f"\n{len(proteins)} models, {len(columns)} genes in the normaliser")
print(f"nonzero coefficients per model: median {int(np.median(nnz))}, range {nnz.min()}-{nnz.max()}")
print(f"wrote {args.out_coefs} and {args.out_metrics}")
