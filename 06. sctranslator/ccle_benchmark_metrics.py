"""Score a saved CCLE run only. Set --target_stats dev for the original 295-statistic predictions.
The revised full comparison uses prna.py table1. This script reports FT alone and training-mean MSE."""

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import extval_core as xc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument(
    "--rna", default=os.path.join(HERE, "data", "transcriptomics_filtered.joblib")
)
ap.add_argument(
    "--prot", default=os.path.join(HERE, "data", "proteomics_matched.joblib")
)
ap.add_argument(
    "--pred",
    default=os.path.join(HERE, "results", "finetune_train_v2", "test_predictions.npz"),
    help="test_predictions.npz written by finetune_ccle.py",
)
ap.add_argument(
    "--proteins",
    default=None,
    help="text file, one protein per line (the matched set for Table 1)",
)
ap.add_argument(
    "--target_stats",
    choices=["dev", "train"],
    default="train",
    help="which lines the z-score statistics came from in the run being scored; must match the "
    "--target_stats of finetune_ccle.py (dev = all 295, train = the 265 excluding validation)",
)
ap.add_argument(
    "--out", default=os.path.join(HERE, "results", "ccle_ft_summary_v2.csv")
)
args = ap.parse_args()

rna = joblib.load(args.rna)
prot = joblib.load(args.prot)
tr_all, te = xc.ccle_split(len(prot))
stat_rows = (
    tr_all
    if args.target_stats == "dev"
    else tr_all[np.random.default_rng(0).permutation(len(tr_all))[30:]]
)


xc.check_ccle(rna, prot)
with np.load(args.pred, allow_pickle=False) as z:
    if "targets" in z and str(z["targets"]) != "zscore":
        raise ValueError("Need a per-protein z-score fit")
    if "target_stats" in z and str(z["target_stats"]) != args.target_stats:
        raise ValueError("Target statistics mismatch")
    if "test_lines" not in z or list(z["test_lines"].astype(str)) != list(
        prot.index[te].astype(str)
    ):
        raise ValueError("CCLE test IDs required in exact order")
    names = pd.Index(z["proteins"].astype(str))
    if not names.is_unique:
        raise ValueError("Repeated protein")
    truth = prot[names].to_numpy(np.float32)
    mu = truth[stat_rows].mean(0)
    sd = truth[stat_rows].std(0) + 1e-6
    if "mu" in z:
        np.testing.assert_allclose(mu, z["mu"], atol=1e-5)
        np.testing.assert_allclose(sd, z["sd"], atol=1e-5)
        mu, sd = z["mu"], z["sd"]
    pred = pd.DataFrame(z["pred"] * sd + mu, columns=names)
if args.proteins:
    with open(args.proteins, encoding="utf-8-sig") as f:
        want = [s.strip() for s in f if s.strip()]
    if not want or len(want) != len(set(want)) or set(want) - set(names):
        raise ValueError("Incomplete or ambiguous protein list")
    pred = pred[want]
a = pred.to_numpy(float)
b = prot[pred.columns].iloc[te].to_numpy(float)
if not np.isfinite(a).all():
    raise ValueError("Non-finite predictions")
with np.errstate(divide="ignore", invalid="ignore"):
    frame = pd.DataFrame(
        dict(
            pcc=xc.pearson_cols(a, b)[0],
            mse=((a - b) ** 2).mean(0),
            cosine=(a * b).sum(0)
            / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)),
            mean_baseline_mse=(
                (b - prot[pred.columns].iloc[tr_all].mean().to_numpy()) ** 2
            ).mean(0),
        ),
        index=pred.columns,
    )
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
frame.to_csv(os.path.splitext(args.out)[0] + "_per_protein.csv", index_label="protein")
summary = frame.agg(["count", "mean", "median", "std"])
summary.to_csv(args.out)
print(summary)
