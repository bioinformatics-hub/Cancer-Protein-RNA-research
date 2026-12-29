"""Table 1 row for the fine-tuned scTranslator, on the original processed CCLE protein scale.

finetune_ccle.py trains and scores on per-protein z-scores, so its saved predictions are in z-units. This script
inverts that transform with the same statistics the training used (per-protein mean and sd of the development lines),
which puts the predictions back on the processed CCLE protein scale, and reports PCC, MSE and cosine there. The
ElasticNet column comes from the test metrics the saved artifacts already carry, which are on that same scale, so the
two are directly comparable.

Pass --proteins with the matched protein list to score exactly the set used in Table 1. Without it, every protein the
model predicts is scored.

Definitions, so the numbers can be matched against another implementation:
  PCC     per protein, Pearson across the held-out lines, then mean and median over proteins
  MSE     per protein, mean squared error across the held-out lines, then mean and median over proteins
  cosine  per protein, cosine between its predicted and observed vectors across the held-out lines (this is how the
          ElasticNet artifacts store it). --cosine_axis sample gives the other convention, across proteins within a
          sample, which is what the scTranslator paper reports.
Two references are printed with them: predicting each protein's development-set mean (the mean-profile baseline),
and the same-gene proxy, each protein predicted by its own mRNA.

Usage:
  python "07. sctranslator/ccle_benchmark_metrics.py"
  python "07. sctranslator/ccle_benchmark_metrics.py" --proteins data/matched_4100.txt
"""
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
ap.add_argument("--rna", default=os.path.join(HERE, "data", "transcriptomics_filtered.joblib"))
ap.add_argument("--prot", default=os.path.join(HERE, "data", "proteomics_matched.joblib"))
ap.add_argument("--pred", default=os.path.join(HERE, "results", "finetune_ccle", "test_predictions.npz"),
                help="test_predictions.npz written by finetune_ccle.py")
ap.add_argument("--enet_metrics", default=os.path.join(HERE, "data", "enet_zbig_test_metrics.csv"),
                help="written by extract_enet_coefs.py; omit to leave the ElasticNet column out")
ap.add_argument("--proteins", default=None, help="text file, one protein per line (the matched set for Table 1)")
ap.add_argument("--target_stats", choices=["dev", "train"], default="dev",
                help="which lines the z-score statistics came from in the run being scored; must match the "
                     "--target_stats of finetune_ccle.py (dev = all 295, train = the 265 excluding validation)")
ap.add_argument("--cosine_axis", choices=["protein", "sample"], default="protein")
ap.add_argument("--out", default=os.path.join(HERE, "results", "ccle_benchmark_metrics.csv"))
args = ap.parse_args()

rna = joblib.load(args.rna)
prot = joblib.load(args.prot)
tr_all, te = xc.ccle_split(len(prot))
stat_rows = tr_all if args.target_stats == "dev" else tr_all[np.random.default_rng(0).permutation(len(tr_all))[30:]]

def load_predictions(path):
    """numpy raises only when an object array is read, so the keys are touched here rather than at np.load."""
    for allow in (False, True):
        z = np.load(path, allow_pickle=allow)
        try:
            out = (z["pred"], [str(p) for p in z["proteins"]],
                   [str(s) for s in z["test_lines"]] if "test_lines" in z else None)
        except ValueError:
            continue                      # names stored as object arrays by a run that predates the str dtype
        if allow:
            print("note: this file stores its names as object arrays, so it was read with allow_pickle=True; "
                  "runs made with the current finetune_ccle.py do not need that")
        return out
    raise SystemExit(f"could not read {path}")


pred_z, prots, saved = load_predictions(args.pred)
if saved is not None and list(prot.index[te]) != saved:
    raise SystemExit("the saved test lines do not match the split in extval_core.ccle_split")

keep = list(range(len(prots)))
if args.proteins:
    want = {l.strip() for l in open(args.proteins) if l.strip()}
    keep = [i for i, p in enumerate(prots) if p in want]
    missing = sorted(want - {prots[i] for i in keep})
    print(f"protein list: {len(want)} requested, {len(keep)} predicted by the model"
          + (f", {len(missing)} not in its output (first few: {missing[:5]})" if missing else ""))
prots = [prots[i] for i in keep]
pred_z = pred_z[:, keep]

Y = prot[prots].to_numpy(np.float64)
mu, sd = Y[stat_rows].mean(0), Y[stat_rows].std(0) + 1e-6      # exactly as finetune_ccle.py built the targets
pred = pred_z * sd + mu                                        # back to the processed CCLE protein scale
Yte = Y[te]


def cosine(A, B, axis):
    A, B = (A, B) if axis == "sample" else (A.T, B.T)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))


def summarise(name, P):
    r, _ = xc.pearson_cols(P, Yte)
    mse = ((P - Yte) ** 2).mean(0)
    cos = cosine(P, Yte, args.cosine_axis)
    return dict(model=name, n_proteins=P.shape[1],
                pcc_mean=np.nanmean(r), pcc_median=np.nanmedian(r),
                mse_mean=np.nanmean(mse), mse_median=np.nanmedian(mse),
                cosine_mean=np.nanmean(cos), cosine_median=np.nanmedian(cos))


rows = [summarise("scTranslator fine-tuned", pred)]

# the baseline predicts each protein's development-set mean, so it has no variance across lines: only MSE means
# anything for it, and it is the reference the MSE column should be read against
base = np.broadcast_to(mu, Yte.shape)
rows.append(dict(model="mean-profile baseline", n_proteins=len(prots), pcc_mean=np.nan, pcc_median=np.nan,
                 mse_mean=((base - Yte) ** 2).mean(0).mean(), mse_median=np.median(((base - Yte) ** 2).mean(0)),
                 cosine_mean=np.nan, cosine_median=np.nan))

# the proxy predicts each protein from its own mRNA, which is on the RNA scale, so MSE and cosine against protein
# values are not comparable with the model rows; only its correlation is
same = [p for p in prots if p in rna.columns]
if same:
    Ps = rna.loc[prot.index[te], same].to_numpy(np.float64)
    Ys = Y[np.ix_(te, [prots.index(p) for p in same])]
    r, _ = xc.pearson_cols(Ps, Ys)
    rows.append(dict(model="same-gene proxy", n_proteins=len(same), pcc_mean=np.nanmean(r), pcc_median=np.nanmedian(r),
                     mse_mean=np.nan, mse_median=np.nan, cosine_mean=np.nan, cosine_median=np.nan))

if args.enet_metrics and os.path.exists(args.enet_metrics):
    em = pd.read_csv(args.enet_metrics).set_index("protein").reindex(prots).dropna(how="all")
    rows.append(dict(model="ElasticNet (res_enet_zbig, stored)", n_proteins=len(em),
                     pcc_mean=em.test_pearson_corr.mean(), pcc_median=em.test_pearson_corr.median(),
                     mse_mean=em.test_mse.mean(), mse_median=em.test_mse.median(),
                     cosine_mean=em.test_cosine_similarity.mean(), cosine_median=em.test_cosine_similarity.median()))
else:
    print(f"(no ElasticNet metrics at {args.enet_metrics}; run extract_enet_coefs.py to add that column)")

T = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
T.to_csv(args.out, index=False)
pd.set_option("display.width", 200)
print(f"\n{len(te)} held-out lines, cosine per {args.cosine_axis}, z-score statistics from the "
      f"{len(stat_rows)} {args.target_stats} lines\n")
print(T.round(4).to_string(index=False))
print(f"\nwrote {args.out}")
