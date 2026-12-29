"""Scores and comparisons for the external validation (tests 1-4). CPU only, a few minutes.

Reads the scTranslator outputs of external_transfer.py (test 1) and, if present,
external_fewshot.py (test 2); computes the same-gene proxy and the manuscript's ElasticNet
(saved res_enet_zbig models, via enet_zbig_coefs.npz) on exactly the same samples and proteins.

Summaries follow the manuscript's Table 2: Pearson r per protein within each cohort, the median over proteins per cohort,
then the median of the cohort medians per platform, with a 95% bootstrap interval over cohorts (2,000 resamples).
Two protein universes: each model's own (as in Table 2) and the matched one (proteins evaluable by every model in that
cohort), which is the one to use for head-to-head comparisons.

Test 3: cohorts split by overlap with scTranslator's bulk pretraining (extval_core.PRETRAIN_OVERLAP).
Test 4: per cohort, the paired difference in protein-wise r (scTranslator - ElasticNet, scTranslator - proxy):
        median over proteins, a Wilcoxon signed-rank test over proteins, and a bootstrap over the cohort's samples
        (proteins are not independent, so the sample bootstrap is the honest interval); plus per-protein gains by
        how well the protein's own mRNA predicts it.

Usage (from the repository root, CPU):
  python "07. sctranslator/external_analysis.py"
Outputs (results/external_analysis/): summary_platform.csv, per_cohort.csv, overlap_split.csv,
        paired_tests.csv, protein_gains.csv, fewshot_summary.csv, fewshot_per_cohort.csv, scores_long.csv.gz
"""
import argparse
import glob
import os
import sys

import math

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import extval_core as xc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rna", default=os.path.join(HERE, "data", "transcriptomics_filtered.joblib"))
ap.add_argument("--prot", default=os.path.join(HERE, "data", "proteomics_matched.joblib"))
ap.add_argument("--valdata", default=os.path.join(HERE, "data", "val_data"))
ap.add_argument("--raw_dir", default=os.path.join(HERE, "data", "Collection_A"))
ap.add_argument("--enet", default=os.path.join(HERE, "data", "enet_zbig_coefs.npz"))
ap.add_argument("--transfer", default=os.path.join(HERE, "results", "external_transfer"))
ap.add_argument("--fewshot", nargs="*", default=None, help="few-shot output folders (default: results/external_fewshot_*)")
ap.add_argument("--out", default=os.path.join(HERE, "results", "external_analysis"))
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--n_boot_samples", type=int, default=200)
args = ap.parse_args()


def wilcoxon_p(d):
    """Two-sided Wilcoxon signed-rank p-value, normal approximation with tie correction (no SciPy needed;
    the protein counts here are in the thousands)."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n < 10:
        return np.nan
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    w = ranks[d > 0].sum()
    mu = n * (n + 1) / 4
    _, cnt = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (cnt ** 3 - cnt).sum() / 48
    z = (w - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)
PLAT = {c.upper(): p for p, cs in xc.GROUPS.items() for c in cs}

rna, prot, tr_all, te, med = xc.load_ccle(args.rna, args.prot)
EXT = xc.load_external(args.valdata, args.raw_dir)
en = xc.ENet(args.enet)
genes_all = list(rna.columns)

# ---------- predictions for every model on every external sample ----------
PRED = {}      # (model, variant, platform) -> (pred array, protein list)
for plat, d in EXT.items():
    rna_e, prot_e, coh = d["rna"], d["prot"], d["cohort"]
    pg = [p for p in en.proteins if p in prot_e.columns and p in rna_e.columns]
    PRED[("proxy", "native", plat)] = (rna_e[pg].to_numpy(np.float32), pg)
    cols = [p for p in en.proteins if p in prot_e.columns]
    pidx = [en.proteins.index(p) for p in cols]
    for v in ["A", "B"]:
        Xf, _ = xc.model_inputs(rna_e, coh, genes_all, med, v)
        PRED[("ElasticNet", v, plat)] = (en.predict(Xf)[:, pidx], cols)
        f = os.path.join(args.transfer, f"pred_{v}_{plat}.npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False)
            names = list(z["samples"])
            sp = list(z["proteins"])
            cols_s = [p for p in sp if p in prot_e.columns]
            P = np.full((len(prot_e), len(cols_s)), np.nan, np.float32)
            rows = prot_e.index.get_indexer(names)
            P[rows] = z["pred"][:, [sp.index(p) for p in cols_s]]
            PRED[("scTranslator", v, plat)] = (P, cols_s)

# ---------- long table of protein-wise r ----------
L = []
for (m, v, plat), (P, cols) in PRED.items():
    d = EXT[plat]
    s = xc.score_by_cohort(P, d["prot"][cols], d["cohort"], m, v)
    s["platform"] = plat
    L.append(s)
L = pd.concat(L, ignore_index=True).dropna(subset=["r"])
L["overlap"] = L.cohort.map(xc.PRETRAIN_OVERLAP)
L.to_csv(os.path.join(args.out, "scores_long.csv.gz"), index=False)

# matched universe: proteins evaluable by every model present for that cohort
models = sorted(set(zip(L.model, L.variant)))
key = L.groupby(["cohort", "protein"]).apply(lambda g: len(set(zip(g.model, g.variant)))).rename("k")
cohort_models = L.groupby("cohort").apply(lambda g: len(set(zip(g.model, g.variant)))).rename("km")
km = key.reset_index().merge(cohort_models.reset_index(), on="cohort")
matched = set(map(tuple, km.loc[km.k == km.km, ["cohort", "protein"]].values))
L["matched"] = [(c, p) in matched for c, p in zip(L.cohort, L.protein)]


def boot_median_of_medians(vals, n=args.n_boot):
    vals = np.asarray(vals, float)
    b = np.median(vals[rng.integers(0, len(vals), (n, len(vals)))], axis=1)
    return np.median(vals), np.quantile(b, 0.025), np.quantile(b, 0.975)


rows = []
for universe, sub in [("own", L), ("matched", L[L.matched])]:
    cm = sub.groupby(["model", "variant", "platform", "cohort"]).r.median().reset_index()
    for (m, v, plat), g in cm.groupby(["model", "variant", "platform"]):
        mm, lo, hi = boot_median_of_medians(g.r.values)
        rows.append(dict(universe=universe, model=m, variant=v, platform=plat, n_cohorts=len(g),
                         median_of_cohort_medians=mm, ci_lo=lo, ci_hi=hi))
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(args.out, "summary_platform.csv"), index=False)

per_cohort = (L[L.matched].groupby(["platform", "cohort", "overlap", "model", "variant"]).r.median()
              .unstack(["model", "variant"]))
per_cohort.columns = [f"{a}_{b}" for a, b in per_cohort.columns]
per_cohort["n_matched_proteins"] = L[L.matched].groupby("cohort").protein.nunique().reindex(per_cohort.index.get_level_values("cohort")).values
per_cohort.to_csv(os.path.join(args.out, "per_cohort.csv"))

# ---------- test 3: overlap split ----------
o_rows = []
for v in ["A", "B"]:
    for ref in [("ElasticNet", v), ("proxy", "native")]:
        a = f"scTranslator_{v}"
        b = f"{ref[0]}_{ref[1]}"
        if a not in per_cohort or b not in per_cohort:
            continue
        diff = (per_cohort[a] - per_cohort[b]).rename("diff").dropna().reset_index()
        for grp, g in diff.groupby("overlap"):
            o_rows.append(dict(variant=v, comparison=f"scTranslator - {ref[0]}", overlap=grp, n_cohorts=len(g),
                               median_diff=g["diff"].median(), cohorts=", ".join(g.cohort)))
pd.DataFrame(o_rows).to_csv(os.path.join(args.out, "overlap_split.csv"), index=False)

# ---------- test 4: paired tests per cohort ----------
p_rows = []
for v in ["A", "B"]:
    for ref_m, ref_v in [("ElasticNet", v), ("proxy", "native")]:
        for plat, d in EXT.items():
            if ("scTranslator", v, plat) not in PRED:
                continue
            Ps, cs = PRED[("scTranslator", v, plat)]
            Pr, cr = PRED[(ref_m, ref_v, plat)]
            for c in pd.unique(d["cohort"]):
                sub = L[L.matched & (L.cohort == c)]
                prots_c = sorted(set(sub.protein))
                if not prots_c or not np.isfinite(Ps[np.asarray(d["cohort"] == c)]).any():
                    continue
                m = np.asarray(d["cohort"] == c)
                Y = d["prot"].loc[m, prots_c].to_numpy(float)
                A = Ps[m][:, [cs.index(p) for p in prots_c]]
                B = Pr[m][:, [cr.index(p) for p in prots_c]]
                ra, _ = xc.pearson_cols(A, Y)
                rb, _ = xc.pearson_cols(B, Y)
                ok = np.isfinite(ra) & np.isfinite(rb)
                dlt = ra[ok] - rb[ok]
                pw = wilcoxon_p(dlt)
                n = m.sum()
                bs = []
                for _ in range(args.n_boot_samples):
                    ii = rng.integers(0, n, n)
                    a_, _ = xc.pearson_cols(A[ii][:, ok], Y[ii][:, ok])
                    b_, _ = xc.pearson_cols(B[ii][:, ok], Y[ii][:, ok])
                    bs.append(np.nanmedian(a_ - b_))
                p_rows.append(dict(variant=v, comparison=f"scTranslator - {ref_m}", platform=plat, cohort=c,
                                   overlap=xc.PRETRAIN_OVERLAP[c], n_samples=n, n_proteins=int(ok.sum()),
                                   median_diff=np.median(dlt), frac_proteins_better=np.mean(dlt > 0),
                                   wilcoxon_p=pw, boot_ci_lo=np.quantile(bs, 0.025), boot_ci_hi=np.quantile(bs, 0.975)))
pd.DataFrame(p_rows).to_csv(os.path.join(args.out, "paired_tests.csv"), index=False)

# ---------- test 4: per-protein gains vs how well the protein's own mRNA predicts it ----------
g_rows = []
W = L[L.matched].pivot_table(index=["cohort", "protein"], columns=["model", "variant"], values="r")
W.columns = [f"{a}_{b}" for a, b in W.columns]
for v in ["A", "B"]:
    a = f"scTranslator_{v}"
    if a not in W:
        continue
    t = W[[a, f"ElasticNet_{v}", "proxy_native"]].dropna()
    t["gain_vs_EN"] = t[a] - t[f"ElasticNet_{v}"]
    t["gain_vs_proxy"] = t[a] - t["proxy_native"]
    t["proxy_bin"] = pd.cut(t["proxy_native"], [-1, 0.2, 0.4, 0.6, 1], labels=["<0.2", "0.2-0.4", "0.4-0.6", ">0.6"])
    agg = t.groupby("proxy_bin", observed=True).agg(n=("gain_vs_EN", "size"), median_gain_vs_EN=("gain_vs_EN", "median"),
                                                    frac_better_than_EN=("gain_vs_EN", lambda x: (x > 0).mean()),
                                                    median_gain_vs_proxy=("gain_vs_proxy", "median"))
    agg["variant"] = v
    g_rows.append(agg.reset_index())
    per_prot = t.groupby(level="protein").agg(n_cohorts=("gain_vs_EN", "size"), mean_gain_vs_EN=("gain_vs_EN", "mean"),
                                              frac_cohorts_better=("gain_vs_EN", lambda x: (x > 0).mean()),
                                              mean_proxy_r=("proxy_native", "mean"))
    per_prot.sort_values("mean_gain_vs_EN", ascending=False).to_csv(os.path.join(args.out, f"protein_gains_{v}.csv"))
if g_rows:
    pd.concat(g_rows).to_csv(os.path.join(args.out, "protein_gains_by_proxy_bin.csv"), index=False)


# ---------- test 2: few-shot ----------
LAMS = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)


def enet_fewshot_run(Ztr, Zev, Ytr, P0tr, P0ev, idx_list):
    """ElasticNet's minimal fine-tuning on the k samples of one run. Per protein: recalibration of the CCLE
    prediction onto the k samples' mean and SD (does not change Pearson), then a ridge update of its nonzero-coefficient genes toward
    the k samples' residuals, shrunk to the CCLE solution: delta = argmin |res - Z delta|^2 + lambda |delta|^2.
    One lambda per run, chosen by leave-one-out error pooled over proteins (z-scored residuals), from a grid whose
    largest values leave the CCLE model unchanged. Returns held-out predictions and the chosen lambda."""
    out = P0ev.astype(np.float64).copy()
    parts, err = [], np.zeros(len(LAMS))
    for j, idx in enumerate(idx_list):
        y = Ytr[:, j]
        ok = np.isfinite(y)
        if ok.sum() < 3 or np.std(P0tr[ok, j]) == 0:
            continue
        # recalibration onto the cohort's scale with a positive slope (SD ratio): leaves Pearson unchanged; a fitted
        # slope from 10-20 samples can come out negative and would flip the sign of the CCLE model's correlation
        c1 = np.std(y[ok]) / np.std(P0tr[ok, j])
        c = (np.mean(y[ok]) - c1 * np.mean(P0tr[ok, j]), c1)
        res = y[ok] - (c[0] + c[1] * P0tr[ok, j])
        sc = np.std(y[ok]) or 1.0
        Zt = Ztr[ok][:, idx]
        s, U = np.linalg.eigh(Zt @ Zt.T)
        s = np.clip(s, 0, None)
        Ur = U.T @ res
        for li, lam in enumerate(LAMS):
            f = s / (s + lam)
            loo = (res - U @ (f * Ur)) / np.clip(1 - (U ** 2) @ f, 1e-6, None)
            err[li] += np.mean((loo / sc) ** 2)
        parts.append((j, idx, c, Zt, s, U, Ur))
    lam = LAMS[int(np.argmin(err))]
    for j, idx, c, Zt, s, U, Ur in parts:
        delta = Zt.T @ (U @ (Ur / (s + lam)))
        out[:, j] = c[0] + c[1] * P0ev[:, j] + Zev[:, idx] @ delta
    return out, lam


fs_dirs = args.fewshot if args.fewshot is not None else sorted(glob.glob(os.path.join(HERE, "results", "external_fewshot_*")))
F_rows = []
for fd in fs_dirs:
    variant = fd.rstrip("/\\")[-1]
    for f in sorted(glob.glob(os.path.join(fd, "*_k*_d*.npz"))):
        z = np.load(f, allow_pickle=False)
        run = os.path.basename(f)[:-4]
        c, k, dr = run.rsplit("_", 2)
        k, dr = int(k[1:]), int(dr[1:])
        plat = PLAT[c]
        d = EXT[plat]
        ev = d["prot"].index.get_indexer(list(z["eval"]))
        tr = d["prot"].index.get_indexer(list(z["train"]))
        pf = list(z["proteins"])
        out = {"scTranslator_fewshot": (z["pred"].astype(np.float32), pf)}
        for (m, v) in [("scTranslator", variant), ("ElasticNet", variant), ("proxy", "native")]:
            if (m, v, plat) in PRED:
                P, cols = PRED[(m, v, plat)]
                out[f"{m}_k0" if m != "proxy" else "proxy"] = (P[ev], cols)
        # ElasticNet minimal fine-tuning on the same k samples
        Xf, _ = xc.model_inputs(d["rna"], d["cohort"], genes_all, med, variant)
        Xz = en.zscore(Xf)
        Ztr, Zev = Xz[tr].astype(np.float64), Xz[ev].astype(np.float64)     # once per run, not per protein
        P0, cols = PRED[("ElasticNet", variant, plat)]
        Ytr = d["prot"][cols].to_numpy(float)[tr]
        Pfs, lam = enet_fewshot_run(Ztr, Zev, Ytr, P0[tr], P0[ev], [en.idx[en.proteins.index(p)] for p in cols])
        out["ElasticNet_fewshot"] = (Pfs, cols)
        common = sorted(set.intersection(*[set(cl) for _, cl in out.values()]))
        Y = d["prot"].iloc[ev][common].to_numpy(float)
        rec = dict(variant=variant, platform=plat, cohort=c, k=k, draw=dr, n_eval=len(ev), n_proteins=len(common),
                   enet_lambda=lam)
        for name, (P, cl) in out.items():
            r, _ = xc.pearson_cols(P[:, [cl.index(p) for p in common]], Y)
            rec[name] = np.nanmedian(r)
        F_rows.append(rec)
if F_rows:
    F = pd.DataFrame(F_rows)
    F.to_csv(os.path.join(args.out, "fewshot_per_run.csv"), index=False)
    cols_m = [c for c in F.columns if c not in ("variant", "platform", "cohort", "k", "draw", "n_eval", "n_proteins")]
    per_c = F.groupby(["variant", "k", "platform", "cohort"])[cols_m].mean().reset_index()
    per_c.to_csv(os.path.join(args.out, "fewshot_per_cohort.csv"), index=False)
    per_c.groupby(["variant", "k", "platform"])[cols_m].median().to_csv(os.path.join(args.out, "fewshot_summary.csv"))

print(summary.pivot_table(index=["universe", "model", "variant"], columns="platform", values="median_of_cohort_medians").round(3))
print("outputs in", args.out)
