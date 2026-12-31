"""Fit on source rows only. Fixed hyperparameters are deliberate. No test-label argument."""

from .io import *
import warnings
from scipy.stats import rankdata
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    ElasticNet,
    Lasso,
    HuberRegressor,
)
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor


def transform(x, unit, norm):
    x = np.array(x, np.float32, copy=True)
    if norm not in ("raw", "legacy_rank", "legacy_bin"):
        i = np.array(unit) == "linear"
        check(not i.any() or not (x[i] < 0).any(), "Negative value on linear scale")
        x[i] = np.log2(1 + x[i])
    if norm == "rank" or norm.startswith("q"):
        r = (
            rankdata(x, axis=1, method="average", nan_policy="omit") - 0.5
        ) / np.maximum(1, np.isfinite(x).sum(1, keepdims=True))
        if norm != "rank":
            bins = int(norm[1:])
            check(bins in (10, 20, 50), "Invalid bin count")
            r = np.floor(bins * r) / (bins - 1)
        x = r.astype("float32")
    elif norm.startswith("legacy"):
        for row in x:
            keep = np.isfinite(row)
            if norm == "legacy_rank":
                row[keep] = row[keep].argsort(kind="stable").argsort(
                    kind="stable"
                ) / max(1, keep.sum() - 1)
            elif norm == "legacy_bin":
                keep &= row != 0
                if keep.any():
                    row[keep] = (
                        50
                        - np.searchsorted(
                            np.quantile(row[keep], np.linspace(0, 1, 50)), row[keep]
                        )
                    ) / 50
            else:
                raise ValueError(norm)
    else:
        check(
            norm in ("raw", "z", "robust", "unit"), "Unsupported normalization " + norm
        )
    return x


def normalize(x, m, tr, te, norm, min_fraction):
    # Input reference panel never depends on test expression values or test coverage.
    u = x[tr]
    present = np.isfinite(u).mean(0)
    keep = (present >= min_fraction) & (present > 0)
    check(keep.any(), "No eligible genes")
    a = transform(u[:, keep], m.loc[tr, "unit"], norm)
    b = transform(x[te][:, keep], m.loc[te, "unit"], norm)
    med = np.nanmedian(a, axis=0)
    missing = np.isnan(b).mean(1)
    for z in [a, b]:
        ix = np.where(np.isnan(z))
        z[ix] = med[ix[1]]
    if norm in ("z", "robust"):
        center = a.mean(0) if norm == "z" else med
        scale = (
            a.std(0)
            if norm == "z"
            else np.diff(np.percentile(a, [25, 75], axis=0), axis=0)[0]
        )
        for z in (a, b):
            z -= center
            z /= np.where(scale > 1e-7, scale, 1)
    check(np.isfinite(a).all() and np.isfinite(b).all(), "Invalid transform")
    return a, b, keep, missing


def targets(y, meta, min_train):
    z = np.full_like(y, np.nan, dtype=float)
    weights = np.zeros_like(z)
    for _, idx in meta.reset_index(drop=True).groupby("cohort").groups.items():
        mat = pd.DataFrame(y[idx])
        sd = mat.std(ddof=0)
        counts = mat.count()
        mask = (sd > 1e-8) & (counts >= min_train)
        z[idx] = ((mat - mat.mean()) / sd.where(mask)).values
        patients = meta.iloc[idx].patient_id.to_numpy()
        by = mat.notna().groupby(patients).transform("sum").to_numpy()
        weights[idx] = np.isfinite(z[idx]) / np.maximum(1, by)
        weights[idx] /= np.maximum(weights[idx].sum(0), 1e-9)
    return z, weights


def partner_db(d, model):
    if model not in ["corum", "string200", "string800", "random800"]:
        return None
    check(
        (d / "edges.csv").exists(),
        "Missing edges.csv. Fetch and prepare partners first.",
    )
    z = pd.read_csv(d / "edges.csv")
    z = (
        z[z.db == "CORUM"]
        if model == "corum"
        else z[(z.db == "STRING") & (z.score >= int(model[-3:]))]
    )
    check(len(z) > 0, "Empty network for " + model)
    return z.groupby("target").partner.agg(set).to_dict()


def one(a, y, b, w, name, model, genes, network, coh, cfg):
    loc = {s: i for i, s in enumerate(genes)}
    j = loc.get(name)
    seed = cfg["seed"]
    w = w / w.mean()
    n = cfg["k"]
    if model in ["proxy", "linear"] and j is None:
        return None
    if model == "proxy":
        return b[:, j]
    if model == "linear":
        return LinearRegression().fit(a[:, [j]], y, sample_weight=w).predict(b[:, [j]])
    if network is not None:
        neighbors = sorted((network.get(name, set()) & loc.keys()) - {name})
        if model == "random800":
            candidates = set(loc) - set(neighbors) - {name}
            sampled = []
            if len(candidates) < len(neighbors):
                return None
            rng = np.random.default_rng(seed)
            mu = a.mean(0)
            deg = np.log1p([len(network.get(k, set())) for k in genes])
            for v in neighbors:
                opts = np.array([loc[z] for z in sorted(candidates)])
                i = loc[v]
                delta = abs(deg[opts] - deg[i]) + abs(mu[opts] - mu[i]) / (
                    mu.std() + 1e-5
                )
                s = genes[rng.choice(opts[np.argsort(delta)[:10]])]
                sampled.append(s)
                candidates.remove(s)
            neighbors = sampled
        sel = [loc[v] for v in neighbors] + ([] if j is None else [j])
        if not sel:
            return None
    else:
        # absolute cosine similarity for Xu, weighted centered correlation otherwise
        xu = model in ("xu", "xu_proxy")
        v = y if xu else y - np.average(y, weights=w)
        num = np.abs(a.T @ (w * v))
        den = np.einsum("ij,i,ij->j", a, w, a, optimize=False)
        if not xu:
            den -= np.square(a.T @ w) / w.sum()
        score = np.divide(
            num,
            np.sqrt(np.maximum(den, 1e-12)),
            out=np.zeros_like(num),
            where=den > 1e-10,
        )
        sel = np.argsort(-score, kind="stable")[
            : min(cfg.get("acs_k", 100) if xu else n, len(genes))
        ]
    q = a[:, sel]
    r = b[:, sel]
    en = ElasticNet(alpha=cfg.get("alpha", 0.05), l1_ratio=0.5, max_iter=5000)
    rf = lambda: RandomForestRegressor(
        n_estimators=cfg.get("trees", 100), max_depth=3, random_state=seed, n_jobs=1
    )
    if model in ["xu", "xu_proxy"]:
        predictions = []
        for learner in [
            LinearRegression(),
            Lasso(alpha=0.02, max_iter=5000),
            Ridge(),
            HuberRegressor(max_iter=500),
            SVR(),
            rf(),
        ]:
            predictions.append(learner.fit(q, y, sample_weight=w).predict(r))
        out = np.mean(predictions, 0)
        if model == "xu_proxy" and j is not None:
            out = (out + 3 * (b[:, j] - a[:, j].mean()) / max(1e-6, a[:, j].std())) / 4
        return out
    if model == "dream":
        comp = [rf().fit(q, y, sample_weight=w).predict(r)]
        parts = []
        for group in np.unique(coh):
            i = coh == group
            if i.sum() >= cfg["min_train"]:
                parts.append(rf().fit(q[i], y[i], sample_weight=w[i]).predict(r))
        if parts:
            comp.append(np.mean(parts, 0))
        if j is not None:
            comp.append(
                LinearRegression().fit(a[:, [j]], y, sample_weight=w).predict(b[:, [j]])
            )
        return np.mean(comp, 0)
    if model == "xgb":
        from xgboost import XGBRegressor

        est = XGBRegressor(
            n_estimators=cfg.get("trees", 100),
            max_depth=3,
            learning_rate=0.05,
            random_state=seed,
            n_jobs=cfg.get("threads", 1),
            tree_method="hist",
        )
    else:
        est = (
            en
            if network is not None
            else {"en": en, "ridge": Ridge(alpha=10), "rf": rf()}.get(model)
        )
    check(est is not None, "Unknown model " + model)
    return est.fit(q, y, sample_weight=w).predict(r)


def fit(d, data, s, t, cfg):
    m, x, y, g, p = data
    if t["aggregation"] == "ensemble":
        out = []
        for _, u in m.loc[s["train"]].groupby("cohort"):
            if len(u) >= cfg["min_train"]:
                out.append(
                    fit(
                        d,
                        data,
                        {**s, "train": list(u.index)},
                        {**t, "aggregation": "balanced"},
                        cfg,
                    )
                )
        check(out, "No source ensemble")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean([z[0] for z in out], axis=0), np.mean(
                [z[1] for z in out], axis=0
            )
    tr = s["train"]
    te = s["test"]
    cols = slice(t["start"], t["end"])
    model = t["model"]
    a, b, keep, miss = normalize(x, m, tr, te, t["norm"], cfg["min_fraction"])
    genes = g[keep]
    target = p[cols]
    meta = m.loc[tr]
    z, w = targets(y[tr, cols], meta, cfg["min_train"])
    if t["aggregation"] == "pooled":
        w = np.isfinite(z).astype(float)
    check(t["aggregation"] in ("pooled", "balanced"), "aggregation")
    if t["device"] == "gpu":
        from .neural import neural

        return neural(a, b, z, w, model, genes, target, cfg, d), miss
    network = partner_db(d, model)
    out = np.full((len(b), len(target)), np.nan, np.float32)
    for j, name in enumerate(target):
        ok = np.isfinite(z[:, j])
        if ok.sum() < cfg["min_train"]:
            continue
        pred = one(
            a[ok],
            z[ok, j],
            b,
            w[ok, j],
            name,
            model,
            genes,
            network,
            meta.cohort.values[ok],
            cfg,
        )
        if pred is not None:
            check(np.isfinite(pred).all(), f"Nonfinite output from {model} {name}")
            out[:, j] = pred
    return out, miss
