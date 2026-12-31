import warnings

"""Resumable cross-fitting. Workers persist predictions, never use outer outcomes for selection."""
from .design import *
from .learn import fit
import time, platform, importlib.metadata as im
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata


def versions():
    out = {"python": platform.python_version()}
    for mod in [
        "numpy",
        "scipy",
        "scikit-learn",
        "xgboost",
        "xgboost-cpu",
        "torch",
        "pandas",
        "joblib",
    ]:
        try:
            out[mod] = im.version(mod)
        except im.PackageNotFoundError:
            pass
    return out


def digest():
    return hashlib.sha256(
        "".join(
            sha(f)
            for f in sorted((ROOT / "prna_shared").glob("*.py"))
            if f.stem in ("learn", "design", "run", "io", "neural")
        ).encode()
    ).hexdigest()


def loadrun(d, out):
    plan = read(out / "plan.json")
    check(
        all((d / k).exists() and sha(d / k) == v for k, v in plan["hashes"].items()),
        "Changed inputs. Make a new plan.",
    )
    check(plan["code"] == digest(), "Code differs from the frozen plan")
    return plan, arrays(d), sha(out / "plan.json")


def summarize(y, p, minimum, secondary=True):
    valid = np.isfinite(y)
    n = valid.sum(0)

    def center(v):
        a = np.where(valid, v, 0.0).astype(float)
        return np.where(valid, a - a.sum(0) / np.maximum(n, 1), 0)

    def corr(v, w):
        v, w = center(v), center(w)
        den = np.linalg.norm(v, axis=0) * np.linalg.norm(w, axis=0)
        return np.clip(
            np.divide(
                (v * w).sum(0), den, out=np.full(len(n), np.nan), where=den > 1e-12
            ),
            -1,
            1,
        )

    variable = (
        (np.ptp(np.where(valid, y, np.nan), axis=0) > 0)
        if valid.all()
        else (
            np.max(np.where(valid, y, -np.inf), 0)
            > np.min(np.where(valid, y, np.inf), 0)
        )
    )
    eligible = (n >= minimum) & variable
    available = np.all(~valid | np.isfinite(p), axis=0)
    constant = available & (
        np.max(np.where(valid, p, -np.inf), 0) == np.min(np.where(valid, p, np.inf), 0)
    )
    ok = eligible & available & ~constant
    r = np.where(ok, corr(y, p), np.nan)
    ret = dict(n=n, eligible=eligible, available=available, constant=constant, r=r)
    if secondary:
        rank = lambda a: rankdata(np.where(valid, a, np.nan), axis=0, nan_policy="omit")
        ret["rho"] = np.where(ok, corr(rank(y), rank(p)), np.nan)
    return ret


def groups(m, idx, y, p):
    sub = m.loc[idx].reset_index(drop=True)
    for (cohort, status), i in sub.groupby(["cohort", "status"]).groups.items():
        ids = sub.loc[i, "patient_id"].to_numpy()

        def collapse(a):
            return (
                pd.DataFrame(a[i]).groupby(ids, sort=False).mean().to_numpy(dtype=float)
            )

        yield cohort, status, collapse(y), collapse(p)


def choose(stats, order, threshold):
    check(len(order) > 0, "No cascade models")
    ok = np.stack([stats[k] >= threshold for k in order])
    return np.where(ok.any(0), np.array(order)[ok.argmax(0)], "abstain")


def cross(d, data, s, t, cfg):
    pred, miss = fit(d, data, s, t, cfg)
    r = []
    m, x, y, genes, proteins = data
    if cfg["cascade"] and t["model"] in cfg["order"] and t["aggregation"] == "balanced":
        for fold in inner(m, s, cfg):
            v, _ = fit(d, data, fold, t, cfg)
            iy = y[fold["test"], t["start"] : t["end"]]
            for _, __, a, b in groups(m, fold["test"], iy, v):
                r.append(summarize(a, b, cfg["inner_min_n"], False)["r"])
        r = np.asarray(r)
        count = np.isfinite(r).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = np.nanmedian(r, axis=0)
        cv[count < cfg["min_inner"]] = np.nan
    else:
        cv = np.full(pred.shape[1], np.nan)
        count = np.zeros(pred.shape[1], int)
    return pred, miss, cv, count


def result(out, i):
    return out / "parts" / f"{i:07d}.npz"


def valid_part(out, i, key):
    f = result(out, i)
    rec = f.with_suffix(".json")
    return (
        f.exists()
        and rec.exists()
        and read(rec)["plan"] == key
        and read(rec)["digest"] == sha(f)
    )


def work(d, out, ids=None):
    p, data, key = loadrun(d, out)
    cfg = p["config"]
    (out / "parts").mkdir(exist_ok=True)
    env = versions()
    with threadpool_limits(limits=cfg.get("threads", 1)):
        for i in (ids if ids is not None else range(len(p["tasks"]))):
            check(i >= 0, "Negative task")
            if valid_part(out, i, key):
                continue
            t = p["tasks"][i]
            s = p["splits"][t["split"]]
            st = time.monotonic()
            pred, miss, cv, count = cross(d, data, s, t, cfg)
            f = result(out, i)
            tmp = f.with_suffix(f".{os.getpid()}.npz")
            np.savez_compressed(tmp, pred=pred, missing=miss, inner=cv, count=count)
            tmp.replace(f)
            dt = time.monotonic() - st
            save(
                f.with_suffix(".json"),
                dict(plan=key, digest=sha(f), seconds=dt, env=env),
            )
            print(i, s["experiment"], s["fold"], t["model"], round(dt, 2), flush=True)


def score(d, out):
    plan, data, key = loadrun(d, out)
    m, x, y, g, p = data
    cfg = plan["config"]
    tasks = plan["tasks"]
    missing = [i for i in range(len(tasks)) if not valid_part(out, i, key)]
    check(
        not missing,
        f"{len(missing)} incomplete or stale tasks. First indices {missing[:15]}",
    )
    env = {}
    timing = []
    for i, t in enumerate(tasks):
        rec = read(result(out, i).with_suffix(".json"))
        env.setdefault(t["device"], set()).add(json.dumps(rec["env"], sort_keys=True))
        timing.append(dict(id=i, seconds=rec["seconds"], **t))
    check(
        all(len(z) == 1 for z in env.values()),
        "Mixed environments within a device class",
    )
    pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)
    target = p[: plan.get("width", cfg.get("limit") or len(p))]
    allrows = []
    df = pd.DataFrame(tasks)
    folds = []
    decisions = []
    samples = []
    match = []
    dest = out / "protein_scores.csv.gz"
    tmp = out / "scores_tmp.csv.gz"
    if tmp.exists():
        tmp.unlink()
    for (num, norm, agg), sub in df.groupby(["split", "norm", "aggregation"]):
        s = plan["splits"][int(num)]
        ix = s["test"]
        tr = s["train"]
        truth = y[ix, : len(target)]
        info = {k: v for k, v in s.items() if k not in ("train", "test")}
        info.update(norm=norm, aggregation=agg, n_train=len(tr), n_test=len(ix))
        preds = {}
        cv = {}
        counts = {}
        rates = {}
        for name, z in sub.groupby("model"):
            pieces = []
            gains = []
            support = []
            for i in z.sort_values("start").index:
                with np.load(result(out, i)) as a:
                    pieces.append(a["pred"])
                    gains.append(a["inner"])
                    support.append(a["count"])
                    rates[name] = a["missing"]
            preds[name] = np.concatenate(pieces, 1)
            cv[name] = np.concatenate(gains)
            counts[name] = np.concatenate(support)
            check(preds[name].shape == truth.shape, "Output shape")
        order = [k for k in cfg["order"] if k in preds]
        if cfg["cascade"] and agg == "balanced" and len(order) >= 2:
            check(len(order) == len(cfg["order"]), "Missing cascade candidate")
            labels = choose(cv, order, cfg["threshold"])
            v = np.full(truth.shape, np.nan)
            for k in order:
                v[:, labels == k] = preds[k][:, labels == k]
            decisions.append(
                pd.DataFrame(
                    dict(
                        **info,
                        protein=target,
                        assigned=labels,
                        **{"inner_" + k: cv[k] for k in order},
                        **{"support_" + k: counts[k] for k in order},
                    )
                )
            )
            preds["cascade"] = v
            rates["cascade"] = rates[order[0]]
        pieces = []
        for name, a in preds.items():
            for c, status, obs, estimated in groups(m, ix, truth, a):
                metrics = summarize(obs, estimated, cfg["min_n"])
                frame = pd.DataFrame(
                    dict(
                        **info,
                        model=name,
                        cohort=c,
                        status=status,
                        protein=target,
                        **metrics,
                    )
                )
                frame["resolved"] = frame.eligible & (frame.r >= cfg["threshold"])
                pieces.append(frame)
                sel = frame.eligible
                den = int(sel.sum())
                z = frame[sel]
                allrows.append(
                    dict(
                        **info,
                        model=name,
                        cohort=c,
                        status=status,
                        donors=len(obs),
                        eligible=den,
                        defined=z.r.count(),
                        constant=int(z.constant.sum()),
                        missing_rna=float(
                            rates[name][m.loc[ix, "cohort"].eq(c).to_numpy()].mean()
                        ),
                        mean_pcc=z.r.mean(),
                        median_pcc=z.r.median(),
                        median_rho=z.rho.median(),
                        coverage=z.r.count() / den if den else np.nan,
                        sufficiency=z.resolved.mean(),
                        at03=(z.r >= 0.3).mean(),
                        at07=(z.r >= 0.7).mean(),
                    )
                )
                if name == "cascade":
                    for lab in order + ["abstain"]:
                        j = sel & (labels == lab)
                        folds.append(
                            dict(
                                **info,
                                cohort=c,
                                status=status,
                                assigned=lab,
                                total=int(j.sum()),
                                passed=int(frame.loc[j, "resolved"].sum()),
                            )
                        )
        z = pd.concat(pieces, ignore_index=True)
        z.to_csv(
            tmp, index=False, mode="a", header=not tmp.exists(), compression="gzip"
        )
        for (cohort, status), a in z.groupby(["cohort", "status"]):
            a = a[a.model != "cascade"]
            wide = a.pivot(index="protein", columns="model", values="r")
            common = wide.dropna()
            for k in wide:
                match.append(
                    dict(
                        **info,
                        cohort=cohort,
                        status=status,
                        model=k,
                        n_common=len(common),
                        matched_mean=common[k].mean(),
                        matched_median=common[k].median(),
                        paired_delta_vs_en=(
                            (common[k] - common.en).median()
                            if "en" in common
                            else np.nan
                        ),
                    )
                )
    tmp.replace(dest)
    summary = pd.DataFrame(allrows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(match).to_csv(out / "matched.csv", index=False)
    if decisions:
        pd.concat(decisions).to_csv(out / "assignments.csv.gz", index=False)
        pd.DataFrame(folds).to_csv(out / "cascade.csv", index=False)
    print("Complete", len(summary), "rows. Synthetic:", plan["synthetic"])
    return summary
