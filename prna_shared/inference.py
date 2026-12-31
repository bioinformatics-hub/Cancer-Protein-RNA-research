"""Descriptive donor bootstrap, accounting for the paired models within each cohort."""

from .run import *


def contrasts(d, out, n=500):
    plan, data, key = loadrun(d, out)
    m, x, y, g, p = data
    cfg = plan["config"]
    t = pd.DataFrame(plan["tasks"])
    s = pd.DataFrame(plan["splits"])
    check(n >= 20, "Use at least 20 draws")
    if not (s.experiment == "loco").any():
        return
    t = t[t.model.eq("en") & t.aggregation.eq("balanced")]
    rng = np.random.default_rng(cfg["seed"])
    records = []
    dist = {}
    for k, h in s[s.experiment == "loco"].groupby("fold"):
        preds = {}
        ids = None
        for i, q in h.iterrows():
            if ids is None:
                ids = q.test
            check(q.test == ids, "Tests differ")
            for norm, f in t[t.split == i].groupby("norm"):
                v = np.concatenate(
                    [
                        np.load(result(out, j))["pred"]
                        for j in f.sort_values("start").index
                    ],
                    1,
                )
                preds[(q.arm, norm)] = v
        if not preds:
            continue
        truth = y[ids, : len(v.T)]
        grouped = {
            k1: {(a, b): (c, e) for a, b, c, e in groups(m, ids, truth, z)}
            for k1, z in preds.items()
        }
        for (cohort, status), (truth0, _) in next(iter(grouped.values())).items():
            eligibility = summarize(truth0, truth0, cfg["min_n"], False)["eligible"]
            if not eligibility.any():
                continue

            def estimate(ix):
                rates = {}
                for pair, values in grouped.items():
                    a, b = values[(cohort, status)]
                    pcc = summarize(a[ix], b[ix], 2, False)["r"]
                    rates[pair] = 100 * np.mean(pcc[eligibility] >= cfg["threshold"])
                changes = {}
                for norm in cfg["norms"]:
                    for a, b in [("clinical", "CCLE"), ("mixed", "clinical")]:
                        if (a, norm) in rates and (b, norm) in rates:
                            changes[a + "-" + b + "_" + norm] = (
                                rates[a, norm] - rates[b, norm]
                            )
                for norm in ("rank", "q50"):
                    if (
                        "mixed-clinical_" + norm in changes
                        and "mixed-clinical_z" in changes
                    ):
                        changes["interaction_" + norm] = (
                            changes["mixed-clinical_" + norm]
                            - changes["mixed-clinical_z"]
                        )
                return changes

            point = estimate(np.arange(len(truth0)))
            draws = pd.DataFrame(
                [
                    estimate(rng.integers(len(truth0), size=len(truth0)))
                    for j in range(n)
                ]
            )
            for label, value in point.items():
                records.append(
                    dict(
                        cohort=cohort,
                        status=status,
                        contrast=label,
                        pp=value,
                        lo=draws[label].quantile(0.025),
                        hi=draws[label].quantile(0.975),
                        n_patients=len(truth0),
                    )
                )
                dist.setdefault((status, label), []).append(
                    (value, draws[label].to_numpy())
                )
    for (status, label), v in dist.items():
        samples = np.mean([e[1] for e in v], axis=0)
        records.append(
            dict(
                cohort="macro",
                status=status,
                contrast=label,
                pp=np.mean([e[0] for e in v]),
                lo=np.quantile(samples, 0.025),
                hi=np.quantile(samples, 0.975),
                n_patients=np.nan,
            )
        )
    if records:
        pd.DataFrame(records).to_csv(out / "contrasts.csv", index=False)


def export(out):
    dst = out / "source_data.xlsx"
    plan = read(out / "plan.json")
    with pd.ExcelWriter(dst, engine="openpyxl") as w:
        pd.DataFrame(
            [
                dict(
                    plan_sha256=sha(out / "plan.json"),
                    synthetic=plan["synthetic"],
                    target_limit=plan["config"]["limit"] or "all",
                    threshold=plan["config"]["threshold"],
                )
            ]
        ).to_excel(w, sheet_name="Protocol", index=False)
        for f in ["splits", "summary", "matched", "cascade", "contrasts", "timing"]:
            if (out / (f + ".csv")).exists():
                pd.read_csv(out / (f + ".csv")).to_excel(w, sheet_name=f, index=False)
    print(dst)
