"""Split specification. Cohort and tissue exclusion are different estimands."""

from .io import *
from sklearn.model_selection import GroupKFold, KFold


def split(m, train, test, name, arm, fold, strict=True):
    a = m.loc[train]
    b = m.loc[test]
    check(len(b) > 0, "Empty test " + name)
    # Never give priority to retaining source rows over keeping a test patient isolated.
    removed = a.patient_id.isin(b.patient_id)
    if strict and removed.any():
        raise ValueError(
            f"Patient crossing in published or internal split {name}. Use grouped splits."
        )
    a = a.loc[~removed]
    check(len(a) >= 3 and not set(a.index) & set(b.index), "Empty or overlapping split")
    return dict(
        experiment=name,
        arm=arm,
        fold=str(fold),
        train=list(map(int, a.index)),
        test=list(map(int, b.index)),
        purged=int(removed.sum()),
    )


def outer(m, cfg):
    exp = cfg["experiments"]
    rng = np.random.default_rng(cfg["seed"])
    ccle = m.index[m.cohort == "CCLE"]
    clin = m[m.role == "clinical"]
    tmt = clin[clin.platform == "TMT"]
    if "ccle" in exp:
        p = ccle[np.random.RandomState(42).permutation(len(ccle))]
        n = int(np.ceil(len(p) * 0.2))
        check(n >= 3, "CCLE missing")
        yield split(m, p[n:], p[:n], "ccle", "CCLE", 0)
    if "fewshot" in exp:
        for key, b in clin.groupby("cohort"):
            for n in (10, 20):
                for rep in range(cfg["repeats"]):
                    unique = np.unique(b.patient_id)
                    if len(unique) < n + cfg["min_n"]:
                        continue
                    ids = rng.choice(unique, size=n, replace=False)
                    seen = b[b.patient_id.isin(ids)].drop_duplicates("patient_id").index
                    rest = b[~b.patient_id.isin(ids)].index
                    for name, idx in [("CCLE", ccle), ("adapted", ccle.append(seen))]:
                        yield split(
                            m, idx, rest, "fewshot", name, f"{key}-{n}-{rep}", False
                        ) | dict(size=n, rep=rep)
    if "transfer" in exp:
        for k, b in clin.groupby("cohort"):
            yield split(m, ccle, b.index, "transfer", "CCLE", k, False)
    for mode in ["loco", "tissue", "platform", "all", "curve"]:
        if mode not in exp:
            continue
        targets = (
            clin
            if mode == "all"
            else (clin[clin.platform != "TMT"] if mode == "platform" else tmt)
        )
        check(len(targets) > 0, "No tests for " + mode)
        for key, b in targets.groupby("tissue" if mode == "tissue" else "cohort"):
            base = clin if mode == "all" else tmt
            source = base[~base.cohort.isin(b.cohort)].index
            lines = ccle
            if mode == "tissue":
                check(
                    m.loc[ccle, "tissue"].str.len().gt(0).all(),
                    "CCLE tissue map required for tissue exclusion",
                )
                lines = ccle[m.loc[ccle, "tissue"] != key]
                check(
                    not m.loc[source.union(lines), "tissue"].eq(key).any(),
                    "Tissue crossing",
                )
            arms = {"CCLE": lines, "clinical": source, "mixed": source.append(lines)}
            for arm, idx in arms.items():
                if len(idx) == 0:
                    continue
                if mode == "curve":
                    for n in cfg["sizes"]:
                        for rep in range(cfg["repeats"]):
                            pool = m.loc[idx]
                            pool = pool[~pool.patient_id.isin(b.patient_id)]
                            pool = pool.iloc[
                                rng.permutation(len(pool))
                            ].drop_duplicates("patient_id")
                            if n > len(pool):
                                continue
                            # Balance the order of enrollment across studies.
                            pool = pool.assign(
                                step=pool.groupby("cohort").cumcount()
                            ).sort_values("step", kind="stable")
                            yield split(
                                m,
                                pool.index[:n],
                                b.index,
                                mode,
                                arm,
                                f"{key}-{n}-{rep}",
                            ) | dict(size=n, rep=rep)
                else:
                    yield split(m, idx, b.index, mode, arm, key, False)
    for name in ["xu", "xu_grouped"]:
        if name not in exp:
            continue
        for k, d in clin.groupby("cohort"):
            folds = (
                KFold(5, shuffle=True, random_state=1).split(d)
                if name == "xu"
                else GroupKFold(5).split(d, groups=d.patient_id)
            )
            for i, (a, b) in enumerate(folds):
                other = clin.index[clin.cohort != k]
                for arm, idx in [
                    ("within", d.index[a]),
                    ("CCLE", ccle),
                    ("other", other),
                    ("augmented", d.index[a].append(other)),
                    ("full", d.index[a].append(other).append(ccle)),
                ]:
                    if len(idx):
                        yield split(
                            m, idx, d.index[b], name, arm, f"{k}-{i}", arm == "within"
                        )
    if "confirm" in exp:
        check(
            cfg.get("frozen_protocol"),
            "Set frozen_protocol to a verified development plan digest",
        )
        check((m.role == "confirm").any(), "No confirmation cohorts registered")
        for key, b in m[m.role == "confirm"].groupby("cohort"):
            for arm, idx in [
                ("CCLE", ccle),
                ("clinical", tmt.index),
                ("mixed", tmt.index.append(ccle)),
                ("all", clin.index.append(ccle)),
            ]:
                if len(idx):
                    yield split(m, idx, b.index, "confirm", arm, key, False)
    if "published" in exp:
        check(
            "protocol" in m
            and (m.role == "reference_train").any()
            and (m.role == "reference_test").any(),
            "Need original split protocol rows",
        )
        for protocol, grp in m[
            m.role.isin(["reference_train", "reference_test"])
        ].groupby("protocol"):
            check(bool(protocol), "Missing protocol")
            a = grp[grp.role == "reference_train"].index
            b = grp[grp.role == "reference_test"].index
            yield split(m, a, b, "published", "original", protocol)
            if len(clin):
                yield split(
                    m,
                    a.append(clin.index).append(ccle),
                    b,
                    "published",
                    "augmented",
                    protocol,
                    False,
                )


def inner(m, s, cfg):
    a = m.loc[s["train"]]
    clinical = a[a.role == "clinical"]
    if clinical.cohort.nunique() >= 3:
        for k, g in clinical.groupby("cohort"):
            # For strict tissue tests, also exclude the inner test tissue from CCLE.
            omit = (
                (a.tissue == g.tissue.iloc[0])
                if s["experiment"] == "tissue"
                else (a.cohort == k)
            )
            yield split(m, a.index[~omit], g.index, "inner", s["arm"], k, False)
    else:
        for j, (u, v) in enumerate(
            GroupKFold(cfg["inner_folds"]).split(a, groups=a.patient_id)
        ):
            yield split(m, a.index[u], a.index[v], "inner", s["arm"], j)


def plan(d, out, cfg):
    m, x, y, g, p = arrays(d)
    check(
        set(cfg["experiments"])
        <= set(
            "ccle transfer fewshot loco tissue platform all curve xu xu_grouped published confirm".split()
        ),
        "Unknown experiment",
    )
    demo = read(d / "source.json")["kind"] == "demo"
    check(not out.exists(), "Use a new run directory")
    if set(cfg["experiments"]) == {"ccle"}:
        m = m[m.role == "cell"]
    elif "confirm" not in cfg["experiments"]:
        m = m[m.role != "confirm"]
    if "tissue" in cfg["experiments"]:
        check(
            m.tissue.str.strip().ne("").all()
            and m.tissue.eq(m.tissue.str.upper()).all(),
            "Tissue codes must be canonical uppercase, including CCLE",
        )
    check(
        not m.patient_id.str.strip()
        .isin(["", "?", "NA", "unknown", "None", "nan"])
        .any(),
        "Unresolved donor keys in samples.csv",
    )
    check(
        not m[["patient_id", "status", "unit"]]
        .isin(["", "unknown", "NA", "nan"])
        .any()
        .any(),
        "Resolve global donor IDs, units and status in samples.csv",
    )
    check(
        m.status.isin(["cell", "tumor", "normal", "healthy", "other"]).all(),
        "Invalid status",
    )
    check(m.reviewed.eq("yes").all(), "Review each pairing and mark reviewed=yes")
    check(
        m.unit.isin(["log", "linear", "centered"]).all(),
        "Expected log, linear or centered",
    )
    check(
        not len(table(d / "audit/duplicate_profiles.csv")),
        "Duplicate RNA fingerprints. Resolve at source and re-import.",
    )
    check(not m.groupby("cohort").unit.nunique().gt(1).any(), "Mixed units")
    if "confirm" in cfg["experiments"]:
        check(
            len(cfg["experiments"]) == 1 and not demo and not cfg.get("limit"),
            "Separate confirmation run only",
        )
        from .run import digest as digest_frozen

        origin = Path(cfg["development_plan"])
        check(sha(origin) == cfg["frozen_protocol"], "Development digest differs")
        old = read(origin)["config"]
        for k in (
            "models",
            "norms",
            "k",
            "seed",
            "threshold",
            "aggregation",
            "min_n",
            "cascade",
            "epochs",
            "min_train",
        ):
            check(old[k] == cfg[k], "Changed locked setting " + k)
        check(
            not old.get("limit") and read(origin)["code"] == digest_frozen(),
            "Development plan must be full and use the same code",
        )
        check(
            all(
                old.get(k) == cfg.get(k)
                for k in set(old) | set(cfg)
                if k
                not in [
                    "experiments",
                    "development_plan",
                    "frozen_protocol",
                    "block",
                    "threads",
                ]
            ),
            "Other locked parameter changed",
        )
        check(
            not set(m.loc[m.role == "confirm", "patient_id"])
            & set(m.loc[m.role != "confirm", "patient_id"]),
            "Confirmation patient in development set",
        )
        check(
            m.loc[m.role == "confirm", "pretraining"].eq("cleared").all(),
            "Review pretraining exposure and mark confirm rows cleared",
        )
    if cfg.get("include_status"):
        m = m[m.status.isin(cfg["include_status"]) | m.role.eq("cell")]
        check("xu" not in cfg["experiments"], "Published split requires original rows")
    runs = list(outer(m, cfg))
    check(runs, "No matching folds")
    tasks = []
    # Prespecified CCLE reference avoids letting the target panel change between source arms.
    width = len(p)
    if (m.cohort == "CCLE").any() and not demo and cfg.get("panel", "ccle") == "ccle":
        check(
            len(p) >= 5113 and np.isfinite(y[m.index[m.cohort == "CCLE"], :5113]).all(),
            "CCLE reference panel is not first",
        )
        width = 5113
    count = min(cfg.get("limit") or width, width)
    neural = {"mlp", "t2p", "deep", "sct", "sct0"}
    for i, s in enumerate(runs):
        s["id"] = i
        for norm in cfg["norms"]:
            for model in cfg["models"]:
                gpu = model in neural
                if model.startswith("sct") and norm != "raw":
                    continue
                parts = count if gpu else cfg["block"]
                policies = (
                    cfg["aggregation"]
                    if model not in ["sct0", "proxy"]
                    else ["balanced"]
                )
                for agg in policies:
                    for first in range(0, count, parts):
                        tasks.append(
                            dict(
                                split=i,
                                norm=norm,
                                model=model,
                                aggregation=agg,
                                start=first,
                                end=min(first + parts, count),
                                device="gpu" if gpu else "cpu",
                            )
                        )
    check(tasks, "Empty task grid")
    if set(cfg["models"]) & {"sct", "sct0"}:
        check((d / "sct/CHECKSUMS.json").exists(), "Run pn.py sct first")
    hashes = {f.name: sha(f) for f in d.iterdir() if f.is_file()}
    if set(cfg["models"]) & {"sct", "sct0"}:
        hashes["sct/CHECKSUMS.json"] = sha(d / "sct/CHECKSUMS.json")
    from .run import digest

    save(
        out / "plan.json",
        dict(
            code=digest(),
            width=count,
            config=cfg,
            splits=runs,
            tasks=tasks,
            hashes=hashes,
            synthetic=demo,
            version="1.0",
        ),
    )
    pd.DataFrame([dict(task=i, **t) for i, t in enumerate(tasks)]).to_csv(
        out / "tasks.csv", index=False
    )
    pd.DataFrame(
        [
            {
                **{k: v for k, v in s.items() if k not in ["train", "test"]},
                "n_train": len(s["train"]),
                "n_test": len(s["test"]),
            }
            for s in runs
        ]
    ).to_csv(out / "splits.csv", index=False)
    print(len(runs), "outer splits,", len(tasks), "tasks", sha(out / "plan.json"))
