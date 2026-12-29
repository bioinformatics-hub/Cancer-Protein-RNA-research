"""Revised CCLE / external analysis. Run from repository root. See RUNBOOK.md."""

from pathlib import Path
import sys, subprocess, json, argparse, importlib.util, platform
import numpy as np
import pandas as pd
import joblib, h5py
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SC = ROOT / "06. sctranslator"
sys.path[:0] = [str(SC / "src"), str(ROOT / "05. validation/notebooks")]
import extval_core as xc
import paper_validation as pv


def module(name, folder):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / folder / "src/functions.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E = module("enet_v2", "02. elasticNet/new_pipeline_8020")
X = module("xgb_v2", "03. xgb/new_pipeline_xgb")
GRIDS = {
    "EN": dict(alpha=[0.001, 0.01, 0.1, 1.0], l1_ratio=[0.1, 0.5, 0.9]),
    "XGB": dict(
        max_depth=[3, 4],
        min_child_weight=[1, 3],
        learning_rate=[0.05, 0.1],
        n_estimators=[600],
        subsample=[0.9],
        colsample_bytree=[0.6, 0.8],
        gamma=[0.0],
        reg_alpha=[0.1],
        reg_lambda=[1.0],
        max_bin=[256],
    ),
}
PRIMARY = ["EN", "XGB"]
SECOND = [
    f"{model}_{mode}"
    for model in PRIMARY
    for mode in ("none", "rank", "qbin50", "zscore")
]
FOUR = ["Linear", "EN", "XGB", "FT"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def getpath(name, *paths):
    if name in config:
        return (ROOT / config[name]).resolve()
    for p in paths:
        if p.exists():
            return p
    return paths[0]


def settings():
    global config, out, rna, prot, raw, matched, upstream, ckpt, zero, patients, old
    conf = ROOT / "prna.local.json"
    config = json.loads(conf.read_text(encoding="utf-8-sig")) if conf.exists() else {}
    a, b, c, d, e = [next(ROOT.glob(f"0{i}. *")) / "data" for i in range(1, 6)]
    out = getpath("out", ROOT / "revision_runs/v2")
    out.mkdir(exist_ok=True, parents=True)
    rna = getpath("rna", *(q / "transcriptomics_filtered.joblib" for q in (a, d, b, e)))
    prot = getpath("prot", *(q / "proteomics_matched.joblib" for q in (a, d, b, e)))
    raw = getpath("raw", e / "Collection_A", SC / "data/Collection_A")
    matched = getpath(
        "matched", d.parent / "complete_comparison_outputs/tables/pcc proteins.txt"
    )
    ckpt = getpath(
        "ckpt",
        b / "scTranslator_10K.pt",
        SC / "data/scTranslator_10K.pt",
        ROOT / "external/scTranslator/checkpoints/scTranslator_10K.pt",
    )
    up = ROOT / "external/scTranslator"
    upstream = getpath(
        "upstream",
        *[
            p
            for p in (up, up / "scTranslator", b / "scTranslator")
            if (p / "code/model/performer_enc_dec.py").exists()
        ],
        up,
    )
    zero = getpath("zero", *[(p / "sc_predictions_10K.npz") for p in (b, d)])
    patients = getpath("patients", out / "patients.csv")
    old = getpath("old", b / "res_enet_zbig", d / "res_enet_zbig")


def read_list(path, n=4100):
    ids = path.read_text(encoding="utf-8-sig").splitlines()
    ids = [x.strip() for x in ids if x.strip()]
    require(len(ids) == len(set(ids)) == n, f"Expected {n} distinct IDs in {path}")
    return ids


def freeze(path, record):
    if path.exists():
        require(
            json.loads(path.read_text()) == record,
            f"Changed inputs or settings in {path}. Choose a new out directory.",
        )
    else:
        pv.atomic_json_dump(record, path)


def setup():
    import sklearn, scipy

    x, y, tr, te, med = xc.load_ccle(rna, prot)
    require((x.shape[1], y.shape[1]) == (22614, 5113), "Verify CCLE dimensions")
    rec = dict(
        rna=xc.sha(rna),
        prot=xc.sha(prot),
        train=x.index[tr].astype(str).tolist(),
        test=x.index[te].astype(str).tolist(),
        protocol="v2.1",
    )
    freeze(out / "split.json", rec)
    versions = dict(
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        xgboost=X.xgb.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        joblib=joblib.__version__,
        h5py=h5py.__version__,
    )
    pv.atomic_json_dump(versions, out / f"environment_{args.action}.json")
    if args.action == "fit":
        freeze(out / "fit_env.json", versions)
    return x, y, tr, te, med


def handoff(y):
    ids = read_list(matched)
    require(set(ids) <= set(y.columns), "IDs outside CCLE")
    p = out / "send_to_Florian"
    p.mkdir(exist_ok=True)
    freeze(
        p / "source.json",
        dict(original_list_sha256=xc.sha(matched), scope="historical PCC intersection"),
    )
    (p / "pcc proteins.txt").write_text("\n".join(ids) + "\n", encoding="utf8")
    (p / "split.json").write_bytes((out / "split.json").read_bytes())
    print("Send", p, "via the project channel. SHA256", xc.sha(p / "pcc proteins.txt"))


def check():
    for k in (
        "rna",
        "prot",
        "old",
        "matched",
        "zero",
        "raw",
        "upstream",
        "ckpt",
        "patients",
        "out",
    ):
        v = globals()[k]
        print("OK" if v.exists() else "MISSING", k, v)
    if rna.exists() and prot.exists():
        x, y, *_ = setup()
        print("Exact gene matches", len(x.columns.intersection(y.columns)))
        if matched.exists():
            handoff(y)
    if raw.exists():
        for cs in xc.GROUPS.values():
            for c in cs:
                for kind in ["RNA", "protein"]:
                    try:
                        xc._find(raw, c, kind)
                    except (FileNotFoundError, ValueError) as err:
                        print(err)


def inspect_old(x, y, tr, te):
    rows = []
    sample_check = []
    ref = pv.fit_ccle_reference(x, y, x.index[te])
    for family, folder in [
        ("EN", old),
        (
            "XGB",
            getpath(
                "old_xgb",
                ROOT / "03. xgb/data/res_xgb_zbig",
                ROOT / "04. ccle_res_analysis/data/res_xgb_zbig",
            ),
        ),
    ]:
        files = sorted(folder.glob("*.h5"))
        for f in files[:1]:
            art = pv.load_h5_artifact(f)
            train_ids = art.get(
                "training_samples", art.get("training_samples_final_model", [])
            )
            nz = art["normalizer"]
            a = x.loc[:, nz["columns"]].to_numpy(np.float32)
            sample_check.append(
                dict(
                    family=family,
                    file=f.name,
                    n_fit=len(train_ids),
                    test_overlap=len(set(train_ids) & set(x.index[te])),
                    verified_dev=pv._verify_normalizer(art, ref),
                    max_mean_gap_dev=float(abs(nz["mean"] - a[tr].mean(0)).max()),
                    max_mean_gap_all=float(abs(nz["mean"] - a.mean(0)).max()),
                )
            )
        for f in files:
            a, b = pv.read_h5_split(f)
            with h5py.File(f) as h:
                rows.append(
                    dict(
                        family=family,
                        file=f.name,
                        protein=str(h.attrs["protein"]),
                        kind=str(h["model"].attrs.get("artifact_kind", "unknown")),
                        split_ok=a == list(x.index[tr]) and b == list(x.index[te]),
                        **dict(h["metrics"].attrs),
                    )
                )
    require(rows, "No legacy model files found")
    table = pd.DataFrame(rows)
    table["duplicate"] = table.duplicated(["family", "protein"], keep=False)
    table.to_csv(out / "legacy_inventory.csv", index=False)
    pd.DataFrame(sample_check).to_csv(out / "legacy_spot_check.csv", index=False)
    print(sample_check)
    print(
        table.groupby(["family", "kind"]).agg(
            {"protein": "nunique", "split_ok": "sum", "duplicate": "sum"}
        )
    )


def prepare(x, y):
    fp = out / "native.joblib"
    if fp.exists():
        raise FileExistsError(
            "Native cache exists. Use a new run directory to change inputs."
        )
    data = xc.load_external(None, raw)
    audit = []
    ids = []
    for plat, d in data.items():
        for c in pd.unique(d["cohort"]):
            mask = d["cohort"] == c
            r = d["rna"].loc[mask].dropna(axis=1, how="all")
            p = d["prot"].loc[mask].dropna(axis=1, how="all")
            a = len(x.columns.intersection(r.columns))
            b = len(y.columns.intersection(p.columns))
            require(a > 0 and b > 0, f"No features mapped in {c}")
            audit.append(
                dict(
                    platform=plat,
                    cohort=c,
                    samples=len(r),
                    genes=r.shape[1],
                    proteins=p.shape[1],
                    rna_overlap=a,
                    protein_overlap=b,
                    protein_na=p.isna().sum().sum(),
                    rna_min=r.min().min(),
                    rna_max=r.max().max(),
                    pretraining=xc.PRETRAIN_OVERLAP[c],
                )
            )
            ids.extend((c, s, n, "") for s, n in zip(d["sample_id"][mask], r.index))
    pd.DataFrame(audit).to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(
        ids, columns=["cohort", "sample_id", "analysis_id", "patient_id"]
    ).to_csv(out / "patients_template.csv", index=False)
    print(
        "Observed paired rows",
        len(ids),
        "in",
        len(audit),
        "cohorts. Review coverage.csv before reporting.",
    )
    require(len(audit) == 20, "Missing cohort")
    files = [
        Path(xc._find(raw, c, k))
        for cs in xc.GROUPS.values()
        for c in cs
        for k in ("RNA", "protein")
    ]
    files += list(raw.glob("brain*/rows_metadata.csv")) + list(
        raw.glob("brain__rows_metadata.csv")
    )
    pv.atomic_json_dump(
        {str(p.relative_to(raw)): xc.sha(p) for p in files}, out / "sources.json"
    )
    pv.atomic_joblib_dump(data, fp, compress=0)
    (out / "native.sha256").write_text(xc.sha(fp))


def native():
    f = out / "native.joblib"
    require(
        xc.sha(f) == (out / "native.sha256").read_text(), "Changed native data cache"
    )
    return joblib.load(f)


def hpath(label, i):
    return out / "models" / label / f"{i:05}.h5"


def old_params(p, x, tr, te):
    f = old / f"{p}_enet_8020_zscore_fast_k5000.h5"
    a, b = pv.read_h5_split(f)
    require(
        a == list(x.index[tr]) and b == list(x.index[te]), f"Old split mismatch {p}"
    )
    with h5py.File(f) as h:
        require(str(h.attrs["protein"]) == p, "Old protein mismatch")
        params = json.loads(bytes(h["model/params_json"][:]))
    return {k: [params[k]] for k in ("alpha", "l1_ratio")}


def fit_one(x, y, p, label, f, threads, grid=None, k=None):
    family, _, mode = label.partition("_")
    mode = mode or "zscore"
    k = k or (2000 if "_" in label else 5000)
    f.parent.mkdir(exist_ok=True, parents=True)
    temp = f.with_suffix(".partial")
    kw = dict(
        X=x,
        protein_name=p,
        param_grid=grid or GRIDS[family],
        normalization=mode,
        select_k=k,
    )
    if family == "EN":
        res = E.run_enet_8020_for_protein(Y=y, **kw)
        E.save_enet_8020_h5(res, str(temp), compression_level=1)
    else:
        res = X.train_test_pipeline_for_protein(y=y, xgb_threads=threads, **kw)
        X.save_minimal_8020_h5(res, str(temp), compression_level=1)
    with h5py.File(temp, "a") as h:
        h.attrs["protocol"] = "v2.1"
        h.attrs["label"] = label
    temp.replace(f)


def fit(x, y, tr, te):
    names = (
        PRIMARY
        if args.family == "primary"
        else SECOND
        if args.family == "secondary"
        else [args.family]
    )
    require(1 <= args.shard <= args.shards, "Use shard 1..shards")
    for label in names:
        freeze(
            out / f"{label}_recipe.json",
            dict(
                grid="existing_EN" if args.reuse_en and label == "EN" else "fast",
                threads=args.threads,
            ),
        )
        for i in range(args.shard - 1, len(y.columns), args.shards):
            if args.limit and i >= args.limit:
                break
            p = y.columns[i]
            f = hpath(label, i)
            if f.exists():
                with h5py.File(f) as h:
                    require(
                        h.attrs["protocol"] == "v2.1"
                        and h.attrs["protein"] == p
                        and h.attrs["label"] == label,
                        str(f),
                    )
                continue
            g = old_params(p, x, tr, te) if args.reuse_en and label == "EN" else None
            fit_one(x, y, p, label, f, args.threads, g)
            if (i - args.shard + 1) % (10 * args.shards) == 0:
                print(label, i + 1, p, flush=True)


def sc(action):
    base = [
        "--rna",
        rna,
        "--prot",
        prot,
        "--ckpt",
        ckpt,
        "--sctranslator_repo",
        upstream,
    ]
    dest = out / "ft"
    if action == "train":
        run = [
            "finetune_ccle.py",
            *base,
            "--target_stats",
            "train",
            "--epochs",
            "60",
            "--out",
            dest,
        ]
    else:
        native_path = out / "native.joblib"
        require(
            xc.sha(native_path) == (out / "native.sha256").read_text(),
            "Changed native data cache",
        )
        base += ["--state_dict", dest / "best_state_dict.pt", "--prepared", native_path]
        if action == "transfer":
            run = [
                "external_transfer.py",
                *base,
                "--out",
                out / "transfer",
                "--variants",
                args.variant,
            ]
        else:
            verify_patients(native())
            run = [
                "external_fewshot.py",
                *base,
                "--patients",
                patients,
                "--out",
                out / "few",
            ]
    subprocess.run([sys.executable, str(SC / run[0]), *map(str, run[1:])], check=True)


def verify_patients(data):
    mapping = xc.patient_map(patients)
    for d in data.values():
        for c in pd.unique(d["cohort"]):
            rows = np.flatnonzero(d["cohort"] == c)
            groups = xc.patient_ids(d, rows, mapping)
            for k in [10, 20]:
                xc.patient_split(groups, k, 0)
    return mapping


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    r, n = xc.pearson_cols(p, y)
    ok = np.isfinite(y) & np.isfinite(p)
    u = np.where(ok, y, 0.0)
    v = np.where(ok, p, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mse = ((u - v) ** 2).sum(0) / n
        cosine = (u * v).sum(0) / (
            np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0)
        )
    return pd.DataFrame(dict(pcc=r, mse=mse, cosine=cosine, n=n))


def proxy(x, y, tr, inputs):
    par = pv.fit_linear_proxy_parameters(
        dict(
            rna_train=x.iloc[tr],
            protein_train=y.iloc[tr],
            protein_columns=list(y.columns),
        )
    ).set_index("protein")
    raw = inputs.reindex(columns=y.columns).astype(float)
    return dict(
        Raw=raw,
        Zproxy=(raw - par.x_mean) / par.x_std,
        Linear=raw * par.slope + par.intercept,
    )


def cascade(wide, path, models, metric="pcc"):
    table = pd.DataFrame(index=wide.index)
    for t in [0.1, 0.2, 0.3] if metric == "mse" else [0.3, 0.5, 0.7]:
        table[str(t)] = np.select(
            [(wide[m] <= t if metric == "mse" else wide[m] >= t) for m in models],
            models,
            default="Unresolved",
        )
    table.to_csv(path.with_suffix(".csv"), index_label="protein")
    table.apply(lambda x: x.value_counts()).fillna(0).astype(int).to_csv(
        path.with_name(path.name + "_counts.csv")
    )


def report_ccle(x, y, tr, te, include_secondary=True):
    ids = read_list(matched) if matched.is_file() else []
    require(set(ids) <= set(y.columns), "Legacy proteins absent")
    truth = y.iloc[te]
    frames = {}
    with np.load(out / "ft/layout.npz") as layout:
        require(
            list(layout["lines"]) == list(x.index)
            and (layout["test"] == te).all()
            and list(layout["train"])
            == list(tr[np.random.default_rng(0).permutation(len(tr))[30:]]),
            "Layout split mismatch",
        )
        ft_cols = list(layout["proteins"])
        train = layout["train"]

    for name, p in proxy(x, y, tr, x.iloc[te]).items():
        frames[name] = metrics(truth, p).set_axis(y.columns)
    for label in PRIMARY + (SECOND if include_secondary else []):
        rows = []
        for i, p in enumerate(y.columns):
            f = hpath(label, i)
            with h5py.File(f) as h:
                require(
                    h.attrs["protein"] == p
                    and h.attrs["label"] == label
                    and h.attrs["protocol"] == "v2.1",
                    str(f),
                )
                m = h["metrics"].attrs
                rows.append(
                    [
                        m["test_pearson_corr"],
                        m["test_mse"],
                        m["test_cosine_similarity"],
                        len(te),
                    ]
                )
        frames[label] = pd.DataFrame(
            rows, index=y.columns, columns=["pcc", "mse", "cosine", "n"]
        )
    with np.load(zero, allow_pickle=False) as z:
        a = pd.DataFrame(
            z["predictions"],
            index=z["cell_names"].astype(str),
            columns=z["protein_names"].astype(str),
        )
        require(
            a.index.is_unique
            and a.columns.is_unique
            and set(truth.index) <= set(a.index),
            "zero-shot labels",
        )
        frames["Zero10K"] = metrics(
            truth, a.reindex(index=truth.index, columns=y.columns)
        ).set_axis(y.columns)
    with np.load(out / "ft/test_predictions.npz") as z:
        require(
            str(z["target_stats"]) == "train"
            and str(z["targets"]) == "zscore"
            and list(z["test_lines"]) == list(truth.index),
            "Invalid FT targets/split",
        )
        require(list(z["proteins"]) == ft_cols, "FT protein order mismatch")
        targets = y[ft_cols].to_numpy(np.float32)[train]
        np.testing.assert_allclose(z["mu"], targets.mean(0), atol=1e-5)
        np.testing.assert_allclose(z["sd"], targets.std(0) + 1e-6, atol=1e-5)
        p = pd.DataFrame(z["pred"] * z["sd"] + z["mu"], columns=z["proteins"])
        frames["FT"] = metrics(truth, p.reindex(columns=y.columns)).set_axis(y.columns)
    long = pd.concat(frames, names=["model", "protein"]).reset_index()
    wide = long.pivot(index="protein", columns="model", values="pcc")
    valid = wide.index[
        np.isfinite(wide).all(axis=1)
        & long.pivot(index="protein", columns="model", values="n")
        .eq(len(te))
        .all(axis=1)
    ]
    require(len(valid) > 0, "Empty PCC intersection")
    d = out / ("ccle" if include_secondary else "ccle_preview")
    d.mkdir(exist_ok=True)
    long.to_csv(d / "per_protein.csv", index=False)
    pd.DataFrame(
        {
            "protein": wide.index,
            "original": wide.index.isin(ids),
            "revised": wide.index.isin(valid),
        }
    ).to_csv(d / "membership.csv", index=False)
    for name, scope in [("original", ids), ("matched", valid), ("full", wide.index)]:
        if not len(scope):
            continue
        block = long.loc[long.protein.isin(scope)]
        s = block.groupby("model")[["pcc", "mse", "cosine"]].agg(
            ["count", "mean", "std", "median"]
        )
        s.columns = ["_".join(c) for c in s.columns]
        s.to_csv(d / f"{name}.csv")
        if name == "matched":
            print(s.to_string())
    for metric in ["pcc", "mse", "cosine"]:
        w = long.pivot(index="protein", columns="model", values=metric)
        cascade(w, d / f"{metric}_classical", FOUR[:3], metric)
        cascade(w, d / f"{metric}_extended", FOUR, metric)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(12, 6))
    for a, key in zip(ax, ["pcc", "mse", "cosine"]):
        names = [
            m for m in frames if key == "pcc" or m not in ("Raw", "Zproxy", "Zero10K")
        ]
        vals = [frames[m].loc[valid, key].dropna().values for m in names]
        a.boxplot(vals, vert=False, showfliers=False)
        a.set_yticks(range(1, len(names) + 1), names)
        a.set_title(key.upper())
    fig.tight_layout()
    fig.savefig(d / "Fig2.pdf")
    plt.close(fig)


def external_inputs(data, x, med, v):
    return pd.concat(
        [
            pd.DataFrame(
                xc.model_inputs(d["rna"], d["cohort"], x.columns, med, v)[0],
                index=d["rna"].index,
                columns=x.columns,
            )
            for d in data.values()
        ],
        verify_integrity=True,
    )


def predict_external(data, x, y, tr, te, med, v):
    xc.SKIPPED_ALIGNMENT.clear()
    inputs = external_inputs(data, x, med, v)
    pv.atomic_json_dump(sorted(xc.SKIPPED_ALIGNMENT), out / f"skipped_{v}.json")
    pred = proxy(x, y, tr, inputs)
    norm = E.fit_zscore_normalizer(x.iloc[tr])
    ref = dict(
        rna_train=x.iloc[tr],
        rna_columns=x.columns,
        rna_mean=norm["mean"],
        rna_std=norm["std"],
    )
    zs = E.apply_zscore(inputs, norm).to_numpy()
    idx = []
    for label in PRIMARY:
        arr = np.empty((len(inputs), y.shape[1]), np.float32)
        for i, p in enumerate(y.columns):
            f = hpath(label, i)
            require(
                pv.read_h5_split(f) == (list(x.index[tr]), list(x.index[te])),
                f"Split mismatch {f}",
            )
            art = pv.load_h5_artifact(f)
            require(
                art["protein"] == p
                and art["normalizer"]["columns"] == list(x.columns)
                and pv._verify_normalizer(art, ref, rtol=1e-5, atol=1e-6),
                f"Artifact mismatch {p}",
            )
            cols = x.columns.get_indexer(art["selected_features"])
            require(
                (cols >= 0).all() and len(cols) == min(x.shape[1], 5000),
                f"Feature mismatch {p}",
            )
            model = art["model"]
            if label == "EN":
                nz = np.flatnonzero(model.coef_)
                idx.append(cols[nz])
                arr[:, i] = zs[:, cols[nz]] @ model.coef_[nz] + model.intercept_
            else:
                model.set_params(n_jobs=args.threads)
                arr[:, i] = model.predict(zs[:, cols])
            if i % 100 == 0:
                print(label, i, p, flush=True)
        pred[label] = pd.DataFrame(arr, index=inputs.index, columns=y.columns)
    pieces = []
    state = xc.sha(out / "ft/best_state_dict.pt")
    prepared_hash = xc.sha(out / "native.joblib")
    for plat, d in data.items():
        with np.load(out / f"transfer/pred_{v}_{plat}.npz") as z:
            require(
                str(z["checkpoint"]) == state
                and str(z["prepared"]) == prepared_hash
                and str(z["variant"]) == v
                and list(z["samples"]) == list(d["prot"].index),
                "Transfer source mismatch",
            )
            pieces.append(
                pd.DataFrame(z["pred"], index=z["samples"], columns=z["proteins"])
            )
    s = pd.concat(pieces, verify_integrity=True)
    require(
        s.columns.is_unique and np.isfinite(s.values).all(), "Invalid FT predictions"
    )
    with np.load(out / "ft/layout.npz") as z:
        require(list(s.columns) == list(z["proteins"]), "FT feature order changed")
        pred["FT"] = (s * z["sd"] + z["mu"]).reindex(columns=y.columns)
    return pred, idx


def paired(y, pred):
    columns = y.columns
    for df in pred.values():
        require(df.index.equals(y.index), "Row order mismatch")
        columns = columns.intersection(df.columns, sort=False)
    obs = y[columns].to_numpy(dtype=float)
    values = {m: p[columns].to_numpy(dtype=float) for m, p in pred.items()}
    ok = np.isfinite(obs)
    for arr in values.values():
        ok &= np.isfinite(arr)
    vals = {
        m: metrics(np.where(ok, obs, np.nan), a).set_axis(columns)
        for m, a in values.items()
    }
    wide = pd.DataFrame({m: s.pcc for m, s in vals.items()})
    keep = np.isfinite(wide).all(axis=1)
    require(keep.any(), "No shared evaluable proteins")
    return wide.loc[keep], vals


def stats(df, baseline, others, tag):
    rows = []
    for m in others:
        diff = (df[baseline] - df[m]).dropna().to_numpy()
        require(len(diff) > 0, "No paired cohorts")
        delta = np.round(diff, 12)
        p = (
            1.0
            if not np.any(delta)
            else wilcoxon(delta, alternative="two-sided", zero_method="wilcox").pvalue
        )
        rows.append(
            dict(
                group=tag,
                model=baseline,
                comparator=m,
                n=len(delta),
                wins=(delta > 0).sum(),
                ties=(delta == 0).sum(),
                losses=(delta < 0).sum(),
                median_delta=np.median(diff),
                p=p,
            )
        )
    order = np.argsort([r["p"] for r in rows])
    mx = 0
    for j, i in enumerate(order):
        mx = max(mx, rows[i]["p"] * (len(rows) - j))
        rows[i]["holm"] = min(1.0, mx)
    return rows


def boot(values):
    a = np.asarray(values, float)
    rng = np.random.default_rng(42)
    return np.percentile(np.median(rng.choice(a, (10000, len(a))), 1), [2.5, 97.5])


def cohort_rows(data):
    for platform, d in data.items():
        for c in pd.unique(d["cohort"]):
            mask = d["cohort"] == c
            yield platform, c, d, d["prot"].loc[mask].dropna(axis=1, how="all")


def evaluate(data, pred, folder, transform):
    folder.mkdir(exist_ok=True, parents=True)
    scores = []
    long = []
    audit = []
    wides = []
    for plat, c, d, y in cohort_rows(data):
        if transform:
            y = np.arcsinh(y)
        block = {m: pred[m].loc[y.index] for m in FOUR}
        w, vals = paired(y, block)
        raw = metrics(y[w.index], pred["Raw"].loc[y.index, w.index])
        w["Raw"] = raw.pcc.values
        w["ProxyEnvelope"] = w[["Raw", "Linear"]].max(axis=1)
        w.index.name = "protein"
        wides.append(w.assign(cohort=c, platform=plat).reset_index())
        scores.append(
            dict(
                platform=plat,
                cohort=c,
                n=len(w),
                samples=len(y),
                overlap=xc.PRETRAIN_OVERLAP[c],
                **w.median().to_dict(),
            )
        )
        for m, t in vals.items():
            t = t.copy()
            t["included"] = t.index.isin(w.index)
            t["protein"] = t.index
            long.append(t.assign(cohort=c, platform=plat, model=m))
            audit.append(
                dict(
                    cohort=c,
                    model=m,
                    candidates=len(t),
                    pcc_finite=t.pcc.notna().sum(),
                    matched=len(w),
                )
            )
    full = pd.concat(wides, ignore_index=True)
    full.to_csv(folder / "common.csv.gz", index=False)
    pd.concat(long).to_csv(folder / "per_protein.csv.gz", index=False)
    pd.DataFrame(audit).to_csv(folder / "eligibility.csv", index=False)
    score = pd.DataFrame(scores)
    score["ProxyChosenByCohort"] = score[["Linear", "Raw"]].max(axis=1)
    score["winner_3_cohort"] = score[["ProxyChosenByCohort", "EN", "XGB"]].idxmax(
        axis=1
    )
    score["winner_3_fixed"] = score[FOUR[:3]].idxmax(axis=1)
    score["winner_3_envelope"] = score[["ProxyEnvelope", "EN", "XGB"]].idxmax(axis=1)
    score["winner"] = score[FOUR].apply(
        lambda s: "|".join(s.index[np.isclose(s, s.max(), rtol=0, atol=1e-12)]), axis=1
    )
    score.to_csv(folder / "cohorts.csv", index=False)
    score.winner.value_counts().rename("n").to_csv(folder / "wins.csv")
    rows = []
    tests = []
    for scope, col in [
        ("all", None),
        ("platform", "platform"),
        ("pretraining", "overlap"),
    ]:
        for key, g in score.groupby(col) if col else [("all", score)]:
            for m in FOUR + ["ProxyEnvelope"]:
                lo, hi = boot(g[m])
                rows.append(
                    dict(
                        scope=scope,
                        group=key,
                        model=m,
                        n=len(g),
                        median=g[m].median(),
                        low=lo,
                        high=hi,
                    )
                )
            tests += stats(g, "FT", FOUR[:3], key)
    pd.DataFrame(rows).to_csv(folder / "Table2.csv", index=False)
    pd.DataFrame(tests).to_csv(folder / "tests.csv", index=False)
    for plat, g in full.groupby("platform"):
        a = g.groupby("protein")[FOUR].median()
        cascade(a, folder / f"cascade_{plat}", FOUR)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7))
    for j, m in enumerate(FOUR):
        ax.scatter(score[m], np.arange(len(score)) + 0.12 * (j - 1.5), label=m, s=20)
    ax.set_yticks(range(len(score)), score.cohort)
    ax.set_xlabel("Median paired protein PCC")
    ax.axvline(0, color=".8")
    ax.legend(bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(folder / "Fig5.pdf")
    plt.close(fig)
    print(score[["cohort", "n", *FOUR, "winner"]].to_string(index=False))


def ridge_update(z, y, p0, features, tr, ev, groups):
    """Tune pooled shrinkage by leaving one training patient out, including recalibration."""
    grid = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5])
    errors = np.zeros(len(grid))
    parts = []
    for j, ix in enumerate(features):
        a = y[:, j]
        b = p0[:, j]
        ok = np.isfinite(a[tr]) & np.isfinite(b[tr])
        rr = tr[ok]
        gg = groups[ok]
        if len(rr) < 3 or not len(ix) or np.ptp(b[rr]) == 0 or np.ptp(a[rr]) == 0:
            continue
        small = z[np.ix_(rr, ix)].astype(float)
        K = small @ small.T

        def fit(rows):
            yy = a[rr[rows]]
            bb = b[rr[rows]]
            scale = yy.std()
            slope = scale / bb.std()
            intercept = yy.mean() - slope * bb.mean()
            w, u = np.linalg.eigh(K[np.ix_(rows, rows)])
            co = u @ (
                (u.T @ (yy - intercept - slope * bb))[:, None]
                / (np.maximum(w, 0)[:, None] + grid)
            )
            return intercept, slope, scale, co

        for g in np.unique(gg):
            use = np.flatnonzero(gg != g)
            test = np.flatnonzero(gg == g)
            if len(use) < 2 or np.ptp(b[rr[use]]) == 0 or np.ptp(a[rr[use]]) == 0:
                continue
            offset, slope, sd, coef = fit(use)
            delta = (a[rr[test]] - offset - slope * b[rr[test]])[:, None] - K[
                np.ix_(test, use)
            ] @ coef
            errors += np.mean((delta / sd) ** 2, axis=0)
        offset, slope, _, coef = fit(np.arange(len(rr)))
        parts.append((j, ix, offset, slope, small.T @ coef))
    require(parts and np.any(errors), "No eligible grouped ridge fits")
    best = np.argmin(errors)
    res = p0[ev].copy()
    for j, ix, offset, slope, coef in parts:
        res[:, j] = offset + slope * p0[ev, j] + z[np.ix_(ev, ix)] @ coef[:, best]
    return res, grid[best]


def few_report(data, x, y, tr, med):
    patients_by_id = verify_patients(data)
    folder = out / "few"
    record = json.loads((folder / "config.json").read_text())
    require(
        record["checkpoint"] == xc.sha(out / "ft/best_state_dict.pt")
        and record["patients"] == xc.sha(patients)
        and record["prepared"] == xc.sha(out / "native.joblib"),
        "Mismatched few-shot sources",
    )
    require(
        xc.sha(out / "pred_A.joblib") == (out / "pred_A.sha256").read_text(),
        "Changed prediction cache",
    )
    pred, idx = joblib.load(out / "pred_A.joblib")
    norm = E.fit_zscore_normalizer(x.iloc[tr])
    rows = []
    for platform, c, d, truth in cohort_rows(data):
        groups = xc.patient_ids(d, np.flatnonzero(d["cohort"] == c), patients_by_id)
        z = E.apply_zscore(
            d["rna"].loc[truth.index].reindex(columns=x.columns).fillna(med), norm
        ).to_numpy()
        yall = truth.reindex(columns=y.columns).to_numpy(float)
        base = pred["EN"].loc[truth.index].to_numpy(float)
        for k in (10, 20):
            for draw in range(3):
                with np.load(folder / f"{c}_k{k}_d{draw}.npz") as f:
                    train, ev = xc.patient_split(groups, k, int(f["seed"]))
                    require(
                        list(truth.index[train]) == list(f["train"])
                        and list(truth.index[ev]) == list(f["eval"]),
                        "Split mismatch",
                    )
                    held = truth.iloc[ev]
                    block = {m: pred[m].loc[held.index] for m in FOUR}
                    block["FT_adapt"] = pd.DataFrame(
                        f["pred"], index=held.index, columns=f["proteins"]
                    )
                    r, lam = ridge_update(z, yall, base, idx, train, ev, groups[train])
                    block["EN_adapt"] = pd.DataFrame(
                        r, index=held.index, columns=y.columns
                    )
                    wide, _ = paired(held, block)
                    rows.append(
                        dict(
                            platform=platform,
                            cohort=c,
                            k=k,
                            draw=draw,
                            patients=len(set(groups[train])),
                            held=len(ev),
                            proteins=len(wide),
                            ridge=lam,
                            **wide.median().to_dict(),
                        )
                    )
    r = pd.DataFrame(rows)
    r.to_csv(folder / "draws.csv", index=False)
    models = FOUR + ["FT_adapt", "EN_adapt"]
    g = r.groupby(["k", "platform", "cohort"])[models]
    a = g.mean().reset_index()
    a.to_csv(folder / "cohorts.csv", index=False)
    g.std().to_csv(folder / "draw_sd.csv")
    a.groupby(["k", "platform"])[models].median().to_csv(folder / "platforms.csv")
    a.groupby("k")[models].median().to_csv(folder / "overall.csv")
    tests = []
    for k, s in a.groupby("k"):
        tests += stats(s, "FT_adapt", ["Linear", "EN", "EN_adapt", "FT", "XGB"], int(k))
    pd.DataFrame(tests).to_csv(folder / "paired_tests.csv", index=False)


def audit_old_targets(data):
    """Diagnostic only. Synthetic row names need checking against source sample IDs."""
    olddir = getpath("legacy_targets", ROOT / "05. validation/data/val_data")
    rows = []
    for plat, d in data.items():
        path = olddir / f"{plat}_proteomics.joblib"
        legacy = joblib.load(path)
        require(legacy.index.is_unique and legacy.columns.is_unique, str(path))
        for c in pd.unique(d["cohort"]):
            observed = d["prot"].loc[d["cohort"] == c].dropna(axis=1, how="all")
            prior = legacy.reindex(
                index=observed.index, columns=observed.columns
            ).to_numpy(float)
            now = observed.to_numpy(float)
            ok = np.isfinite(now) & np.isfinite(prior)
            rows.append(
                dict(
                    cohort=c,
                    rows=len(now),
                    id_matches=observed.index.isin(legacy.index).sum(),
                    pairs=ok.sum(),
                    only_old=(~np.isfinite(now) & np.isfinite(prior)).sum(),
                    only_native=(np.isfinite(now) & ~np.isfinite(prior)).sum(),
                    median_abs_native=np.median(abs(now[ok] - prior[ok]))
                    if ok.any()
                    else np.nan,
                    median_abs_asinh=np.median(abs(np.arcsinh(now[ok]) - prior[ok]))
                    if ok.any()
                    else np.nan,
                )
            )
    pd.DataFrame(rows).to_csv(out / "target_audit.csv", index=False)
    print("Check original sample order before interpreting numeric differences.")


def main():
    global args
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "figures",
            "check",
            "send",
            "inventory",
            "audit-targets",
            "prepare",
            "fit",
            "train",
            "transfer",
            "table1",
            "preview",
            "external",
            "patients",
            "fewshot",
            "few-report",
        ],
    )
    p.add_argument("--variant", choices=["A", "B", "Log"], default="A")
    p.add_argument(
        "--family",
        choices=PRIMARY + SECOND + ["primary", "secondary"],
        default="primary",
    )
    p.add_argument(
        "--reuse-en",
        action="store_true",
        help="Only after verifying original EN search provenance",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", type=int, default=1)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    settings()
    a = args.action
    if a == "check":
        return check()
    if a == "figures":
        import revision_figures

        return revision_figures.run(out, config, ROOT, pv.COHORT_TABLE)
    x, y, tr, te, med = setup()
    if a == "send":
        return handoff(y)
    if a in ["table1", "preview", "external", "fewshot", "few-report", "transfer"]:
        with np.load(out / "ft/layout.npz") as layout:
            require(
                str(layout["rna_hash"]) == xc.sha(rna)
                and str(layout["protein_hash"]) == xc.sha(prot)
                and str(layout["checkpoint"]) == xc.sha(out / "ft/best_state_dict.pt"),
                "Inconsistent source files or checkpoint",
            )
    if a == "inventory":
        return inspect_old(x, y, tr, te)
    if a == "prepare":
        return prepare(x, y)
    if a == "fit":
        return fit(x, y, tr, te)
    if a in ["train", "transfer", "fewshot"]:
        return sc(a)
    if a in ["table1", "preview"]:
        return report_ccle(x, y, tr, te, a == "table1")
    data = native()
    if a == "audit-targets":
        return audit_old_targets(data)
    if a == "patients":
        verify_patients(data)
        print("Patient map covers retained samples. Check source identities manually.")
    if a == "external":
        v = args.variant
        pred, idx = predict_external(data, x, y, tr, te, med, v)
        pv.atomic_joblib_dump((pred, idx), out / f"pred_{v}.joblib", compress=0)
        (out / f"pred_{v}.sha256").write_text(xc.sha(out / f"pred_{v}.joblib"))
        for t in (False, True):
            evaluate(data, pred, out / (("asinh_" if t else "native_") + v), t)
    if a == "few-report":
        few_report(data, x, y, tr, med)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
